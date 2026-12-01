//! Windows of title memory on tiled memory (`VICTORY_SPARSE_WINDOWS=1`; off by
//! default). A window outside buffers (`crate::shadow`) is then a reserved
//! buffer of its length, and each of its 64 KiB slots is given a tile of its
//! own from a pool the first time something not all zeros is copied into
//! it, or shaders may write it. Until then it shows the pool's tile of
//! zeros ([`ZERO`], one for all windows), and so reads as zeros, as the
//! zeroed pages of a window of now do, and holds no memory of its own. The
//! ranges shaders are declared to write get tiles of their own first
//! (`Shadow::writing`), and so does every slot of a window shaders can write
//! through a view (a table's, a root view, the one `crate::memory` makes
//! for its number: `Shadow::writable`): a write into the tile of zeros would
//! spoil it for every window (the sweep looks, [`check_zeros`]).
//!
//! Why the tile of zeros rather than no tile: asked of the Radeon 890M
//! (`indirect::tests::shaders_on_unmapped_tiles`), a shader's per-thread
//! reads of a slot with no tile at all give zeros and its writes and atomics
//! there are dropped, but a constant buffer read there (one address for all
//! threads, through the scalar unit) hangs the card. x257 and x258 did, two
//! seconds after the world began to be drawn.
//!
//! Why: in x250 to x252 the windows held 4.6 to 5.1 GB at the card's limit,
//! of which 1.3 to 1.6 GB were never copied (a root view's cell below its
//! address, the rest of a window around what was read).
//!
//! The pool: heaps of [`HEAP_TILES`] tiles made by the driver (`CreateHeap`:
//! custom, write-back, L0, buffers only, as windows' memory is), each with a
//! buffer placed over all of it and mapped, through which the CPU writes a
//! tile. Asked of the Radeon 890M on 2026-11-29
//! (`indirect::tests::what_tiled_memory_does`): tiled resources tier 4;
//! reserving costs no memory; what the CPU writes through the placed buffer
//! the card reads through the tile; unmapped tiles read as zeros; some
//! 40 us a tile to map. A heap opened on memory of ours
//! (`OpenExistingHeapFrom*`) removes the device at the first tile mapped
//! onto it (`tiles_of_a_section_with_views_of_ours`), so the CPU sees such a
//! window as tiles, not as one range: the copying code goes a slot at a
//! time (`Shadow::cpu_read`, `Shadow::cpu_write`).
//!
//! Mappings are asked for by whichever thread gives a tile and made on the
//! host's queue just before the next lists go to it ([`flush`]), one call
//! for each window and pool heap. Tiles go back to the pool when their
//! window goes, once every submission that may still read it has finished
//! (`crate::host::retire`); the pool's heaps stay.
//!
//! shortcut: a slot keeps its tile while its window lives, even if title
//! memory there turns to zeros again.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// A tile: 64 KiB, the unit `crate::watch` tracks and copies.
pub(crate) const TILE: usize = crate::watch::PAGE;

/// Tiles of a pool heap: 64 MiB.
const HEAP_TILES: u32 = 1024;

/// The most pool heaps (16 GiB): more than the PC has.
const MOST_HEAPS: usize = 256;

/// Whether windows are made on tiled memory (`VICTORY_SPARSE_WINDOWS=1`) and
/// the card reads zeros from, and drops writes to, slots without memory
/// (tiled resources tier 2). Asked before the host is there: no, and asked
/// again later.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    if !std::env::var_os("VICTORY_SPARSE_WINDOWS").is_some_and(|v| v == "1") {
        return *ON.get_or_init(|| false);
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    *ON.get_or_init(|| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a plain query into a struct of its own size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
        };
        let tier = options.TiledResourcesTier.0;
        let on = asked.is_ok() && tier >= 2;
        tracing::info!(tier, on, "windows of title memory on tiled memory (VICTORY_SPARSE_WINDOWS=1): 64 KiB tiles, given where something is copied");
        on
    })
}

/// A pool heap and its tiles not handed out.
struct Heap {
    heap: ID3D12Heap,
    /// The buffer placed over all of it, mapped (kept for the mapping).
    _cpu: ID3D12Resource,
    /// Tiles given back.
    free: Vec<u32>,
    /// Tiles never handed out: from this one on.
    next: u32,
}

impl Heap {
    fn take(&mut self) -> Option<u32> {
        self.free.pop().or_else(|| {
            (self.next < HEAP_TILES).then(|| {
                self.next += 1;
                self.next - 1
            })
        })
    }
}

// SAFETY: D3D12 objects are free-threaded; the numbers are behind `HEAPS`.
unsafe impl Send for Heap {}

static HEAPS: Mutex<Vec<Heap>> = Mutex::new(Vec::new());

/// Where each pool heap's mapping begins, for the CPU (by heap number; set
/// once, before any tile of the heap is handed out).
static BASES: [AtomicUsize; MOST_HEAPS] = [const { AtomicUsize::new(0) }; MOST_HEAPS];

/// Now: tiles handed out, windows alive, their bytes. Since the start: pool
/// heaps made, mappings made, calls to map, microseconds mapping, tiles that
/// could not be had, bytes left without a tile as all zeros, tiles given
/// back, times the tile of zeros was found written (and zeroed again),
/// windows whose slots were all shown the tile of zeros, slots that took
/// their page's shared tile another window had, slots that left a shared
/// tile for one of their own.
static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

/// Whether windows over the same title memory that shaders only read show
/// one tile for each 64 KiB page of it ([`share`]); `VICTORY_SPARSE_SHARE=0`:
/// each its own, as copies were before. In x250 at the end 4.76 GB of
/// windows lay over 3.53 GB of title memory: 1.24 GB of it copied more
/// than once.
pub(crate) fn share_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SPARSE_SHARE").is_none_or(|v| v != "0");
        tracing::info!(on, "tiled windows: one tile for each page of title memory, shared by the windows over it that shaders only read (VICTORY_SPARSE_SHARE=0: not)");
        on
    })
}

/// The shared tiles: by page of title memory (64 KiB pages), the tile's
/// code and how many windows' slots show it.
static SHARED: Mutex<Option<std::collections::HashMap<u64, (u64, u32)>>> = Mutex::new(None);

/// A slot over title page `page` is to show the page's shared tile: its
/// code (a new zeroed tile if no window has one there), counted as one more
/// slot showing it. `None` if no tile could be had.
pub(crate) fn share(page: u64) -> Option<u64> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let shared = shared.get_or_insert_with(Default::default);
    if let Some((code, slots)) = shared.get_mut(&page) {
        *slots += 1;
        COUNTS[12].fetch_add(1, Ordering::Relaxed);
        return Some(*code);
    }
    let code = take()?;
    shared.insert(page, (code, 1));
    Some(code)
}

/// One slot fewer shows page `page`'s shared tile: the tile, if that was
/// the last.
fn release(page: u64) -> Option<u64> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let shared = shared.as_mut()?;
    let (code, slots) = shared.get_mut(&page)?;
    *slots -= 1;
    if *slots > 0 {
        return None;
    }
    let code = *code;
    shared.remove(&page);
    Some(code)
}

/// As [`release`], for a share [`share`] just gave that no window's slot was
/// shown (its thread lost the slot to another): a last one goes back now.
pub(crate) fn release_unmapped(page: u64) {
    if let Some(code) = release(page) {
        give_back(&[code]);
    }
}

/// As [`release`], for a slot of `window` that showed the tile: a last one
/// goes back once every submission running now has finished, as the window
/// may still be read through it.
pub(crate) fn release_later(page: u64, window: &ID3D12Resource) {
    COUNTS[13].fetch_add(1, Ordering::Relaxed);
    if let Some(code) = release(page) {
        crate::host::retire(Left { codes: vec![code], _buffer: window.clone() });
    }
}

/// Shared tiles now.
#[cfg(any(test, feature = "diagnostics"))]
fn shared_now() -> u64 {
    SHARED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |s| s.len() as u64)
}

/// The tile every slot without one of its own shows ([`zeros_later`]): the
/// first of heap 0, zeros, never handed out. A slot left without any tile
/// is not good enough on this card: a shader's read of it at one address
/// for all its threads (a constant buffer, which goes through the scalar
/// unit) hangs the card (`indirect::tests::shaders_on_unmapped_tiles`,
/// step 5: 2.6 s, then 0x887A0006), as x257 and x258 did a second or two
/// after the world began to be drawn.
const ZERO: u64 = code(0, 0);

/// Where the slot of a window shaders may write goes when no tile of its own
/// can be had (the pool cannot grow, at the card's limit): heap 0's second
/// tile, never handed out, whose bytes nothing reads as anything's. Better
/// lost writes than writes into the tile of zeros or a shared tile, which
/// other windows show.
pub(crate) const LOST: u64 = code(0, 1);

/// Tiles of heap 0 kept out of those handed out: the tile of zeros and
/// [`LOST`].
const KEPT: u32 = 2;

/// Locks of pages of title memory, by page: a copy of title memory into a
/// shared tile, from the read of title memory to the last byte written, and
/// a slot's move from its page's shared tile to one of its own, take their
/// page's, so that two windows over one page do not leave older bytes last.
static PAGES: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];

/// The lock of title page `page` ([`PAGES`]).
pub(crate) fn page_lock(page: u64) -> std::sync::MutexGuard<'static, ()> {
    PAGES[(page % PAGES.len() as u64) as usize].lock().unwrap_or_else(|e| e.into_inner())
}

/// The device the pool and the windows are made on: the host's, or in
/// tests the one [`test_device`] gave.
fn device() -> Option<ID3D12Device> {
    #[cfg(test)]
    if let Some(device) = TEST_DEVICE.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return Some(device);
    }
    Some(crate::host::host()?.device.clone())
}

#[cfg(test)]
static TEST_DEVICE: Mutex<Option<ID3D12Device>> = Mutex::new(None);

/// Tests: the pool and the windows are made on `device` from now on.
#[cfg(test)]
pub(crate) fn test_device(device: &ID3D12Device) {
    *TEST_DEVICE.lock().unwrap_or_else(|e| e.into_inner()) = Some(device.clone());
}

/// A tile's code: its heap's number (high half) and its number in the heap
/// plus one (low half). Never 0, which a slot without a tile holds.
const fn code(heap: usize, tile: u32) -> u64 {
    (heap as u64) << 32 | (tile as u64 + 1)
}

fn split(code: u64) -> (usize, u32) {
    ((code >> 32) as usize, (code as u32).wrapping_sub(1))
}

/// A zeroed tile from the pool (a new heap made if none has one free, the
/// lowest heaps first); `None` if no heap could be made.
pub(crate) fn take() -> Option<u64> {
    /// When a heap could last not be made (`crate::host::now_ms`, plus one):
    /// for a second after, no other is tried (at the card's limit every
    /// tile asked for would try a heap of 64 MiB again, with the lock held).
    static FAILED: AtomicU64 = AtomicU64::new(0);
    let mut heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let found = heaps.iter_mut().enumerate().find_map(|(h, heap)| heap.take().map(|t| (h, t)));
    let (h, t) = match found {
        Some(found) => found,
        None => {
            let failed = FAILED.load(Ordering::Relaxed);
            if failed != 0 && crate::host::now_ms() < failed - 1 + 1_000 {
                COUNTS[7].fetch_add(1, Ordering::Relaxed);
                return None;
            }
            let h = heaps.len();
            let made = if h < MOST_HEAPS { make_heap(h) } else { None };
            let Some(mut heap) = made else {
                FAILED.store(crate::host::now_ms() + 1, Ordering::Relaxed);
                COUNTS[7].fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let t = heap.take()?;
            heaps.push(heap);
            (h, t)
        }
    };
    drop(heaps);
    let code = code(h, t);
    // SAFETY: the tile lies in its heap's mapping, and no one else holds it.
    unsafe { std::ptr::write_bytes(cpu(code), 0, TILE) };
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    Some(code)
}

/// Tiles handed out by [`take`] come back: nothing that may still read them
/// through a window is in the air. (The tiles heap 0 keeps, [`ZERO`] and
/// [`LOST`], never do.)
pub(crate) fn give_back(codes: &[u64]) {
    let codes: Vec<u64> = codes.iter().copied().filter(|&c| c != ZERO && c != LOST).collect();
    if codes.is_empty() {
        return;
    }
    let mut heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    for &code in &codes {
        let (h, t) = split(code);
        if let Some(heap) = heaps.get_mut(h) {
            heap.free.push(t);
        }
    }
    drop(heaps);
    COUNTS[0].fetch_sub(codes.len() as u64, Ordering::Relaxed);
    COUNTS[9].fetch_add(codes.len() as u64, Ordering::Relaxed);
}

/// The slot `slot` of `window`, whose table entry is `cell`, goes from
/// `was` to `now` (a tile's code, flagged as the window's table flags it),
/// and is to show the tile `code` from the next lists sent on: the change
/// and the mapping's ask are made together, under the list of asks' lock,
/// so that no [`flush`] (and no submission behind it) comes between a
/// thread that sees the new code and the ask for its mapping. `Err` with
/// what the entry holds if it no longer held `was`.
pub(crate) fn publish(cell: &AtomicU64, was: u64, now: u64, window: &ID3D12Resource, slot: u32, code: u64) -> Result<(), u64> {
    let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
    cell.compare_exchange(was, now, Ordering::AcqRel, Ordering::Acquire)?;
    waiting.push(Waiting { window: window.clone(), ask: Ask::Tile(slot, code) });
    Ok(())
}

/// Where the tile with `code` lies for the CPU.
pub(crate) fn cpu(code: u64) -> *mut u8 {
    let (h, t) = split(code);
    (BASES[h].load(Ordering::Acquire) + t as usize * TILE) as *mut u8
}

fn make_heap(number: usize) -> Option<Heap> {
    let device = &device()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: u64::from(HEAP_TILES) * TILE as u64,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        Alignment: TILE as u64,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
    };
    let buffer = buffer_desc(desc.SizeInBytes);
    // SAFETY: plain creation, and a mapping of the whole of a buffer of ours.
    unsafe {
        let mut heap: Option<ID3D12Heap> = None;
        if let Err(e) = device.CreateHeap(&desc, &mut heap) {
            tracing::warn!(error = %e, number, "tiled windows: no pool heap of 64 MiB");
            return None;
        }
        let heap = heap?;
        // New memory is the card's once this returns (as `shared_buffer`'s).
        if let Err(e) = crate::host::resident(device, &heap).and_then(|()| crate::host::mapped(device)) {
            tracing::warn!(error = %e, number, "tiled windows: a pool heap not made resident");
            return None;
        }
        let mut cpu: Option<ID3D12Resource> = None;
        if let Err(e) = device.CreatePlacedResource(&heap, 0, &buffer, D3D12_RESOURCE_STATE_COMMON, None, &mut cpu) {
            tracing::warn!(error = %e, number, "tiled windows: no buffer over a pool heap");
            return None;
        }
        let cpu = cpu?;
        crate::host::name(&cpu, || format!("tiled windows' pool heap {number}, the CPU's side"));
        let mut data = std::ptr::null_mut();
        if let Err(e) = cpu.Map(0, None, Some(&mut data)) {
            tracing::warn!(error = %e, number, "tiled windows: a pool heap not mapped for the CPU");
            return None;
        }
        BASES[number].store(data as usize, Ordering::Release);
        COUNTS[3].fetch_add(1, Ordering::Relaxed);
        if (number + 1).is_power_of_two() {
            tracing::info!(heaps = number + 1, "tiled windows: pool heaps of 64 MiB");
        }
        // Heap 0's first tiles are the tile of zeros ([`ZERO`]) and the one
        // for lost writes ([`LOST`]): kept out of the tiles handed out, and
        // zeroed here.
        let next = if number == 0 {
            std::ptr::write_bytes(data.cast::<u8>(), 0, KEPT as usize * TILE);
            KEPT
        } else {
            0
        };
        Some(Heap { heap, _cpu: cpu, free: Vec::new(), next })
    }
}

/// Heap 0 is made, if it is not yet: the tile of zeros is there.
fn zero_heap() -> bool {
    let mut heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    if heaps.is_empty() {
        let Some(heap) = make_heap(0) else {
            return false;
        };
        heaps.push(heap);
    }
    true
}

/// Every slot of `window` (`slots` of them) shows the tile of zeros from
/// the next lists sent on, until a slot is given a tile of its own
/// ([`map_later`], made after this in the same [`flush`]). `false` if the
/// tile of zeros cannot be had (no heap could be made): the window is not
/// to be made on tiled memory.
pub(crate) fn zeros_later(window: &ID3D12Resource, slots: u32) -> bool {
    if !zero_heap() {
        return false;
    }
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).push(Waiting { window: window.clone(), ask: Ask::Zeros(slots) });
    true
}

/// The tile of zeros still holds zeros: if a write reached it (none should:
/// a window shaders write has a tile of its own under every slot), it is
/// zeroed again, counted and said. Once a second, from the host's sweep.
pub(crate) fn check_zeros() {
    if HEAPS.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
        return;
    }
    // SAFETY: heap 0's first tile, in its mapping; no one else writes it on
    // the CPU.
    let zeros = unsafe { std::slice::from_raw_parts_mut(cpu(ZERO), TILE) };
    if all_zeros(zeros) {
        return;
    }
    let times = COUNTS[10].fetch_add(1, Ordering::Relaxed) + 1;
    if times <= 8 || times.is_power_of_two() {
        let words = zeros.chunks_exact(4).filter(|w| w.iter().any(|&b| b != 0)).count();
        tracing::warn!(times, words, "tiled windows: the tile of zeros was written (a write into a slot without a tile of its own); zeroed again");
    }
    zeros.fill(0);
}

/// A buffer of `bytes`, as windows' are.
fn buffer_desc(bytes: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

/// A window of `bytes` reserved: an address range on the card, no memory.
pub(crate) fn reserve(bytes: u64) -> Option<ID3D12Resource> {
    let device = &device()?;
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateReservedResource(&buffer_desc(bytes), D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) } {
        tracing::warn!(error = %e, bytes, "tiled windows: no reserved buffer; the window is made as before");
        return None;
    }
    buffer
}

/// A window on tiled memory of `bytes` was made.
pub(crate) fn window_made(bytes: u64) {
    COUNTS[1].fetch_add(1, Ordering::Relaxed);
    COUNTS[2].fetch_add(bytes, Ordering::Relaxed);
}

/// What a window on tiled memory leaves when it goes: its tiles, given back
/// when dropped, and its buffer, which lives as long.
struct Left {
    codes: Vec<u64>,
    _buffer: ID3D12Resource,
}

impl Drop for Left {
    fn drop(&mut self) {
        give_back(&self.codes);
    }
}

/// A window on tiled memory of `bytes` goes, with its own tiles `codes`, its
/// slots that showed the shared tiles of the title pages `pages`, and its
/// buffer: its tiles, and the shared ones it was the last to show, are let
/// go once every submission running now has finished.
pub(crate) fn window_gone(bytes: u64, mut codes: Vec<u64>, pages: Vec<u64>, buffer: ID3D12Resource) {
    COUNTS[1].fetch_sub(1, Ordering::Relaxed);
    COUNTS[2].fetch_sub(bytes, Ordering::Relaxed);
    codes.extend(pages.into_iter().filter_map(release));
    crate::host::retire(Left { codes, _buffer: buffer });
}

/// `bytes` of a window were all zeros where its slot had no tile: none
/// given.
pub(crate) fn left_zeros(bytes: usize) {
    COUNTS[8].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// Whether `bytes` are all zeros.
pub(crate) fn all_zeros(bytes: &[u8]) -> bool {
    let mut blocks = bytes.chunks_exact(64);
    let whole = blocks.by_ref().all(|b| b.iter().fold(0u8, |any, &x| any | x) == 0);
    whole && blocks.remainder().iter().all(|&x| x == 0)
}

/// A mapping asked for.
enum Ask {
    /// Every slot of the window (this many) onto the tile of zeros.
    Zeros(u32),
    /// Slot `.0` onto the tile with code `.1`.
    Tile(u32, u64),
}

/// A mapping asked for, of `window`.
struct Waiting {
    window: ID3D12Resource,
    ask: Ask,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Waiting {}

static WAITING: Mutex<Vec<Waiting>> = Mutex::new(Vec::new());

/// Slot `slot` of `window` is to show tile `code` from the next lists sent
/// on. (A window's own slots ask through [`publish`].)
#[cfg(test)]
pub(crate) fn map_later(window: &ID3D12Resource, slot: u32, code: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).push(Waiting { window: window.clone(), ask: Ask::Tile(slot, code) });
}

/// Held by one [`flush`] at a time, from taking the asks to the last call:
/// a thread that finds none waiting has its lists behind every mapping asked
/// for before. The list of asks itself is held only to take it, so the
/// threads that ask (window lookups under the windows' lock among them)
/// never wait for the calls: in x260 they did, and the title stood waiting
/// for 0.4 to 1.2 s at a time while mappings were made.
static FLUSHING: Mutex<()> = Mutex::new(());

/// The mappings asked for are made on `queue`, ahead of the lists given to
/// it next. For each window: its slots that are to show the tile of zeros
/// (all those of a new window, but those given a tile of their own in the
/// same flush) in one call, then its slots given tiles in one call for each
/// pool heap; of two asks for one slot, the later stands (a slot may get
/// its page's shared tile and then one of its own before one flush).
/// Called just before lists that may read windows go to the host's queue.
pub(crate) fn flush(queue: &ID3D12CommandQueue) {
    let _flushing = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let waiting = std::mem::take(&mut *WAITING.lock().unwrap_or_else(|e| e.into_inner()));
    if waiting.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    // The heaps' handles, the lock let go before the calls (heaps are never
    // taken away, so a handle stays the heap of its number).
    let pools: Vec<ID3D12Heap> = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|h| h.heap.clone()).collect();
    // By window, in the order the windows first asked: the slots of the
    // tile of zeros, and each slot's last tile.
    struct Asks {
        window: ID3D12Resource,
        zeros: Option<u32>,
        tiles: std::collections::BTreeMap<u32, u64>,
    }
    let mut order: Vec<Asks> = Vec::new();
    let mut at: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for w in waiting {
        let raw = windows::core::Interface::as_raw(&w.window) as usize;
        let i = *at.entry(raw).or_insert_with(|| {
            order.push(Asks { window: w.window.clone(), zeros: None, tiles: Default::default() });
            order.len() - 1
        });
        match w.ask {
            Ask::Zeros(slots) => order[i].zeros = Some(slots),
            Ask::Tile(slot, code) => {
                order[i].tiles.insert(slot, code);
            }
        }
    }
    let (mut calls, mut mapped) = (0u64, 0u64);
    for asks in &order {
        if let (Some(slots), Some(zero_heap)) = (asks.zeros, pools.first()) {
            // Runs of the slots given no tile of their own here.
            let mut runs: Vec<(u32, u32)> = Vec::new();
            let mut slot = 0;
            while slot < slots {
                if asks.tiles.contains_key(&slot) {
                    slot += 1;
                    continue;
                }
                let first = slot;
                while slot < slots && !asks.tiles.contains_key(&slot) {
                    slot += 1;
                }
                runs.push((first, slot - first));
            }
            if !runs.is_empty() {
                let n = runs.len();
                let coordinates: Vec<D3D12_TILED_RESOURCE_COORDINATE> =
                    runs.iter().map(|&(first, _)| D3D12_TILED_RESOURCE_COORDINATE { X: first, Y: 0, Z: 0, Subresource: 0 }).collect();
                let sizes: Vec<D3D12_TILE_REGION_SIZE> =
                    runs.iter().map(|&(_, len)| D3D12_TILE_REGION_SIZE { NumTiles: len, UseBox: false.into(), Width: 0, Height: 0, Depth: 0 }).collect();
                let flags = vec![D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE; n];
                let starts = vec![split(ZERO).1; n];
                let counts: Vec<u32> = runs.iter().map(|&(_, len)| len).collect();
                // SAFETY: a reserved buffer of `slots` tiles and heap 0 of
                // ours; a region for each run of its slots, a range for
                // each that shows all of them heap 0's first tile, in five
                // arrays of `n` entries that live through the call.
                unsafe {
                    queue.UpdateTileMappings(
                        &asks.window,
                        n as u32,
                        Some(coordinates.as_ptr()),
                        Some(sizes.as_ptr()),
                        zero_heap,
                        n as u32,
                        Some(flags.as_ptr()),
                        Some(starts.as_ptr()),
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                calls += 1;
            }
            COUNTS[11].fetch_add(1, Ordering::Relaxed);
        }
        // Its slots' tiles, a call for each pool heap.
        let mut by_heap: std::collections::BTreeMap<usize, Vec<(u32, u32)>> = Default::default();
        for (&slot, &code) in &asks.tiles {
            let (heap, tile) = split(code);
            by_heap.entry(heap).or_default().push((slot, tile));
        }
        for (heap, group) in by_heap {
            let Some(pool) = pools.get(heap) else {
                continue;
            };
            let n = group.len();
            let coordinates: Vec<D3D12_TILED_RESOURCE_COORDINATE> =
                group.iter().map(|&(slot, _)| D3D12_TILED_RESOURCE_COORDINATE { X: slot, Y: 0, Z: 0, Subresource: 0 }).collect();
            let sizes = vec![D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), Width: 0, Height: 0, Depth: 0 }; n];
            let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; n];
            let starts: Vec<u32> = group.iter().map(|&(_, tile)| tile).collect();
            let counts = vec![1u32; n];
            // SAFETY: a reserved buffer and a pool heap of ours; one region
            // of one tile for each range of one tile, in five arrays of `n`
            // entries that live through the call.
            unsafe {
                queue.UpdateTileMappings(
                    &asks.window,
                    n as u32,
                    Some(coordinates.as_ptr()),
                    Some(sizes.as_ptr()),
                    pool,
                    n as u32,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            calls += 1;
            mapped += n as u64;
        }
    }
    COUNTS[4].fetch_add(mapped, Ordering::Relaxed);
    COUNTS[5].fetch_add(calls, Ordering::Relaxed);
    COUNTS[6].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// For the memory line: tiles handed out now, windows on tiled memory
/// alive, their bytes; since the start: pool heaps made, mappings made,
/// calls to map, milliseconds mapping, tiles that could not be had, bytes
/// left without a tile as all zeros, tiles given back, times the tile of
/// zeros was found written, windows shown the tile of zeros, slots that took
/// a shared tile another window had, slots that left one for their own;
/// and now: shared tiles.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn counts() -> [u64; 15] {
    let mut out: [u64; 15] = std::array::from_fn(|i| if i < 14 { COUNTS[i].load(Ordering::Relaxed) } else { shared_now() });
    out[6] /= 1000;
    out
}

/// A tile's worth of zeros: what a slot without a tile reads as.
pub(crate) static ZEROS: [u8; TILE] = [0; TILE];

/// Where the bytes go that no tile could be had for (none reads them: the
/// slot reads as zeros): a tile's worth of this thread's own. Better a part
/// of a window left as zeros than a lost device.
pub(crate) fn sink() -> *mut u8 {
    thread_local! {
        static SINK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    SINK.with(|sink| {
        if sink.get() == 0 {
            sink.set(Box::leak(vec![0u8; TILE].into_boxed_slice()).as_mut_ptr() as usize);
        }
        sink.get() as *mut u8
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{TILE, all_zeros, code, split};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::core::Interface;

    /// The software adapter's device, if it has tiled resources of tier 2
    /// or more (with `crate::indirect::tests::warp_turn` held). With
    /// `VICTORY_SPARSE_TEST_CARD=1` the PC's first adapter's instead, for
    /// a look at its driver: `cargo test -p victory-gpu --locked --lib sparse
    /// -- --test-threads 1 --nocapture`.
    pub(crate) fn warp() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
        // SAFETY: plain DXGI and D3D12 calls into structs of their own size.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = if std::env::var_os("VICTORY_SPARSE_TEST_CARD").is_some_and(|v| v == "1") {
                let adapter = factory.EnumAdapters(0).ok()?;
                eprintln!("on the PC's first adapter: {}", String::from_utf16_lossy(&adapter.GetDesc().ok()?.Description).trim_end_matches('\0'));
                adapter
            } else {
                factory.EnumWarpAdapter().ok()?
            };
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            let device = device?;
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
                .ok()?;
            if options.TiledResourcesTier.0 < 2 {
                eprintln!("the software adapter has tiled resources tier {}: not tried", options.TiledResourcesTier.0);
                return None;
            }
            Some(device)
        }
    }

    /// A direct queue of `device`.
    pub(crate) fn queue(device: &ID3D12Device) -> ID3D12CommandQueue {
        // SAFETY: plain creation.
        unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }) }
            .expect("a queue")
    }

    /// The first `len` bytes of `buffer` as the card sees them: copied on
    /// `queue`, behind what went there before, and waited for.
    pub(crate) fn read_back(device: &ID3D12Device, queue: &ID3D12CommandQueue, buffer: &ID3D12Resource, len: u64) -> Vec<u8> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: len,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        // SAFETY: creation, recording and a wait on objects of ours; the
        // read stays inside the mapping of `len` bytes.
        unsafe {
            let mut back: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut back,
                )
                .expect("a read-back buffer");
            let back = back.expect("a read-back buffer");
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.CopyBufferRegion(&back, 0, buffer, 0, len);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            // (Without an event: this waits.)
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            std::slice::from_raw_parts(data.cast::<u8>(), len as usize).to_vec()
        }
    }

    /// The pool on the software adapter: a reserved buffer's slots all shown
    /// the tile of zeros and three of them their own tiles, asked for
    /// together and made in one [`super::flush`] on the queue the copy goes
    /// to: those three show what the CPU wrote into their tiles, the others
    /// read as zeros; the tile of zeros is never handed out; a tile given
    /// back comes again zeroed, from a heap there already.
    #[test]
    fn tiles_show_through_a_reserved_window() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else {
            eprintln!("no software adapter with tiled resources: not tried");
            return;
        };
        super::test_device(&device);
        let queue = queue(&device);
        let byte = |k: usize, i: usize| (k * 61 + i * 7 + 3) as u8;
        let codes: Vec<u64> = (0..3).map(|_| super::take().expect("a tile")).collect();
        for (k, &c) in codes.iter().enumerate() {
            assert_ne!(c, super::ZERO, "the tile of zeros is not handed out");
            // SAFETY: a tile of the pool, handed to this test.
            let tile = unsafe { std::slice::from_raw_parts_mut(super::cpu(c), TILE) };
            assert!(all_zeros(tile), "a tile is handed out zeroed");
            tile.iter_mut().enumerate().for_each(|(i, b)| *b = byte(k, i));
        }
        let window = super::reserve(8 * TILE as u64).expect("a reserved buffer");
        let slots = [0usize, 3, 7];
        assert!(super::zeros_later(&window, 8), "the tile of zeros is there");
        for (&slot, &c) in slots.iter().zip(&codes) {
            super::map_later(&window, slot as u32, c);
        }
        super::flush(&queue);
        let seen = read_back(&device, &queue, &window, 8 * TILE as u64);
        for slot in 0..8 {
            let got = &seen[slot * TILE..][..TILE];
            match slots.iter().position(|&s| s == slot) {
                Some(k) => assert!(got.iter().enumerate().all(|(i, &b)| b == byte(k, i)), "slot {slot} shows its tile"),
                None => assert!(all_zeros(got), "slot {slot}, without a tile, reads as zeros"),
            }
        }
        let heaps = super::counts()[3];
        super::give_back(&codes[1..2]);
        let again = super::take().expect("a tile");
        // SAFETY: a tile of the pool, handed to this test.
        assert!(all_zeros(unsafe { std::slice::from_raw_parts(super::cpu(again), TILE) }), "a tile taken again is zeroed");
        assert_eq!(super::counts()[3], heaps, "no heap made for a tile given back");
        // A write into the tile of zeros is found and undone.
        let repairs = super::counts()[10];
        // SAFETY: the tile of zeros, in heap 0's mapping.
        unsafe { super::cpu(super::ZERO).add(100).write(9) };
        super::check_zeros();
        assert_eq!(super::counts()[10], repairs + 1, "the write found");
        // SAFETY: as above.
        assert!(all_zeros(unsafe { std::slice::from_raw_parts(super::cpu(super::ZERO), TILE) }), "and undone");
        eprintln!("tiled windows: 8 slots read back as written (5 through the tile of zeros), a tile given back came again zeroed");
    }

    /// Asks made before one [`super::flush`]: a new window's slots all shown
    /// the tile of zeros, then slot 1 a first tile and then a second one (as
    /// a slot takes its page's shared tile and then one of its own), and slot
    /// 2 the first. The card reads slot 1 as the second tile, slot 2 as the
    /// first, and the others as zeros: of two asks for one slot the later
    /// stands, whatever heaps they are in, and the zeros go only where no
    /// tile is.
    #[test]
    fn the_later_of_two_asks_for_a_slot_stands() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else {
            eprintln!("no software adapter with tiled resources: not tried");
            return;
        };
        super::test_device(&device);
        let queue = queue(&device);
        let [first, second] = [0u8, 1].map(|k| {
            let code = super::take().expect("a tile");
            // SAFETY: a tile of the pool, handed to this test.
            unsafe { std::ptr::write_bytes(super::cpu(code), 0x40 + k, TILE) };
            code
        });
        let window = super::reserve(4 * TILE as u64).expect("a reserved buffer");
        assert!(super::zeros_later(&window, 4), "the tile of zeros is there");
        super::map_later(&window, 1, first);
        super::map_later(&window, 2, first);
        super::map_later(&window, 1, second);
        super::flush(&queue);
        let seen = read_back(&device, &queue, &window, 4 * TILE as u64);
        let slot = |s: usize| &seen[s * TILE..][..TILE];
        assert!(slot(1).iter().all(|&b| b == 0x41), "slot 1 shows the later ask's tile");
        assert!(slot(2).iter().all(|&b| b == 0x40), "slot 2 shows its tile");
        assert!(all_zeros(slot(0)) && all_zeros(slot(3)), "the others show the tile of zeros");
        super::give_back(&[first, second]);
        eprintln!("tiled windows: of two asks for one slot before a flush, the later stands");
    }

    /// Where this driver puts each kind of memory, for the PC's RAM: on an
    /// integrated card the card's own memory (dedicated, the firmware's
    /// carve-out) is RAM Windows cannot use, and the "shared" memory is RAM
    /// it can. x267: 3.2 GB dedicated of 8 GB used while 4.8 GB of the
    /// game's card memory sat in shared RAM and Windows paged. Holds 512 MB
    /// of each kind for 4 s (read the process's "GPU Process Memory"
    /// counters meanwhile), writes and reads it from the CPU where mapped and
    /// says how fast. Ignored: `VICTORY_SPARSE_TEST_CARD=1 cargo test -p
    /// victory-gpu --locked --lib where_memory_lives -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn where_memory_lives() {
        let Some(device) = warp() else { return };
        eprintln!("process {}", std::process::id());
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        // SAFETY: writes `options`, of its own size.
        let upload_heaps = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, (&raw mut options).cast(), size_of_val(&options) as u32)
        }
        .is_ok()
            && options.GPUUploadHeapSupported.as_bool();
        let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE1::default();
        // SAFETY: as above.
        let _ = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, (&raw mut arch).cast(), size_of_val(&arch) as u32) };
        eprintln!(
            "GPU upload heaps: {upload_heaps}; UMA {}, cache-coherent UMA {}, isolated MMU {}",
            arch.UMA.as_bool(),
            arch.CacheCoherentUMA.as_bool(),
            arch.IsolatedMMU.as_bool()
        );
        const BYTES: u64 = 512 << 20;
        let custom = |page: D3D12_CPU_PAGE_PROPERTY| D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: page,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let kind = |t: D3D12_HEAP_TYPE| D3D12_HEAP_PROPERTIES { Type: t, ..Default::default() };
        let mut kinds: Vec<(&str, D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_STATES, bool)> = vec![
            ("default", kind(D3D12_HEAP_TYPE_DEFAULT), D3D12_RESOURCE_STATE_COMMON, false),
            ("upload", kind(D3D12_HEAP_TYPE_UPLOAD), D3D12_RESOURCE_STATE_GENERIC_READ, true),
            ("readback", kind(D3D12_HEAP_TYPE_READBACK), D3D12_RESOURCE_STATE_COPY_DEST, true),
            ("custom write-back L0", custom(D3D12_CPU_PAGE_PROPERTY_WRITE_BACK), D3D12_RESOURCE_STATE_COMMON, true),
            ("custom write-combine L0", custom(D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE), D3D12_RESOURCE_STATE_COMMON, true),
            ("custom not-available L0", custom(D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE), D3D12_RESOURCE_STATE_COMMON, false),
        ];
        if upload_heaps {
            kinds.push(("GPU upload", kind(D3D12_HEAP_TYPE_GPU_UPLOAD), D3D12_RESOURCE_STATE_COMMON, true));
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: BYTES,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        for (name, heap, state, mapped) in kinds {
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer of ours.
            let made = unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut buffer) };
            let Some(buffer) = buffer.filter(|_| made.is_ok()) else {
                eprintln!("{name}: not made ({made:?})");
                continue;
            };
            let mut speeds = String::new();
            if mapped {
                let mut data = std::ptr::null_mut();
                // SAFETY: a mapped buffer of `BYTES` bytes, written then read whole.
                unsafe {
                    buffer.Map(0, None, Some(&mut data)).expect("mapped");
                    let began = std::time::Instant::now();
                    std::ptr::write_bytes(data.cast::<u8>(), 0x5a, BYTES as usize);
                    let wrote = began.elapsed();
                    let began = std::time::Instant::now();
                    let words = std::slice::from_raw_parts(data.cast::<u64>(), (BYTES / 8) as usize);
                    let sum = words.iter().fold(0u64, |a, &w| a.wrapping_add(w));
                    let read = began.elapsed();
                    std::hint::black_box(sum);
                    let rate = |d: std::time::Duration| BYTES as f64 / (1u64 << 30) as f64 / d.as_secs_f64();
                    speeds = format!("; the CPU writes {:.1} GB/s, reads {:.1} GB/s", rate(wrote), rate(read));
                }
            }
            eprintln!("{name}: holding 512 MB for 4 s{speeds}");
            std::thread::sleep(std::time::Duration::from_secs(4));
            drop(buffer);
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
        eprintln!("done");
    }

    /// A tile's code tells its heap and its number back, and is never 0.
    #[test]
    fn codes_tell_heap_and_tile() {
        for (h, t) in [(0usize, 0u32), (0, 1023), (5, 7), (255, 1023)] {
            let c = code(h, t);
            assert_ne!(c, 0);
            assert_eq!(split(c), (h, t));
        }
    }

    /// All zeros, at every length and with one byte set anywhere.
    #[test]
    fn zeros_are_found_whole() {
        for len in [0usize, 1, 63, 64, 65, 200, 4096] {
            let mut bytes = vec![0u8; len];
            assert!(all_zeros(&bytes), "{len} zeros");
            for at in [0, len / 2, len.saturating_sub(1)] {
                if at < len {
                    bytes[at] = 1;
                    assert!(!all_zeros(&bytes), "{len} bytes, one set at {at}");
                    bytes[at] = 0;
                }
            }
        }
    }
}
