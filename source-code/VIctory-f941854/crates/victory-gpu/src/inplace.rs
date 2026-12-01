//! Title memory as the card's own memory: a host heap opened on memory
//! the title already has, and a buffer placed in it, so that shaders read
//! and write the title's bytes themselves and no host copy stands between
//! (the console's one memory). This file holds the two openings Direct3D
//! has, a probe that says what this PC's driver makes of them
//! (`VICTORY_INPLACE_PROBE`), and a census of which title memory could be
//! opened.
//!
//! What the Direct3D runtime and the kernel answer, measured on this PC
//! with the software adapter (the rules are theirs, not the adapter's;
//! what the card's driver adds is what the probe is for):
//!
//! - `OpenExistingHeapFromAddress` takes the base address of a whole
//!   `VirtualAlloc` allocation and nothing inside it; every page must be
//!   committed and have one protection. Opening locks every page into the
//!   PC's memory at once (256 MiB never touched: 70 ms and 256 MB of
//!   working set).
//! - `OpenExistingHeapFromAddress1` (`ID3D12Device13`) takes any committed
//!   part of an allocation, with the same rule for its pages; parts may
//!   overlap, and the whole may be opened beside them. It also takes a
//!   committed view of a section.
//! - `OpenExistingHeapFromFileMapping` takes a section made with
//!   `SEC_COMMIT` and refuses one made with `SEC_RESERVE` (how `xmem`
//!   makes the title's page pool today). The heap is the section, not a
//!   view of it: views may be unmapped, mapped elsewhere or made
//!   read-only, and the section's handle closed, with the heap alive.
//!   Opening it locks nothing (256 MiB: 0.2 ms, no working set).
//! - The heap is a custom heap in the PC's memory (write-back pages, pool
//!   L0), shared and cross-adapter shared, 64 KiB aligned. A buffer in it
//!   must have `ALLOW_CROSS_ADAPTER`; unordered access beside it is taken.
//!   A texture must be row-major with one level. Tile mappings into such
//!   a heap are refused and REMOVE THE DEVICE: never call them.
//! - While a heap opened from an address stands, the title cannot
//!   decommit, release or protect the pages in it (`VirtualFree` and
//!   `VirtualProtect` fail with error 87), nor unmap a view in it. Pages
//!   outside the opened part are free to change.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};
use windows_sys::Win32::System::Memory as mem;

/// The unit heaps and placed buffers are cut on, and the console's page.
const K64: usize = 64 << 10;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// `VICTORY_INPLACE_PROBE`: 0 (unset) nothing; 1 the probe on memory of
/// its own at the first sweep, and the census 30 and 150 seconds later;
/// 2 also opens one part of the title's own memory for a moment at the
/// first census.
pub(crate) fn probe_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_INPLACE_PROBE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `VICTORY_INPLACE`: 0 (unset) off. 1: a window of title memory outside
/// buffers that lies in private memory committed whole is not copied: a
/// part of the title's allocation is opened as a host heap and the window
/// is a buffer placed over it ([`place_for`]). 2: title buffers too,
/// except the big ones in the card's memory. 3: also view memory (the page
/// pool) where it is one run of a section: the runtime makes the pool's
/// sections committed at this stage, and the section is opened as a heap
/// of its own (no pages locked, so the title's frees are not refused).
///
/// What stage 1 covers is private memory (`XMemVirtualAlloc`'s). View
/// memory (the page pool) is turned down here: its section is made
/// reserved, which the host refuses, and what a view shows changes when
/// the title maps pages.
///
/// What it assumes, for 2: nothing reads title memory that a submission
/// not yet run writes through such a buffer. With every submission waited
/// for (the default) that holds; with `VICTORY_LATE_WAIT` it does not,
/// since the flights' rules know shader writes only by the ranges copies
/// declare. Do not combine 2 with late wait.
///
/// shortcut: while a window is in place the title cannot decommit, free
/// or protect its pages (the call fails with error 87; the probe shows
/// it). The title's heaps are allocated once and kept, and nothing of the
/// kind was seen; [`title_memory_freeing`] is there for the runtime to
/// call before such a call once it takes them over.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_INPLACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// The most title memory in place at once, in bytes
/// (`VICTORY_INPLACE_MB`, 4096): opening locks the pages into the PC's
/// memory, also those the title never touched.
fn most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_INPLACE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4096) << 20)
}

/// In place now: windows and their bytes, title buffers and their bytes;
/// then, since the start: asks turned down because the memory is a view
/// or not private memory committed whole, because the host refused,
/// because of [`most`]; and what was let go because its memory changed.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// A buffer placed over title memory, and its heap.
pub(crate) struct Placed {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
    /// The host GPU address of the title memory's first byte.
    pub(crate) gpu: u64,
    /// Bytes from the buffer's first byte to the title memory's first.
    pub(crate) bias: u64,
}

/// Opens the 64 KiB pages that hold title memory `[start, start + len)`
/// as a heap of their own and places one buffer over all of them. `Err`
/// with nothing if the memory is not private memory committed whole
/// (nothing was asked of the host), with the host's error if it refused.
pub(crate) fn place_part(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, Option<windows::core::Error>> {
    place_part_keeping(device, start, len, keep_parts())
}

/// [`place_part`]; with `keeping`, a small part is kept for the next ask in
/// its pages, and one kept is taken ([`keep_parts`]).
fn place_part_keeping(device: &ID3D12Device, start: u64, len: u64, keeping: bool) -> Result<Placed, Option<windows::core::Error>> {
    let at = start & !(K64 as u64 - 1);
    let bytes = (start + len.max(1)).next_multiple_of(K64 as u64) - at;
    // `VICTORY_INPLACE_KEEP=1`: the part is open already, from an ask in the
    // same pages ([`keep_parts`]): its buffer shows these bytes too. (While
    // its heap stands the pages cannot have changed, so nothing is asked.)
    let key = (at as usize, bytes as usize);
    let keep = key.1 <= KEPT_SPAN && keeping;
    if keep {
        let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner()).find(key, crate::host::now_ms()).map(|k| (k.buffer.clone(), k.heap.clone(), k.gpu));
        if let Some((buffer, heap, gpu)) = kept {
            KEPT_STATS[0].fetch_add(1, Ordering::Relaxed);
            return Ok(Placed { buffer, heap, gpu: gpu + (start - at), bias: start - at });
        }
    }
    if !private_whole(at as usize, bytes as usize) {
        return Err(None);
    }
    let heap = open(device, From::Part(at as usize, bytes as usize)).map_err(Some)?;
    let buffer = place(device, &heap, 0, bytes).map_err(Some)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if keep {
        let part = Kept { heap: heap.clone(), buffer: buffer.clone(), gpu };
        let (kept, out) = KEPT.lock().unwrap_or_else(|e| e.into_inner()).keep(key, part, crate::host::now_ms(), KEPT_MOST);
        if kept {
            KEPT_STATS[1].fetch_add(1, Ordering::Relaxed);
        }
        // (The part that made room is let go here, outside the lock.)
        if out.is_some() {
            KEPT_STATS[4].fetch_add(1, Ordering::Relaxed);
        }
    }
    Ok(Placed { buffer, heap, gpu: gpu + (start - at), bias: start - at })
}

/// Whether a part of the title's private memory that was opened as a heap
/// is kept, with the buffer placed over it, for the next ask in the same
/// pages (`VICTORY_INPLACE_KEEP=1`; off by default; A/B-able by that name).
///
/// Why: a title buffer in private memory gets a heap opened on its own 64
/// KiB pages and a buffer placed over them ([`place_part`]), and the title
/// makes small buffers by the thousand in a few pages of an arena. In x322
/// (40 minutes of walking) 5,179 buffers of under 4 KiB were placed that
/// way, 24 ms each, 126 s in all, on 186 distinct pages: 96% of them on a
/// page that had been opened before, one page 718 times. While a copy was
/// made under the table's lock every other ask stood (`crate::shadow`,
/// `VICTORY_LOOKUP_OUTSIDE`), and a phase's long frames went with those
/// milliseconds (4.8 more frames of 150 ms in a thousand for each ms a
/// frame).
///
/// What is kept holds its pages as any heap opened from an address does:
/// the title cannot free, decommit or protect them while it stands. So a
/// part is forgotten before the title frees memory there or the runtime
/// maps other pages there ([`forget_kept`]), and let go once nothing else
/// holds its buffer and it was not asked for in [`KEPT_IDLE_MS`]
/// ([`sweep_kept`]). Only parts of up to [`KEPT_SPAN`] are kept, at most
/// [`KEPT_MOST`] of them: beyond that the one asked for longest ago makes
/// room (whoever holds its buffer keeps it; it is only no longer shared).
/// shortcut: the title's own `VirtualProtect` is not ours to see. One on
/// pages a kept part holds fails as it does today while a list or slot
/// holds a buffer placed there, only for longer.
fn keep_parts() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_INPLACE_KEEP") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INPLACE_KEEP").is_some_and(|v| v == "1"))
}

/// The largest part kept ([`keep_parts`]): the small buffers of an arena
/// lie in one page or two; a large buffer is opened once and holds much.
const KEPT_SPAN: usize = 4 * K64;

/// The most parts kept at once (x322 opened small buffers on 186 distinct
/// pages in 40 minutes, x323 on 193 in 25; a part whose buffers are in use
/// stays). 64 MiB of the title's pages held if each is one page.
const KEPT_MOST: usize = 1024;

/// A part nobody else holds is let go when it was not asked for this long.
const KEPT_IDLE_MS: u64 = 5_000;

/// [`KEPT_IDLE_MS`], or what `VICTORY_INPLACE_KEEP_IDLE_S=<seconds>` gives.
///
/// Why one might give more: in x324's phases with the parts kept, 141 small
/// buffers in the title's big block still had a part opened for them (36
/// ms each), 122 of them on a page that had been opened in such a phase
/// before, and 122 parts had been let go idle: the title comes back to a
/// page after more than five seconds. The title freed nothing under a kept
/// part in that run (none was forgotten), so what a longer time costs is
/// the pages held, 64 KiB a part.
fn kept_idle_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_INPLACE_KEEP_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(KEPT_IDLE_MS, |seconds| seconds.saturating_mul(1_000))
    })
}

/// A part kept: its heap, the buffer placed over all of it, and that
/// buffer's address on the card.
struct Kept {
    heap: ID3D12Heap,
    buffer: ID3D12Resource,
    gpu: u64,
}

// SAFETY: D3D12 heaps and resources are free-threaded.
unsafe impl Send for Kept {}

/// What is kept for parts of title memory, by first byte and bytes, with
/// when each was last asked for (ms). (Of anything, so that the keeping can
/// be tried without a card.)
struct Keeper<T> {
    parts: BTreeMap<(usize, usize), (T, u64)>,
}

impl<T> Keeper<T> {
    const fn new() -> Self {
        Keeper { parts: BTreeMap::new() }
    }

    /// What is kept for the part, now asked for at `now`.
    fn find(&mut self, key: (usize, usize), now: u64) -> Option<&T> {
        let (what, asked) = self.parts.get_mut(&key)?;
        *asked = now;
        Some(what)
    }

    /// Keeps `what` for the part, unless one is kept for it already:
    /// whether it was kept. With `most` parts kept, the one asked for
    /// longest ago makes room and is handed back for the caller to let go.
    fn keep(&mut self, key: (usize, usize), what: T, now: u64, most: usize) -> (bool, Option<T>) {
        if self.parts.contains_key(&key) {
            return (false, None);
        }
        let mut out = None;
        if self.parts.len() >= most.max(1) {
            let oldest = self.parts.iter().min_by_key(|(_, (_, asked))| *asked).map(|(key, _)| *key);
            out = oldest.and_then(|key| self.parts.remove(&key)).map(|(what, _)| what);
        }
        self.parts.insert(key, (what, now));
        (true, out)
    }

    /// Takes out what is kept that touches `[at, at + len)`; with no
    /// length, all from `at` on (the whole allocation there, whose end is
    /// not known here: more is forgotten than must be).
    fn forget(&mut self, at: usize, len: usize) -> Vec<T> {
        let end = if len == 0 { usize::MAX } else { at.saturating_add(len) };
        // (A part that reaches `at` begins less than its bytes below it.)
        let keys: Vec<(usize, usize)> = self
            .parts
            .range((at.saturating_sub(KEPT_SPAN), 0)..(end, 0))
            .map(|(key, _)| *key)
            .filter(|&(from, bytes)| from.saturating_add(bytes) > at)
            .collect();
        keys.iter().filter_map(|key| self.parts.remove(key)).map(|(what, _)| what).collect()
    }

    /// Takes out up to `most` parts not asked for in the last `idle` ms
    /// that `free` says nothing else holds.
    fn idle(&mut self, now: u64, idle: u64, most: usize, free: impl Fn(&T) -> bool) -> Vec<T> {
        let keys: Vec<(usize, usize)> =
            self.parts.iter().filter(|(_, (what, asked))| asked.saturating_add(idle) <= now && free(what)).map(|(key, _)| *key).take(most).collect();
        keys.iter().filter_map(|key| self.parts.remove(key)).map(|(what, _)| what).collect()
    }
}

static KEPT: std::sync::Mutex<Keeper<Kept>> = std::sync::Mutex::new(Keeper::new());

/// [`keep_parts`] since the start: asks that found their part kept, parts
/// opened and kept, parts let go idle, parts forgotten for the title's
/// frees and the runtime's mappings, parts that made room for another.
static KEPT_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Whether any part was ever kept ([`keep_parts`]): only then is there
/// anything to forget at the title's frees.
pub(crate) fn keeps() -> bool {
    KEPT_STATS[1].load(Ordering::Relaxed) != 0
}

/// What is kept in title memory `[at, at + len)` (no length: from `at` on)
/// is forgotten: the title is about to free, decommit or protect memory
/// there, or the runtime maps other pages there, and a heap that stands
/// makes the title's call fail. What a list or a slot holds of it stands
/// until that goes, as before.
/// Returns how many parts were let go.
pub(crate) fn forget_kept(at: usize, len: usize) -> usize {
    // (Nothing was ever kept: no lock for every free of the title.)
    if KEPT_STATS[1].load(Ordering::Relaxed) == 0 {
        return 0;
    }
    let gone = KEPT.lock().unwrap_or_else(|e| e.into_inner()).forget(at, len);
    KEPT_STATS[3].fetch_add(gone.len() as u64, Ordering::Relaxed);
    // (Let go here, outside the lock.)
    gone.len()
}

thread_local! {
    /// Whether this thread let go of kept parts for a free of the title's
    /// that it has not asked about yet ([`title_memory_kept_let_go`]).
    static LET_GO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`forget_kept`] before the title's own free of `[at, at + len)`
/// (`crate::watch::title_memory_freed`), noted for the thread: the call that
/// follows may be refused for a moment yet ([`title_memory_kept_let_go`]).
pub(crate) fn forget_kept_for_free(at: usize, len: usize) {
    if forget_kept(at, len) != 0 {
        LET_GO.set(true);
    }
}

/// Whether this thread let go of parts kept open (`VICTORY_INPLACE_KEEP=1`)
/// for the title's free it is about to make, since it last asked. The host
/// gives a heap's pages back a moment after the heap's last reference (on
/// the software adapter up to some hundredths of a second, with other work
/// on it), and until then the title's `VirtualFree` is refused with error
/// 87: the runtime asks this when that call fails, and tries again for a
/// moment if so. Never true unless parts are kept.
pub fn title_memory_kept_let_go() -> bool {
    LET_GO.replace(false)
}

/// Once a second ([`tick`]): kept parts nothing else holds that were not
/// asked for in [`kept_idle_ms`] are let go, a few at a time (each is a
/// buffer and a heap the host frees, on the thread that submits).
fn sweep_kept() {
    const AT_ONCE: usize = 8;
    if KEPT_STATS[1].load(Ordering::Relaxed) == 0 {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let gone = KEPT.lock().unwrap_or_else(|e| e.into_inner()).idle(now, kept_idle_ms(), AT_ONCE, |kept| crate::host::references(&kept.buffer) == 1);
    KEPT_STATS[2].fetch_add(gone.len() as u64, Ordering::Relaxed);
    drop(gone);
}

/// Title memory `[start, start + len)` in place, for a window outside
/// buffers or a title buffer, if [`level`] asks for it and the memory can
/// be opened; `None` leaves the caller to make a copy, as before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    if level() < if window { 1 } else { 2 } {
        return None;
    }
    // View memory: known from the runtime without asking Windows. Stage 3
    // places one run of a committed section in the section's own heap.
    match cover(start as usize, len as usize) {
        Cover::None => {}
        Cover::Run(section, offset) if level() >= 3 => {
            let host = crate::host::host()?;
            // `VICTORY_ARRANGE_ALL=1`: in the section's own heap, opened from
            // the section (nothing locked, the title's views free).
            // `VICTORY_SECTIONS_V2=1`: in the section's heap only if it is
            // open already (`crate::shadow::sections_v2_pass` opens them);
            // else, as stage 3, a part of our view for the ask's own bytes.
            if v2() {
                if let Some(placed) = place_in_open_heap(&host.device, section, offset, len) {
                    let at = if window { 0 } else { 2 };
                    STATS[at].fetch_add(1, Ordering::Relaxed);
                    STATS[at + 1].fetch_add(len, Ordering::Relaxed);
                    V2_STATS[6].fetch_add(1, Ordering::Relaxed);
                    return Some(placed);
                }
            } else if sections_on() {
                match place_in_section_heap(&host.device, section, offset, len) {
                    Ok(placed) => {
                        let at = if window { 0 } else { 2 };
                        STATS[at].fetch_add(1, Ordering::Relaxed);
                        STATS[at + 1].fetch_add(len, Ordering::Relaxed);
                        return Some(placed);
                    }
                    Err(Refused::Over) => {
                        STATS[6].fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                    Err(Refused::Host(e)) => {
                        if STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "a section not opened as a heap: a copy instead");
                        }
                        return None;
                    }
                    // Not committed, or a section too big to be resident
                    // whole: a part of our view, as stage 3 does.
                    Err(Refused::Not) => {}
                }
            }
            // The same cap as below: a section's heap locks nothing, but what
            // is placed in it is the card's to keep resident (x37 lost the
            // device with 4 GB of title memory resident).
            if STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + len > most() {
                STATS[6].fetch_add(1, Ordering::Relaxed);
                return None;
            }
            return match place_in_section(&host.device, section, start, len) {
                Ok(placed) => {
                    let at = if window { 0 } else { 2 };
                    STATS[at].fetch_add(1, Ordering::Relaxed);
                    STATS[at + 1].fetch_add(len, Ordering::Relaxed);
                    Some(placed)
                }
                Err(None) => {
                    STATS[4].fetch_add(1, Ordering::Relaxed);
                    None
                }
                Err(Some(e)) => {
                    if STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                        tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "view memory not opened in place: a copy instead");
                    }
                    None
                }
            };
        }
        _ => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            return None;
        }
    }
    if STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + len > most() {
        STATS[6].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    match place_part(&host.device, start, len) {
        Ok(placed) => {
            let at = if window { 0 } else { 2 };
            STATS[at].fetch_add(1, Ordering::Relaxed);
            STATS[at + 1].fetch_add(len, Ordering::Relaxed);
            Some(placed)
        }
        Err(None) => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            None
        }
        Err(Some(e)) => {
            if STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "title memory not opened in place: a copy instead");
            }
            None
        }
    }
}

/// Title view memory `[start, start + len)`, one run of committed section
/// `section`, as a buffer placed over the same bytes in our own view of
/// the whole section ([`beside`]): a heap opened on just that part of our
/// view (stage 3, `VICTORY_INPLACE=3`). Only those pages are locked and
/// resident (x37: the section opened whole, 4 GB resident at once, lost
/// the device), and the title's own views stay free to unmap, since the
/// heap stands on ours. `Err(None)` if nothing was asked of the host.
fn place_in_section(device: &ID3D12Device, section: usize, start: u64, len: u64) -> Result<Placed, Option<windows::core::Error>> {
    let committed = views().sections.get(&section).is_some_and(|s| s.1);
    if !committed {
        return Err(None);
    }
    let Some(ours) = beside(start as usize, len as usize) else {
        return Err(None);
    };
    // Our view's base is 64 KiB aligned and so are the title's pages: the
    // part keeps the title address's place in its page.
    let ours = ours as u64;
    let at = ours & !(K64 as u64 - 1);
    let bytes = (ours + len.max(1)).next_multiple_of(K64 as u64) - at;
    let heap = open(device, From::Part(at as usize, bytes as usize)).map_err(Some)?;
    let buffer = place(device, &heap, 0, bytes).map_err(Some)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (ours - at);
    Ok(Placed { buffer, heap, gpu, bias: ours - at })
}

/// `VICTORY_ARRANGE_ALL=1` (with `VICTORY_INPLACE=3`): view memory that is
/// one run of one section is placed in a heap opened on the section itself
/// (`OpenExistingHeapFromFileMapping`), one heap per section, kept while the
/// section lives. Such a heap locks no page and stands on no address: the
/// title's views stay free to unmap, protect and map again, and none of our
/// guards is inside it. `xmem` makes the page pool committed sections of 64
/// MB (an ask of 256 MB or less stays one), so a heap resident whole is
/// small (x37: the 4 GB pool as one heap lost the device), and gives the
/// pages the title maps the slices of their section in address order, so
/// that what it maps is one run ([`title_memory_arranged`]). Windows of
/// view memory with a hole are cut before it ([`place_window`]). Off: as
/// before.
pub(crate) fn sections_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ARRANGE_ALL").is_ok_and(|v| v.trim() == "1") || v2())
}

/// `VICTORY_SECTIONS_V2=1` (implies [`sections_on`]'s arranging; with
/// `VICTORY_INPLACE=3`): a section is opened as a heap only when that lets
/// host memory worth at least the section go. x205 (`VICTORY_ARRANGE_ALL=1`)
/// opened 48 sections of 64 MB, 3,072 MB resident whole and counted by the
/// system as the card's memory, at the first ask in each (windows of 118 MB
/// in all, which stage 3 had placed as parts of our view for their own
/// bytes), and no copy went: 3.5 GB more in use within 20 s, the device
/// lost. x206 with a cap of 1,024 MB turned 1,640 asks over the cap into
/// copies. With v2:
/// - an ask places in a section's heap only if it is open already, and
///   otherwise as stage 3 did (a part of our view, for its own bytes);
/// - once a second ([`crate::shadow::sections_v2_pass`]) the copies that
///   are one run of a section and that no descriptor slot holds, and the
///   parts placed there, are summed by section; a section is opened only if
///   they are worth its bytes, the hottest (bytes refreshed) first, within
///   [`v2_most`], 97 % of the card's budget and the PC's free memory
///   ([`v2_floor`]); then those copies and parts are replaced by buffers
///   in the heap (and their memory goes), and new asks there are placed.
pub(crate) fn v2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SECTIONS_V2").is_ok_and(|v| v.trim() == "1"))
}

/// With [`v2`]: the most bytes of sections open as heaps at once
/// (`VICTORY_SECTIONS_MB`, 512).
fn v2_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SECTIONS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(512) << 20)
}

/// With [`v2`]: the PC's free memory that must be left after a section is
/// opened (`VICTORY_SECTIONS_FREE_MB`, 1024): opening makes every page of
/// it present, also those the title never touched.
fn v2_floor() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| std::env::var("VICTORY_SECTIONS_FREE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1024) << 20)
}

/// With [`v2`], since the start: sections opened, their bytes; refused for
/// [`v2_most`], for the card's budget, for the PC's free memory, by the
/// host; asks placed in an open heap.
pub(crate) static V2_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Why [`open_section_v2`] opened nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Admission {
    Cap,
    Budget,
    FreeMemory,
    Host,
}

/// Whether `bytes` more of sections may be opened ([`v2`]): `open` bytes
/// open now, `free` the PC's free memory, `room` whether the card's budget
/// has room.
fn admit(bytes: u64, open: u64, most: u64, free: Option<u64>, floor: u64, room: bool) -> Result<(), Admission> {
    if open + bytes > most {
        return Err(Admission::Cap);
    }
    if !room {
        return Err(Admission::Budget);
    }
    // (No sample of the PC's memory: nothing is opened.)
    if free.is_none_or(|free| free < bytes + floor) {
        return Err(Admission::FreeMemory);
    }
    Ok(())
}

/// The committed section `[start, start + len)` is one run of, and its
/// bytes, if the section could be opened as one heap ([`v2`]).
pub(crate) fn openable_run(start: u64, len: u64) -> Option<(usize, u64)> {
    let v = views();
    let Cover::Run(section, offset) = cover_in(&v.views, start as usize, len as usize) else {
        return None;
    };
    let &(bytes, committed) = v.sections.get(&section)?;
    (committed && bytes <= SECTION_HEAP_MOST && offset + len.max(1) <= bytes.next_multiple_of(K64 as u64)).then_some((section, bytes))
}

/// Raw pointers of the sections' own heaps open now (not parts of our view).
pub(crate) fn section_heaps_now() -> Vec<(usize, usize)> {
    SECTION_HEAPS.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|h| (h.0, h.1.as_raw() as usize)).collect()
}

/// Bytes of sections open as heaps now.
pub(crate) fn sections_open_bytes() -> u64 {
    SECTION_BYTES.load(Ordering::Relaxed)
}

/// With [`v2`]: opens section `section` of `bytes` as a heap, if admitted
/// ([`admit`]). The caller ([`crate::shadow::sections_v2_pass`]) found
/// copies and parts there worth `bytes` that it will replace.
pub(crate) fn open_section_v2(section: usize, bytes: u64) -> Result<(), Admission> {
    let host = crate::host::host().ok_or(Admission::Host)?;
    let mut heaps = SECTION_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|h| h.0 == section) {
        return Ok(());
    }
    let free = crate::host::available_physical_ram();
    if let Err(why) = admit(bytes, SECTION_BYTES.load(Ordering::Relaxed), v2_most(), free, v2_floor(), room_for(bytes)) {
        V2_STATS[match why {
            Admission::Cap => 2,
            Admission::Budget => 3,
            Admission::FreeMemory => 4,
            Admission::Host => 5,
        }]
        .fetch_add(1, Ordering::Relaxed);
        return Err(why);
    }
    let heap = match open(&host.device, From::Section(section)) {
        Ok(heap) => heap,
        Err(e) => {
            if V2_STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(section = format_args!("{section:#x}"), error = %e, "a section not opened as a heap (VICTORY_SECTIONS_V2)");
            }
            return Err(Admission::Host);
        }
    };
    heaps.push(SectionHeap(section, heap));
    SECTION_BYTES.fetch_add(bytes, Ordering::Relaxed);
    SECTION_STATS[0].fetch_add(1, Ordering::Relaxed);
    SECTION_STATS[1].fetch_add(bytes, Ordering::Relaxed);
    V2_STATS[0].fetch_add(1, Ordering::Relaxed);
    V2_STATS[1].fetch_add(bytes, Ordering::Relaxed);
    tracing::info!(
        section = format_args!("{section:#x}"),
        bytes,
        free_mb = free.unwrap_or(0) >> 20,
        "a section of the title's pages opened as a host heap: the copies and parts there worth it are let go (VICTORY_SECTIONS_V2)"
    );
    Ok(())
}

/// With [`v2`]: `[start, start + len)` as a buffer in its section's heap,
/// if that is open already; opens nothing.
pub(crate) fn place_in_open(start: u64, len: u64, window: bool) -> Option<Placed> {
    let Cover::Run(section, offset) = cover(start as usize, len as usize) else {
        return None;
    };
    let host = crate::host::host()?;
    let placed = place_in_open_heap(&host.device, section, offset, len)?;
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_add(1, Ordering::Relaxed);
    STATS[at + 1].fetch_add(len, Ordering::Relaxed);
    V2_STATS[6].fetch_add(1, Ordering::Relaxed);
    Some(placed)
}

/// `len` bytes from `offset` of section `section` in its heap, if open.
fn place_in_open_heap(device: &ID3D12Device, section: usize, offset: u64, len: u64) -> Option<Placed> {
    let heap = SECTION_HEAPS.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|h| h.0 == section).map(|h| h.1.clone())?;
    let bytes = views().sections.get(&section).map(|s| s.0)?;
    let at = offset & !(K64 as u64 - 1);
    let size = (offset + len.max(1)).next_multiple_of(K64 as u64) - at;
    if at + size > bytes.next_multiple_of(K64 as u64) {
        return None;
    }
    let buffer = place(device, &heap, at, size).ok()?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (offset - at);
    Some(Placed { buffer, heap, gpu, bias: offset - at })
}

/// The most bytes of a section opened as one heap: it is resident whole.
const SECTION_HEAP_MOST: u64 = 256 << 20;

/// A heap opened on a section, by the section's handle.
struct SectionHeap(usize, ID3D12Heap);

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for SectionHeap {}

static SECTION_HEAPS: std::sync::Mutex<Vec<SectionHeap>> = std::sync::Mutex::new(Vec::new());

/// Since the start, for [`sections_on`]: sections opened as heaps, their
/// bytes (also those gone since); windows cut before a hole, their bytes;
/// then what `xmem` says of its arranging: reservations given a stretch of
/// a section, pages moved, pages not fresh, mapping calls left as they were.
static SECTION_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Bytes of section heaps open now.
static SECTION_BYTES: AtomicU64 = AtomicU64::new(0);

/// Why [`place_in_section_heap`] placed nothing.
enum Refused {
    /// Nothing asked of the host: not committed, too big, out of the section.
    Not,
    /// Over [`most`] or the memory budget.
    Over,
    Host(windows::core::Error),
}

/// What `xmem` arranged so far (`victory_hle`'s `arrange_pages`):
/// reservations given a stretch, pages moved, pages not fresh, calls left.
pub fn title_memory_arranged(all: [u64; 4]) {
    for (i, n) in all.into_iter().enumerate() {
        SECTION_STATS[4 + i].store(n, Ordering::Relaxed);
    }
}

/// Whether `bytes` more may be resident: on a GPU that shares the PC's
/// memory, under 97 % of the budget the system gives it (the shared memory
/// cap of the ROG Xbox Ally X).
fn room_for(bytes: u64) -> bool {
    if !crate::host::integrated() {
        return true;
    }
    crate::host::host().and_then(|h| h.video_memory()).is_none_or(|[budget, used, ..]| used + bytes < budget / 100 * 97)
}

/// `len` bytes from `offset` of committed section `section` as a buffer
/// placed in the section's own heap ([`sections_on`]).
fn place_in_section_heap(device: &ID3D12Device, section: usize, offset: u64, len: u64) -> Result<Placed, Refused> {
    let (committed, bytes) = views().sections.get(&section).map_or((false, 0), |s| (s.1, s.0));
    if !committed || bytes > SECTION_HEAP_MOST {
        return Err(Refused::Not);
    }
    let at = offset & !(K64 as u64 - 1);
    let size = (offset + len.max(1)).next_multiple_of(K64 as u64) - at;
    if at + size > bytes.next_multiple_of(K64 as u64) {
        return Err(Refused::Not);
    }
    let heap = {
        let mut heaps = SECTION_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        match heaps.iter().find(|h| h.0 == section) {
            Some(h) => h.1.clone(),
            None => {
                if SECTION_BYTES.load(Ordering::Relaxed) + bytes > most() || !room_for(bytes) {
                    return Err(Refused::Over);
                }
                // SAFETY-adjacent: the handle is the runtime's, open while a
                // view the title sees is of it (as `beside` assumes).
                let heap = open(device, From::Section(section)).map_err(Refused::Host)?;
                heaps.push(SectionHeap(section, heap.clone()));
                SECTION_BYTES.fetch_add(bytes, Ordering::Relaxed);
                SECTION_STATS[0].fetch_add(1, Ordering::Relaxed);
                SECTION_STATS[1].fetch_add(bytes, Ordering::Relaxed);
                let n = SECTION_STATS[0].load(Ordering::Relaxed);
                if n <= 8 || n.is_power_of_two() {
                    tracing::info!(section = format_args!("{section:#x}"), bytes, n, "a section of the title's pages opened as a host heap (VICTORY_ARRANGE_ALL)");
                }
                heap
            }
        }
    };
    let buffer = place(device, &heap, at, size).map_err(Refused::Host)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (offset - at);
    Ok(Placed { buffer, heap, gpu, bias: offset - at })
}

/// The heap of a section whose handle goes or is given out again: let go
/// (buffers placed in it keep it until they go).
fn section_heap_gone(section: usize) {
    let gone = {
        let mut heaps = SECTION_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        heaps.iter().position(|h| h.0 == section).map(|i| heaps.swap_remove(i))
    };
    if gone.is_some() {
        let bytes = views().sections.get(&section).map_or(0, |s| s.0);
        let _ = SECTION_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |b| Some(b.saturating_sub(bytes)));
    }
}

/// How much of `[at, at + len)` from `at` on the views show as one run of
/// one section, in bytes (`len` if all of it); 0 if no view holds `at`.
fn run_from_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> usize {
    let end = at + len.max(1);
    let Some((&base, &(bytes, section, offset))) = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at) else {
        return 0;
    };
    let delta = base as i128 - offset as i128;
    let mut reached = base + bytes;
    while reached < end {
        match views.get(&reached) {
            Some(&(n, s, o)) if s == section && reached as i128 - o as i128 == delta => reached += n,
            _ => return reached - at,
        }
    }
    len
}

/// A window of title memory outside buffers in place, as [`place_for`]; with
/// [`sections_on`], a window of view memory that is not one run (a hole in
/// it, x40's 2,004 MB, or pages of another section) is cut where its first
/// run ends, if what the ask needs (`need` bytes from `start`) lies before
/// that. Returns what was placed and the bytes it holds from `start`.
pub(crate) fn place_window(start: u64, len: u64, need: u64) -> Option<(Placed, u64)> {
    if sections_on() && level() >= 3 && matches!(cover(start as usize, len as usize), Cover::Holes | Cover::Scattered) {
        let run = run_from_in(&views().views, start as usize, len as usize) as u64;
        if run >= need.max(1) && run < len {
            let placed = place_for(start, run, true)?;
            SECTION_STATS[2].fetch_add(1, Ordering::Relaxed);
            SECTION_STATS[3].fetch_add(run, Ordering::Relaxed);
            return Some((placed, run));
        }
    }
    place_for(start, len, true).map(|placed| (placed, len))
}

/// Something placed elsewhere (`crate::port`) in the same form: counted as
/// [`place_for`] counts, so that [`gone`] takes it off again.
pub(crate) fn counted(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_add(1, Ordering::Relaxed);
    STATS[at + 1].fetch_add(bytes, Ordering::Relaxed);
}

/// What [`place_for`] gave is gone.
pub(crate) fn gone(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_sub(1, Ordering::Relaxed);
    STATS[at + 1].fetch_sub(bytes, Ordering::Relaxed);
}

/// Title memory `[at, at + len)` is about to show something else, or the
/// title is about to decommit, free or protect it: what is in place there
/// is let go (the tables forget it; its heap goes when the last list and
/// slot that hold it do). Called for memory the runtime maps anew; for
/// the runtime to call before the title's own `VirtualFree` once it takes
/// that call over.
pub fn title_memory_freeing(at: usize, len: usize) {
    // Renderer port 1's regions there: no longer what the title shows.
    crate::port::forget(at, len);
    // Nor the parts kept open there ([`keep_parts`]).
    forget_kept(at, len);
    // (Not the title's own free: nothing to try again.)
    if STATS[0].load(Ordering::Relaxed) + STATS[2].load(Ordering::Relaxed) == 0 {
        return;
    }
    let gone = crate::shadow::in_place_let_go(at as u64, len as u64);
    STATS[7].fetch_add(gone, Ordering::Relaxed);
}

/// The line of what is in place, every ten seconds while [`level`] is on.
fn say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    tracing::info!(
        "title memory in place: {} windows {} MB, {} title buffers {} MB (no copy, no refresh, no copy-back); turned down: {} view memory or not private memory committed whole, \
         {} refused by the host, {} over VICTORY_INPLACE_MB; {} let go because their memory changed",
        s[0],
        s[1] >> 20,
        s[2],
        s[3] >> 20,
        s[4],
        s[5],
        s[6],
        s[7]
    );
    let k: Vec<u64> = KEPT_STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    if k.iter().any(|&n| n != 0) {
        let kept = KEPT.lock().unwrap_or_else(|e| e.into_inner()).parts.len();
        tracing::info!(
            "parts of title memory kept open (VICTORY_INPLACE_KEEP): {kept} now; since the start {} asks found theirs kept, {} parts opened and kept, {} let go idle, {} forgotten for the title's frees and the runtime's mappings, {} let go to make room",
            k[0],
            k[1],
            k[2],
            k[3],
            k[4]
        );
    }
    if sections_on() {
        let t: Vec<u64> = SECTION_STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        tracing::info!(
            "title memory in place by section (VICTORY_ARRANGE_ALL): {} sections opened as heaps {} MB ({} MB open now); {} windows cut at a hole {} MB; \
             regions arranged: {} reservations given a stretch of a section, {} pages moved, {} not fresh, {} mapping calls left as they were",
            t[0],
            t[1] >> 20,
            SECTION_BYTES.load(Ordering::Relaxed) >> 20,
            t[2],
            t[3] >> 20,
            t[4],
            t[5],
            t[6],
            t[7]
        );
    }
}

/// What a heap is opened on.
pub(crate) enum From {
    /// A whole `VirtualAlloc` allocation, by its base address.
    Region(usize),
    /// A committed part of one: address and bytes.
    Part(usize, usize),
    /// A section made with `SEC_COMMIT`, by its handle.
    Section(usize),
}

/// Opens a heap on memory the process has.
pub(crate) fn open(device: &ID3D12Device, from: From) -> windows::core::Result<ID3D12Heap> {
    // SAFETY: the calls take an address or a handle and check both
    // themselves; a refusal is an error code.
    unsafe {
        match from {
            From::Region(at) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromAddress(at as *const c_void),
            From::Part(at, bytes) => device.cast::<ID3D12Device13>()?.OpenExistingHeapFromAddress1(at as *const c_void, bytes),
            From::Section(handle) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromFileMapping(HANDLE(handle as *mut c_void)),
        }
    }
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// A buffer of `size` bytes at `offset` (a multiple of 64 KiB) of an
/// opened heap, which shaders may read and write, in the common state.
pub(crate) fn place(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let mut placed: Option<ID3D12Resource> = None;
    // The heap is cross-adapter shared, so the buffer must say so too.
    let flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(heap, offset, &buffer_desc(size, flags), D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    placed.ok_or_else(windows::core::Error::empty)
}

// The title's views of its physical pages, as the runtime maps them: the
// census needs them to say which view memory is one run of a section (one
// placed buffer could show it) and which is scattered pages.

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// By section and byte offset of a 64 KiB page: the address of that
    /// page in every view that shows it. A write through one view of a
    /// page is a write of the bytes every other view shows
    /// (`crate::watch` guards them all).
    pages: BTreeMap<(usize, u64), Vec<usize>>,
    /// Of those, how many are shown more than once.
    pages_twice: usize,
    /// Sections by handle: bytes, and whether made committed. (Maps: with
    /// the runtime's `VICTORY_SECTION_MB` the title's pages are in
    /// thousands of small sections.)
    sections: BTreeMap<usize, (u64, bool)>,
    /// Our own view of a whole section, by its handle (0: the host gave
    /// none), made when first asked for ([`beside`]) and kept.
    whole: BTreeMap<usize, usize>,
}

/// Read by many threads at once (write faults, landings), changed when the
/// runtime maps or unmaps.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    views: BTreeMap::new(),
    pages: BTreeMap::new(),
    pages_twice: 0,
    sections: BTreeMap::new(),
    whole: BTreeMap::new(),
});

fn views() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_mut() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// The runtime made a section of `bytes` for physical pages; `committed`
/// if with `SEC_COMMIT` (only such a section can be opened as a heap).
pub fn title_memory_section(section: usize, bytes: u64, committed: bool) {
    // A heap of the section that had this handle before is not of this one.
    section_heap_gone(section);
    let mut v = views_mut();
    // A handle's number given out again: the view was of the section that
    // had it before (it stays mapped: someone may be writing through it).
    v.whole.remove(&section);
    v.sections.insert(section, (bytes, committed));
}

/// The runtime lets go of a section, and of its handle: no view the title
/// sees is of it any more, and [`beside`]'s view goes.
pub fn title_memory_section_gone(section: usize) {
    section_heap_gone(section);
    let whole = views_mut().whole.remove(&section);
    if let Some(base) = whole.filter(|&base| base != 0) {
        // SAFETY: a view of ours. Who writes through it found the section
        // in a view the title saw and holds off its unmapping
        // (`crate::watch::title_memory_reading`), which came before this.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut c_void }) };
    }
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    {
        let mut v = views_mut();
        v.views.insert(at, (len, section, offset));
        for k in 0..len.div_ceil(K64) {
            let shown = v.pages.entry((section, offset + (k * K64) as u64)).or_default();
            shown.push(at + k * K64);
            let twice = shown.len() == 2;
            v.pages_twice += usize::from(twice);
        }
    }
    // This view is writable from now on: a guard over the same bytes at
    // another view must look at them again, and the pages are noted written
    // there (`crate::watch`).
    crate::watch::views_mapped(section, offset, len);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    let mut v = views_mut();
    if v.views.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let gone: Vec<usize> = first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    for base in gone {
        let Some((bytes, section, offset)) = v.views.remove(&base) else {
            continue;
        };
        for k in 0..bytes.div_ceil(K64) {
            let key = (section, offset + (k * K64) as u64);
            if let Some(pages) = v.pages.get_mut(&key) {
                let page = base + k * K64;
                let before = pages.len();
                pages.retain(|&shown| shown != page);
                let after = pages.len();
                if after == 0 {
                    v.pages.remove(&key);
                }
                v.pages_twice = v.pages_twice.saturating_sub(usize::from(before >= 2 && after < 2));
            }
        }
    }
}

/// The 64 KiB pages of `[start, end)` that the title shows at other
/// addresses too, in address order, each with those; not the ones it shows
/// in very many views (`crate::watch::MANY_VIEWS`).
pub(crate) fn shown_elsewhere(start: usize, end: usize) -> Vec<(usize, Vec<usize>)> {
    let v = views();
    let mut out = Vec::new();
    if start >= end || v.pages_twice == 0 {
        return out;
    }
    let first = v.views.range(..=start).next_back().filter(|(base, view)| *base + view.0 > start).map(|(base, _)| *base);
    for (&base, &(bytes, section, offset)) in v.views.range(first.unwrap_or(start)..end) {
        let from = start.max(base) & !(K64 - 1);
        for page in (from..end.min(base + bytes)).step_by(K64) {
            let Some(shown) = v.pages.get(&(section, offset + (page - base) as u64)) else {
                continue;
            };
            if (2..=crate::watch::MANY_VIEWS).contains(&shown.len()) {
                out.push((page, shown.iter().copied().filter(|&at| at != page).collect()));
            }
        }
    }
    out
}

/// The address of the 64 KiB page shown at `page` in every title view that
/// shows it, `page`'s own address included; empty if `page` is not a view.
pub(crate) fn pages_of(page: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(bytes, section, offset))) = v.views.range(..=page).next_back() else {
        return Vec::new();
    };
    let within = page.wrapping_sub(base);
    if within >= bytes || !within.is_multiple_of(K64) {
        return Vec::new();
    }
    v.pages.get(&(section, offset + within as u64)).cloned().unwrap_or_default()
}

/// The title views that show any of the physical bytes `[offset, offset +
/// len)` of `section`, as `(address, bytes)` ranges in address order; not
/// those of a page shown in very many views (`MANY_VIEWS`).
pub(crate) fn views_of_section(section: usize, offset: u64, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let v = views();
    let end = offset.saturating_add(len as u64);
    let mut pages: Vec<usize> = Vec::new();
    let mut at = offset - offset % K64 as u64;
    while at < end {
        if let Some(shown) = v.pages.get(&(section, at))
            && shown.len() <= crate::watch::MANY_VIEWS
        {
            pages.extend(shown.iter().copied());
        }
        match at.checked_add(K64 as u64) {
            Some(next) => at = next,
            None => break,
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for page in pages {
        match runs.last_mut() {
            Some((first, bytes)) if *first + *bytes == page => *bytes += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

/// How many bytes of `[at, at + len)` views of physical pages show; `None`
/// if no view touches it (nothing is mapped there, or memory of another
/// kind). The runtime's own record of what it mapped: no question to the
/// host.
pub(crate) fn shown_bytes(at: usize, len: usize) -> Option<u64> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let (mut there, mut any) = (0u64, false);
    for (&base, view) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from < to {
            there += (to - from) as u64;
            any = true;
        }
    }
    any.then_some(there)
}

/// What of `[at, at + len)` views of physical pages show, in order, pieces
/// that touch as one: (address, bytes). Empty: nothing, or memory of another
/// kind.
pub(crate) fn shown_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&base, view) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from >= to {
            continue;
        }
        match runs.last_mut() {
            Some((run, bytes)) if *run + *bytes == from => *bytes += to - from,
            _ => runs.push((from, to - from)),
        }
    }
    runs
}

/// How the views cover `[at, at + len)`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Cover {
    /// No view holds its first byte.
    None,
    /// Views hold a part of it only.
    Holes,
    /// Views hold all of it, from more than one place.
    Scattered,
    /// All of it is one run of one section: the section and the offset of
    /// `at` in it.
    Run(usize, u64),
}

fn cover_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> Cover {
    let end = at + len.max(1);
    let Some((&base, &(bytes, section, offset))) = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at) else {
        return Cover::None;
    };
    let first = (section, offset + (at - base) as u64);
    let (mut reached, mut one) = (base + bytes, true);
    while reached < end {
        let Some(&(bytes, s, o)) = views.get(&reached) else {
            return Cover::Holes;
        };
        one &= s == first.0 && o == first.1 + (reached - at) as u64;
        reached += bytes;
    }
    if one { Cover::Run(first.0, first.1) } else { Cover::Scattered }
}

/// [`Cover`] of `[at, at + len)` by the title's views as they are now.
pub(crate) fn cover(at: usize, len: usize) -> Cover {
    cover_in(&views().views, at, len)
}

/// The whole stretch of views around `[at, at + len)` that follow one
/// another in memory and in one section alike, if the range is one run of a
/// section ([`Cover::Run`]): its first address, its bytes, the section and
/// the offset of its first byte in it.
pub(crate) fn stretch(at: usize, len: usize) -> Option<(usize, usize, usize, u64)> {
    let v = views();
    stretch_in(&v.views, at, len)
}

fn stretch_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> Option<(usize, usize, usize, u64)> {
    let Cover::Run(section, offset) = cover_in(views, at, len) else {
        return None;
    };
    // Every view of the stretch has the same address less section offset.
    let delta = at as i128 - offset as i128;
    let follows = |a: usize, s: usize, o: u64| s == section && a as i128 - o as i128 == delta;
    let (&first, &(n, _, _)) = views.range(..=at).next_back()?;
    let mut start = first;
    for (&a, &(n, s, o)) in views.range(..first).rev() {
        if a + n != start || !follows(a, s, o) {
            break;
        }
        start = a;
    }
    let mut stop = first + n;
    for (&a, &(n, s, o)) in views.range(first + 1..) {
        if a != stop || !follows(a, s, o) {
            break;
        }
        stop = a + n;
    }
    Some((start, stop - start, section, (start as i128 - delta) as u64))
}

/// Another address of the title memory `[at, at + len)`, if it is a view of
/// the title's pages, all of it one run of a section: in a view of ours of
/// the whole section, which is never guarded (`crate::watch`) nor changed.
///
/// The section's pages are reserved and the runtime commits each before it
/// shows it, which holds for every view of the section. The caller holds
/// `crate::watch::title_memory_reading`: until it lets go the title sees
/// the same pages at `at`.
pub(crate) fn beside(at: usize, len: usize) -> Option<usize> {
    let known = {
        let v = views();
        let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
            return None;
        };
        v.whole.get(&section).map(|&base| (base, offset))
    };
    if let Some((base, offset)) = known {
        return (base != 0).then(|| base + offset as usize);
    }
    let mut v = views_mut();
    let Cover::Run(section, offset) = cover_in(&v.views, at, len) else {
        return None;
    };
    let base = match v.whole.get(&section).copied() {
        Some(base) => base,
        None => {
            let &(bytes, _) = v.sections.get(&section)?;
            // SAFETY: the whole of a section the runtime made; a view the
            // title sees is of it, so its handle is open.
            let base = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, 0, 0, bytes as usize) }.Value as usize;
            if base == 0 {
                tracing::warn!(error = %std::io::Error::last_os_error(), "no view of the title's pages beside its own");
            }
            v.whole.insert(section, base);
            base
        }
    };
    (base != 0).then(|| base + offset as usize)
}

/// Our own address of the 64 KiB page the title sees at `page` ([`beside`]),
/// and every address the title sees it at (0: no more); `None` if the page is
/// in no view of a section, or in very many. While the caller holds
/// `crate::watch::title_memory_reading`.
pub(crate) fn beside_page(page: usize) -> Option<(usize, [usize; 8])> {
    for asked in [false, true] {
        {
            let v = views();
            let (&base, &(bytes, section, offset)) = v.views.range(..=page).next_back()?;
            let within = page.wrapping_sub(base);
            if within >= bytes || !within.is_multiple_of(K64) {
                return None;
            }
            let offset = offset + within as u64;
            if let Some(&whole) = v.whole.get(&section) {
                let mut shown = [0; 8];
                let all = v.pages.get(&(section, offset))?;
                shown.get_mut(..all.len())?.copy_from_slice(all);
                return (whole != 0).then(|| (whole + offset as usize, shown));
            }
        }
        if asked || beside(page, K64).is_none() {
            return None;
        }
    }
    None
}

/// Whether `[at, at + len)` is private memory, all committed and
/// read-write: what [`From::Part`] takes. One question to Windows (it
/// walks the page tables to the end of the pages that share the first
/// one's state: a millisecond in the title's big blocks, so ask when a
/// copy is made, not when it is used).
pub(crate) fn private_whole(at: usize, len: usize) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == mem::MEM_COMMIT
        && info.Type == mem::MEM_PRIVATE
        && info.Protect == mem::PAGE_READWRITE
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= at.saturating_add(len)
}

fn hr<T>(result: &windows::core::Result<T>) -> String {
    match result {
        Ok(_) => "ok".to_owned(),
        Err(e) => format!("REFUSED {:#010x} ({})", e.code().0, e.message().trim()),
    }
}

/// A queue, a list and a fence of the probe's own on `device`: nothing of
/// the host's submissions is touched.
pub(crate) struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    done: u64,
    event: HANDLE,
}

impl Drop for Rig {
    fn drop(&mut self) {
        // SAFETY: our event.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.event);
        }
    }
}

impl Rig {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Rig> {
        // SAFETY: plain creation of objects of our own.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Rig { device: device.clone(), queue, allocator, list, fence, done: 0, event })
        }
    }

    /// Records with `record`, runs it and waits (ten seconds at most).
    fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> windows::core::Result<()> {
        // SAFETY: our own list and queue, one run at a time.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            record(&self.list);
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.done += 1;
            self.queue.Signal(&self.fence, self.done)?;
            self.fence.SetEventOnCompletion(self.done, self.event)?;
            if WaitForSingleObject(self.event, 10_000).0 != 0 {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            self.device.GetDeviceRemovedReason()
        }
    }

    fn committed(&self, kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE), state, None, &mut buffer)?
        };
        buffer.ok_or_else(windows::core::Error::empty)
    }

    /// What the GPU reads of `size` bytes of `resource` from `offset`.
    pub(crate) fn fetch(&mut self, resource: &ID3D12Resource, offset: u64, size: usize) -> windows::core::Result<Vec<u8>> {
        let back = self.committed(D3D12_HEAP_TYPE_READBACK, size as u64, D3D12_RESOURCE_STATE_COPY_DEST)?;
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(&back, 0, resource, offset, size as u64) })?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds `size` bytes until unmapped.
        unsafe {
            back.Map(0, None, Some(&mut data))?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), size).to_vec();
            back.Unmap(0, None);
            Ok(bytes)
        }
    }

    /// The GPU writes `bytes` at `offset` of `resource` (a copy).
    pub(crate) fn store(&mut self, resource: &ID3D12Resource, offset: u64, bytes: &[u8]) -> windows::core::Result<()> {
        let up = self.committed(D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds the buffer's bytes until unmapped.
        unsafe {
            up.Map(0, None, Some(&mut data))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
            up.Unmap(0, None);
        }
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(resource, offset, &up, 0, bytes.len() as u64) })
    }

    /// A compute shader stores, through a root unordered-access view at
    /// `gpu`, the sum of the buffer's first two words in its third.
    fn shade(&mut self, gpu: u64) -> windows::core::Result<()> {
        const SOURCE: &str = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b : register(u0);\n[RootSignature(RS)]\n[numthreads(1, 1, 1)]\nvoid main() { b.Store(8, b.Load(0) + b.Load(4)); }\n";
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; then the
        // blob's own bytes, which hold the root signature too.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("inplace"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None)?;
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        // SAFETY: an open list of ours; the view names a live buffer.
        self.run(|list| unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, gpu);
            list.Dispatch(1, 1, 1);
        })
    }

    /// Milliseconds the card takes to copy `bytes` of `from` into its own
    /// memory, the best of three.
    fn copy_ms(&mut self, from: &ID3D12Resource, bytes: u64) -> windows::core::Result<f64> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut to: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None, &mut to)?
        };
        let to = to.ok_or_else(windows::core::Error::empty)?;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            // SAFETY: two live buffers of `bytes` bytes or more.
            self.run(|list| unsafe { list.CopyBufferRegion(&to, 0, from, 0, bytes) })?;
            best = best.min(started.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(best)
    }
}

fn fill(at: *mut u8, len: usize, seed: u8) {
    for i in 0..len {
        // SAFETY: the caller's own committed memory of `len` bytes.
        unsafe { at.add(i).write((i as u8).wrapping_mul(31).wrapping_add(seed)) };
    }
}

fn same(at: *const u8, bytes: &[u8]) -> bool {
    // SAFETY: the caller's own committed memory of that length.
    unsafe { std::slice::from_raw_parts(at, bytes.len()) == bytes }
}

/// The process's working set in MB.
fn working_set_mb() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut counters, counters.cb) };
    counters.WorkingSetSize as u64 >> 20
}

/// What the probe found. The lines are the whole account; the flags are
/// what the stages build on.
#[derive(Default)]
pub(crate) struct Probe {
    pub(crate) lines: Vec<String>,
    /// A part of private, write-watched memory opens, a buffer in it shows
    /// the memory's bytes to the GPU, also those the CPU wrote afterwards.
    pub(crate) part_reads: bool,
    /// What the GPU writes there (a copy, and a shader through unordered
    /// access) the CPU reads at the memory's address.
    pub(crate) part_writes: bool,
    /// The same two for a committed section, through a view of it.
    pub(crate) section_reads: bool,
    pub(crate) section_writes: bool,
    /// The section's heap outlives the view: the GPU's write with no view
    /// mapped shows in a view mapped afterwards.
    pub(crate) section_outlives_views: bool,
    /// A section made with `SEC_RESERVE` (as `xmem` makes the page pool)
    /// was refused.
    pub(crate) reserved_section_refused: bool,
}

/// Tries the openings on memory of the probe's own, made the way `xmem`
/// makes title memory, with a queue of its own on `device`; `memory`
/// gives the card's memory account (`Host::video_memory`) where there is
/// one. Nothing of the title's is touched. `mb` is the size of the cost
/// measurement (0 leaves it out).
pub(crate) fn probe(device: &ID3D12Device, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) -> Probe {
    let mut p = Probe::default();
    let mut rig = match Rig::new(device) {
        Ok(rig) => rig,
        Err(e) => {
            p.lines.push(format!("no queue of its own: {e}"));
            return p;
        }
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query that fills our structure.
    let _ = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) };
    p.lines.push(format!(
        "the device: ID3D12Device3 {}, ID3D12Device13 {} (parts of an allocation); cross-adapter row-major textures {}; heap tier {}",
        device.cast::<ID3D12Device3>().is_ok(),
        device.cast::<ID3D12Device13>().is_ok(),
        options.CrossAdapterRowMajorTextureSupported.as_bool(),
        options.ResourceHeapTier.0
    ));
    // SAFETY: memory of the probe's own, made and released here; every
    // address used lies inside it.
    unsafe {
        private(&mut p, &mut rig);
        section(&mut p, &mut rig);
        if mb > 0 {
            cost(&mut p, &mut rig, memory, mb);
        }
    }
    p.lines.push(format!(
        "VERDICT: private memory in place: reads {}, writes {}; the page pool's section in place: reads {}, writes {}, whatever the views do {}; \
         a reserved section is refused {} (the pool must be made committed to be opened)",
        p.part_reads, p.part_writes, p.section_reads, p.section_writes, p.section_outlives_views, p.reserved_section_refused
    ));
    p
}

fn describe(heap: &ID3D12Heap) -> String {
    // SAFETY: a plain query.
    let d = unsafe { heap.GetDesc() };
    format!(
        "heap of {} KiB: type {} (4 = custom), CPU pages {} (3 = write-back), pool {} (1 = the PC's memory), alignment {}, flags {:#x} (0x1 shared, 0x20 cross-adapter, 0x200 write watch, 0x400 shader atomics)",
        d.SizeInBytes >> 10,
        d.Properties.Type.0,
        d.Properties.CPUPageProperty.0,
        d.Properties.MemoryPoolPreference.0,
        d.Alignment,
        d.Flags.0
    )
}

/// Private memory, reserved as `xmem` reserves the title's heaps
/// (committed, read-write, write-watched): a part of it opened.
unsafe fn private(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 64 * K64;
    // SAFETY (the whole function): the allocation below, `SIZE` bytes.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if base.is_null() {
            p.lines.push("private memory: none to try with".to_owned());
            return;
        }
        // The part: 16 pages from the 16th on.
        let (at, bytes) = (base.add(16 * K64), 16 * K64);
        let whole = open(&rig.device, From::Region(base as usize));
        p.lines.push(format!("private memory, the whole allocation (OpenExistingHeapFromAddress): {}", hr(&whole)));
        drop(whole);
        let opened = open(&rig.device, From::Part(at as usize, bytes));
        p.lines.push(format!("private memory, a part of it (OpenExistingHeapFromAddress1): {}", hr(&opened)));
        if let Ok(heap) = &opened {
            p.lines.push(format!("  {}", describe(heap)));
            let placed = place(&rig.device, heap, K64 as u64, 4 * K64 as u64);
            p.lines.push(format!("  a buffer placed in it (cross-adapter, unordered access): {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = at.add(K64);
                fill(memory, 4 * K64, 1);
                let first = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                fill(memory, 4 * K64, 77);
                let second = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                p.part_reads = first && second;
                p.lines.push(format!("  the GPU reads the memory's bytes: {first}; and those the CPU wrote afterwards, with no call in between: {second}"));
                mem::ResetWriteWatch(base.cast(), SIZE);
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x5a).collect();
                let copied = rig.store(buffer, 4096, &new).is_ok() && same(memory.add(4096), &new);
                let (mut found, mut count, mut granularity) = ([0usize; 64], 64usize, 0u32);
                let watched = mem::GetWriteWatch(0, base.cast(), SIZE, found.as_mut_ptr().cast(), &mut count, &mut granularity) == 0;
                memory.cast::<[u32; 3]>().write([40, 2, 0]);
                let shaded = rig.shade(buffer.GetGPUVirtualAddress());
                let shader = shaded.is_ok() && memory.cast::<[u32; 3]>().read()[2] == 42;
                p.part_writes = copied && shader;
                p.lines.push(format!(
                    "  the CPU reads at the memory's address what the GPU wrote: by a copy {copied}; by a shader through unordered access {shader} ({}); \
                     write watching saw {} of the copy's 16 pages{}",
                    hr(&shaded),
                    if watched { count } else { 0 },
                    if watched { "" } else { " (the asking failed)" }
                ));
            }
            // What the title can still do with the pages while the heap stands.
            let mut old = 0;
            let protect_in = mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
            if protect_in {
                mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READWRITE, &mut old);
            }
            let decommit_in = mem::VirtualFree(at.add(9 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            let decommit_out = mem::VirtualFree(base.add(40 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            p.lines.push(format!(
                "  with the heap standing, the title's own calls: read-only inside the part {protect_in}, decommit inside {decommit_in}, decommit outside {decommit_out} \
                 (false inside means the heap must go before the title frees or guards those pages)"
            ));
            drop(placed);
        }
        drop(opened);
        let freed = mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0;
        p.lines.push(format!("  released after the heap went: {freed}"));
    }
}

/// A section and a view of it in a placeholder, as `xmem` maps physical
/// pages: reserved (as it is made today) and committed.
unsafe fn section(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 32 * K64;
    // SAFETY (the whole function): the sections, placeholder and views
    // made below.
    unsafe {
        let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let reserved = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE, 0, SIZE as u32, std::ptr::null());
        if !reserved.is_null() {
            let opened = open(&rig.device, From::Section(reserved as usize));
            p.reserved_section_refused = opened.is_err();
            p.lines.push(format!("a section made reserved, as the page pool is today (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
            drop(opened);
            windows_sys::Win32::Foundation::CloseHandle(reserved);
        }
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, SIZE as u32, std::ptr::null());
        let hole = mem::VirtualAlloc2(process, std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
        if handle.is_null() || hole.is_null() {
            p.lines.push("a committed section: none to try with".to_owned());
            return;
        }
        // Pages 4..12 of the section at the placeholder's start.
        mem::VirtualFree(hole.cast(), 8 * K64, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
        let view = mem::MapViewOfFile3(handle, process, hole.cast(), (4 * K64) as u64, 8 * K64, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
        let opened = open(&rig.device, From::Section(handle as usize));
        p.lines.push(format!("a section made committed (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
        let mut unmapped = false;
        if let (Ok(heap), false) = (&opened, view.Value.is_null()) {
            p.lines.push(format!("  {}", describe(heap)));
            // The section's page 5 is the view's second page.
            let placed = place(&rig.device, heap, 5 * K64 as u64, 2 * K64 as u64);
            p.lines.push(format!("  a buffer placed at the section's offset of a view's pages: {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = hole.add(K64);
                fill(memory, 2 * K64, 3);
                p.section_reads = rig.fetch(buffer, 0, 2 * K64).is_ok_and(|got| same(memory, &got));
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x33).collect();
                p.section_writes = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The guard of `watch.rs`: the view read-only.
                let mut old = 0;
                let guarded = mem::VirtualProtect(memory.cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x44).collect();
                let through = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The view goes; the GPU writes; another view shows it.
                unmapped = mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x55).collect();
                let stored = rig.store(buffer, 0, &new).is_ok();
                let other = mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, (5 * K64) as u32, K64);
                p.section_outlives_views = unmapped && stored && !other.Value.is_null() && same(other.Value.cast(), &new);
                p.lines.push(format!(
                    "  the GPU reads the view's bytes {}; the CPU reads through the view what the GPU wrote {}; the view made read-only under the heap {guarded}, \
                     and the GPU writes it all the same {through}; the view unmapped under the heap {unmapped}, the GPU's write then shows in a view mapped afterwards {}",
                    p.section_reads, p.section_writes, p.section_outlives_views
                ));
                if !other.Value.is_null() {
                    mem::UnmapViewOfFile(other);
                }
            }
        }
        drop(opened);
        if !unmapped && !view.Value.is_null() {
            mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER);
        }
        windows_sys::Win32::Foundation::CloseHandle(handle);
        // The placeholder was split in two: each half is released.
        mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
        mem::VirtualFree(hole.add(8 * K64).cast(), 0, mem::MEM_RELEASE);
    }
}

/// What opening costs, on `mb` MB each of private memory never touched
/// and of a committed section never touched: the time, the working set,
/// the card's account of the PC's memory shared with it; and how fast the
/// card copies out of such a heap against a shared buffer of today's kind.
unsafe fn cost(p: &mut Probe, rig: &mut Rig, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) {
    let bytes = mb << 20;
    let shared = || memory().map_or(0, |m| m[3] >> 20);
    let ms = |speed: Option<f64>| speed.map_or("?".to_owned(), |ms| format!("{ms:.1}"));
    // SAFETY (the whole function): the allocation and the section below.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), bytes, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if !base.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Part(base as usize, bytes));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of private memory never touched: {}; opened in {took:.1} ms; working set {set} -> {} MB; shared with the card {account} -> {} MB; \
                 the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, (bytes as u64 >> 32) as u32, bytes as u32, std::ptr::null());
        if !handle.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Section(handle as usize));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let (set_opened, account_opened) = (working_set_mb(), shared());
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of a committed section never touched: {}; opened in {took:.1} ms; working set {set} -> {set_opened} -> after the card read all of it {} MB; \
                 shared with the card {account} -> {account_opened} -> {} MB; the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            windows_sys::Win32::Foundation::CloseHandle(handle);
        }
        // Today's kind of host copy, for the comparison.
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let made = rig.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(bytes as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        );
        if let (Ok(()), Some(buffer)) = (made, buffer) {
            let speed = rig.copy_ms(&buffer, bytes as u64).ok();
            p.lines.push(format!("cost, for comparison: the card copies {mb} MB out of a shared buffer of today's kind in {} ms", ms(speed)));
        }
    }
}

// The census: which of the title memory that has host copies today could
// be opened, and by which opening.

/// Counts and bytes by kind, in the order of [`KINDS`].
#[derive(Default, Clone, Copy)]
struct Tally([(u64, u64); 6]);

const KINDS: [&str; 6] = [
    "private, committed whole (a part can be opened)",
    "view memory, one run of a section (one placed buffer)",
    "view memory, scattered pages",
    "view memory with unmapped pages",
    "private but not committed whole, or guarded",
    "other",
];

fn kind_of(at: usize, len: usize, known: &mut Vec<(usize, usize)>) -> usize {
    match cover(at, len) {
        Cover::Run(..) => return 1,
        Cover::Scattered => return 2,
        Cover::Holes => return 3,
        Cover::None => {}
    }
    let end = at + len;
    if known.iter().any(|&(from, to)| from <= at && end <= to) {
        return 0;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    if n == 0 {
        return 5;
    }
    let reach = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    if info.Type == mem::MEM_PRIVATE && info.State == mem::MEM_COMMIT && info.Protect == mem::PAGE_READWRITE {
        known.push((info.BaseAddress as usize, reach));
        return if reach >= end { 0 } else { 4 };
    }
    match info.Type {
        mem::MEM_PRIVATE => 4,
        mem::MEM_MAPPED => 3,
        _ => 5,
    }
}

/// The census lines for `spans` (start, bytes, whether a window outside
/// buffers).
fn census_of(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let mut known = Vec::new();
    let (mut buffers, mut windows) = (Tally::default(), Tally::default());
    for &(start, len, window) in spans {
        let kind = kind_of(start as usize, len as usize, &mut known);
        let tally = if window { &mut windows } else { &mut buffers };
        tally.0[kind].0 += 1;
        tally.0[kind].1 += len;
    }
    let mut lines = Vec::new();
    for (name, tally) in [("title buffers", buffers), ("windows outside buffers", windows)] {
        let all = tally.0.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        lines.push(format!("census, {name}: {} of {} MB", all.0, all.1 >> 20));
        for (kind, &(n, bytes)) in KINDS.iter().zip(&tally.0) {
            if n > 0 {
                lines.push(format!("census,   {kind}: {n} of {} MB", bytes >> 20));
            }
        }
    }
    let v = views();
    let (count, bytes) = (v.views.len(), v.views.values().map(|view| view.0 as u64).sum::<u64>());
    let pages = v.views.values().filter(|view| view.0 == K64).count();
    let big = v.views.values().map(|view| view.0).max().unwrap_or(0);
    lines.push(format!(
        "census, the title's views of physical pages: {count} of {} MB; {pages} of them one 64 KiB page; the longest {} MB",
        bytes >> 20,
        big >> 20
    ));
    // Alike sections said once, with how many (the runtime's
    // `VICTORY_SECTION_MB` makes thousands of 2 MB ones).
    let mut alike: BTreeMap<(u64, bool), usize> = BTreeMap::new();
    for &kind in v.sections.values() {
        *alike.entry(kind).or_default() += 1;
    }
    for ((bytes, committed), count) in alike {
        lines.push(format!(
            "census, {count} section(s) of {} MB, {}",
            bytes >> 20,
            if committed { "committed: it can be opened as one heap" } else { "reserved: refused as a heap until it is made with SEC_COMMIT" }
        ));
    }
    lines
}

/// With [`probe_level`] 2: one part of the title's own private memory
/// (the start of the biggest such title buffer, 4 MiB at most) is opened
/// for a moment, a buffer placed, 64 KiB read by the GPU and compared
/// with what the CPU reads there (the title may be writing it meanwhile:
/// the count of equal bytes is given), and all of it released. While the
/// heap stands (milliseconds) a `VirtualFree` of the title's on those
/// pages would fail.
fn real_part(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let Some(host) = crate::host::host() else {
        return Vec::new();
    };
    let mut known = Vec::new();
    let found = spans
        .iter()
        .filter(|s| !s.2 && s.1 >= 2 * K64 as u64)
        .filter(|s| kind_of(s.0 as usize, s.1 as usize, &mut known) == 0)
        .max_by_key(|s| s.1);
    let Some(&(start, len, _)) = found else {
        return vec!["the title's memory: no title buffer in private, committed memory to try".to_owned()];
    };
    let at = (start as usize).next_multiple_of(K64);
    let bytes = ((start + len) as usize).saturating_sub(at).min(4 << 20) & !(K64 - 1);
    if bytes == 0 || !private_whole(at, bytes) {
        return vec!["the title's memory: the buffer found holds no whole 64 KiB page that is still committed".to_owned()];
    }
    let mut lines = Vec::new();
    let (set, started) = (working_set_mb(), std::time::Instant::now());
    let opened = open(&host.device, From::Part(at, bytes));
    lines.push(format!(
        "the title's memory, {} KiB at {at:#x} (of the title buffer {start:#x}+{len:#x}): {}; in {:.1} ms; working set {set} -> {} MB",
        bytes >> 10,
        hr(&opened),
        started.elapsed().as_secs_f64() * 1000.0,
        working_set_mb()
    ));
    if let Ok(heap) = &opened {
        let placed = place(&host.device, heap, 0, bytes as u64);
        lines.push(format!("  a buffer placed over it: {}", hr(&placed)));
        if let (Ok(buffer), Ok(mut rig)) = (&placed, Rig::new(&host.device)) {
            let mut before = vec![0u8; K64];
            crate::host::copy_mapped(before.as_mut_ptr(), at as *const u8, K64, false);
            let got = rig.fetch(buffer, 0, K64);
            let mut after = vec![0u8; K64];
            crate::host::copy_mapped(after.as_mut_ptr(), at as *const u8, K64, false);
            match got {
                Ok(got) => {
                    let equal = (0..K64).filter(|&i| got[i] == before[i] || got[i] == after[i]).count();
                    let zeros = got.iter().filter(|&&b| b == 0).count();
                    lines.push(format!(
                        "  the GPU read 64 KiB of the title's own bytes: {equal} of {K64} equal to what the CPU read just before or just after ({zeros} of them zero)"
                    ));
                }
                Err(e) => lines.push(format!("  the GPU's read failed: {e}")),
            }
        }
    }
    lines
}

/// Called once a second by the thread that submits, before a submission
/// (`host::sweep`): with [`probe_level`], the probe at the first call, the
/// census (on a thread of its own: it asks Windows about every copy) 30
/// and 150 seconds later.
pub(crate) fn tick() {
    if level() > 0 {
        say();
        sweep_kept();
    }
    if probe_level() == 0 {
        return;
    }
    static STARTED: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms().max(1);
    let started = match STARTED.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            let Some(host) = crate::host::host() else {
                return;
            };
            let mb = std::env::var("VICTORY_INPLACE_PROBE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64usize);
            let took = std::time::Instant::now();
            let probe = probe(&host.device, &|| host.video_memory(), mb.min(1024));
            for line in &probe.lines {
                tracing::info!("in place probe: {line}");
            }
            tracing::info!("in place probe: took {:.0} ms", took.elapsed().as_secs_f64() * 1000.0);
            now
        }
        Err(started) => started,
    };
    let due = match DONE.load(Ordering::Relaxed) {
        0 => now >= started + 30_000,
        1 => now >= started + 150_000,
        _ => false,
    };
    if due {
        let which = DONE.fetch_add(1, Ordering::Relaxed);
        std::thread::spawn(move || {
            let spans = crate::shadow::spans();
            for line in census_of(&spans) {
                tracing::info!("in place {line}");
            }
            if which == 0 && probe_level() >= 2 {
                for line in real_part(&spans) {
                    tracing::info!("in place probe: {line}");
                }
            }
        });
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Views as the runtime tells them: a range inside one view, or over
    /// views that continue each other in one section, is one run; over
    /// views from elsewhere it is scattered; over a gap it has holes.
    #[test]
    fn the_views_say_how_much_of_a_range_is_there() {
        const K64: usize = 64 << 10;
        // Addresses nothing has: only the record is asked.
        let at = 0x7ff1_0000_0000_usize;
        for (block, blocks) in [(0, 1), (1, 1), (4, 2)] {
            super::title_memory_view(at + block * K64, blocks * K64, 7, 0);
        }
        let shown = |from: usize, len: usize| super::shown_bytes(at + from, len);
        assert_eq!(shown(0, 8 * K64), Some(4 * K64 as u64));
        assert_eq!(shown(100, K64), Some(K64 as u64));
        assert_eq!(shown(K64 + 100, 2 * K64), Some(K64 as u64 - 100));
        assert_eq!(shown(5 * K64 + 1, 10), Some(10));
        assert_eq!(shown(2 * K64, 2 * K64), None);
        assert_eq!(shown(6 * K64, 2 * K64), None);
        // The same as runs: views that touch are one, cut to the range.
        let runs = |from: usize, len: usize| super::shown_runs(at + from, len);
        assert_eq!(runs(0, 8 * K64), vec![(at, 2 * K64), (at + 4 * K64, 2 * K64)]);
        assert_eq!(runs(100, K64), vec![(at + 100, K64)]);
        assert_eq!(runs(5 * K64 + 1, 10), vec![(at + 5 * K64 + 1, 10)]);
        assert_eq!(runs(2 * K64, 2 * K64), vec![]);
        super::views_gone(at + K64, K64);
        assert_eq!(shown(0, 2 * K64), Some(K64 as u64));
        assert_eq!(runs(0, 2 * K64), vec![(at, K64)]);
        super::views_gone(at, 8 * K64);
        assert_eq!(shown(0, 8 * K64), None);
    }

    #[test]
    fn views_say_what_one_placed_buffer_could_show() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        views.insert(at, (4 * K64, 9, 16 * K64 as u64));
        // Continues the first in the section.
        views.insert(at + 4 * K64, (2 * K64, 9, 20 * K64 as u64));
        // Follows in address, from elsewhere in the section.
        views.insert(at + 6 * K64, (K64, 9, 3 * K64 as u64));
        // After a gap of one page.
        views.insert(at + 8 * K64, (K64, 9, 4 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 2 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 5 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at, 7 * K64), Cover::Scattered);
        assert_eq!(cover_in(&views, at + 6 * K64, 3 * K64), Cover::Holes);
        assert_eq!(cover_in(&views, at + 7 * K64, K64), Cover::None);
        assert_eq!(cover_in(&views, at - K64, 2 * K64), Cover::None);
    }

    /// The stretch around a run: views on both sides that follow in memory
    /// and in the section, up to a view from elsewhere or a gap.
    #[test]
    fn a_stretch_is_the_views_around_a_run_that_follow_in_the_section() {
        let mut views = BTreeMap::new();
        let at = 0x7_2000_0000usize;
        // From elsewhere in the section, just below.
        views.insert(at - K64, (K64, 9, 40 * K64 as u64));
        for (k, n) in [(0usize, 2usize), (2, 3), (5, 1)] {
            views.insert(at + k * K64, (n * K64, 9, ((10 + k) * K64) as u64));
        }
        // Next in memory, of another section; then a gap.
        views.insert(at + 6 * K64, (K64, 8, 16 * K64 as u64));
        views.insert(at + 8 * K64, (K64, 9, 18 * K64 as u64));
        let whole = Some((at, 6 * K64, 9, 10 * K64 as u64));
        assert_eq!(stretch_in(&views, at + 3 * K64 + 5, 10), whole);
        assert_eq!(stretch_in(&views, at, 6 * K64), whole);
        assert_eq!(stretch_in(&views, at + 5 * K64, 2 * K64), None, "into the other section");
        assert_eq!(stretch_in(&views, at + 6 * K64, K64), Some((at + 6 * K64, K64, 8, 16 * K64 as u64)));
        assert_eq!(stretch_in(&views, at + 7 * K64, K64), None, "the gap");
    }

    /// `VICTORY_SECTIONS_V2`: a section opens only within the cap, the
    /// card's budget and the PC's free memory (none known: none opens).
    #[test]
    fn a_section_opens_only_where_there_is_room() {
        const MB: u64 = 1 << 20;
        let gb = Some(4096 * MB);
        assert_eq!(admit(256 * MB, 0, 512 * MB, gb, 1024 * MB, true), Ok(()));
        assert_eq!(admit(256 * MB, 384 * MB, 512 * MB, gb, 1024 * MB, true), Err(Admission::Cap));
        assert_eq!(admit(64 * MB, 0, 512 * MB, gb, 1024 * MB, false), Err(Admission::Budget));
        assert_eq!(admit(256 * MB, 0, 512 * MB, Some(1200 * MB), 1024 * MB, true), Err(Admission::FreeMemory));
        assert_eq!(admit(64 * MB, 0, 512 * MB, None, 1024 * MB, true), Err(Admission::FreeMemory));
    }

    /// A window is cut where its first run ends: at a hole, or at a view of
    /// another section or offset.
    #[test]
    fn a_run_ends_at_a_hole_or_at_another_section() {
        let mut views = BTreeMap::new();
        let at = 0x7_3000_0000usize;
        views.insert(at, (2 * K64, 9, 10 * K64 as u64));
        views.insert(at + 2 * K64, (K64, 9, 12 * K64 as u64));
        // A hole of one page, then a view of the same section further on.
        views.insert(at + 4 * K64, (K64, 9, 14 * K64 as u64));
        views.insert(at + 5 * K64, (K64, 8, 0));
        assert_eq!(run_from_in(&views, at, 6 * K64), 3 * K64);
        assert_eq!(run_from_in(&views, at + K64 + 7, K64), K64, "all of it one run");
        assert_eq!(run_from_in(&views, at + 4 * K64, 2 * K64), K64, "another section next");
        assert_eq!(run_from_in(&views, at + 3 * K64, K64), 0, "in the hole");
    }

    /// What the runtime forgets when memory is mapped anew.
    #[test]
    fn remapped_memory_forgets_its_views() {
        let at = 0x7_4000_0000usize;
        title_memory_view(at, 4 * K64, 77, 0);
        title_memory_view(at + 4 * K64, K64, 77, 4 * K64 as u64);
        assert_eq!(cover(at, 5 * K64), Cover::Run(77, 0));
        // One page inside the first view goes: the whole view is forgotten
        // (the runtime maps and tells again what stays of it).
        views_gone(at + K64, K64);
        assert_eq!(cover(at, K64), Cover::None);
        assert_eq!(cover(at + 4 * K64, K64), Cover::Run(77, 4 * K64 as u64));
        views_gone(at + 4 * K64, K64);
        assert_eq!(cover(at + 4 * K64, K64), Cover::None);
    }

    /// Only private memory committed whole, read-write, is taken for a part.
    #[test]
    fn only_private_memory_committed_whole_is_a_part() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE, mem::PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert!(!private_whole(base as usize, K64), "reserved only");
            mem::VirtualAlloc(base.cast(), 4 * K64, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(private_whole(base as usize, 4 * K64));
            assert!(private_whole(base as usize + K64, 2 * K64));
            assert!(!private_whole(base as usize, 5 * K64), "reaches into the reserved half");
            let mut old = 0;
            mem::VirtualProtect(base.cast(), K64, mem::PAGE_READONLY, &mut old);
            assert!(!private_whole(base as usize, 2 * K64), "a guarded page");
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    pub(crate) fn warp() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: plain DXGI queries and device creation on the software
        // adapter; a card is never opened.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                return None;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    /// The probe, whole, on the software adapter: the same calls the card
    /// gets. The runtime's and the kernel's rules hold there; the card's
    /// driver is what a run with `VICTORY_INPLACE_PROBE=1` adds.
    #[test]
    fn warp_probe_opens_title_like_memory_and_the_gpu_sees_its_bytes() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            eprintln!("no ID3D12Device13 here: parts of an allocation cannot be opened");
            return;
        }
        let probe = probe(&device, &|| None, 4);
        for line in &probe.lines {
            eprintln!("in place probe: {line}");
        }
        assert!(probe.part_reads, "the GPU reads private memory in place");
        assert!(probe.part_writes, "GPU writes land in private memory");
        assert!(probe.section_reads && probe.section_writes, "a committed section in place");
        assert!(probe.section_outlives_views, "the section's heap does not depend on views");
        assert!(probe.reserved_section_refused, "a reserved section is refused");
    }

    /// Stage 1's own call on the software adapter: a title buffer that
    /// begins and ends off the 64 KiB lines is placed over its pages, the
    /// GPU reads the buffer's bytes at the offset the views use, and its
    /// write lands at the title's address. Memory that is not committed
    /// whole is turned down without asking the host.
    #[test]
    fn warp_a_title_buffer_in_place_shows_its_bytes_at_its_offset() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
            let (start, len) = (base as u64 + K64 as u64 + 0x1230, 2 * K64 as u64 + 5);
            let placed = place_part(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x1230);
            assert_eq!(placed.gpu, placed.buffer.GetGPUVirtualAddress() + 0x1230);
            assert_eq!(placed.buffer.GetDesc().Width, 3 * K64 as u64, "the pages that hold the buffer");
            let mut rig = Rig::new(&device).unwrap();
            fill(start as *mut u8, len as usize, 7);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(same(start as *const u8, &got), "the GPU reads the title buffer's bytes");
            rig.store(&placed.buffer, placed.bias + 16, &[0xa5; 64]).unwrap();
            assert!(same((start + 16) as *const u8, &[0xa5; 64]), "the GPU's write is at the title's address");
            drop(placed);
            // Half of it decommitted: turned down, the host not asked.
            // The heap lets go of the pages a moment after its last
            // reference, if the adapter is busy with other tests' work.
            let gone = (0..500).any(|_| {
                let done = mem::VirtualFree(base.add(2 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
                if !done {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                done
            });
            assert!(gone, "the heap keeps the pages");
            assert!(matches!(place_part(&device, start, len), Err(None)));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    /// `VICTORY_INPLACE_KEEP`: what the keeping does, on numbers.
    #[test]
    fn kept_parts_are_found_forgotten_where_memory_goes_and_let_go_idle() {
        let mut k: Keeper<u32> = Keeper::new();
        let page = |n: usize| (n * K64, K64);
        assert_eq!(k.keep(page(16), 1, 100, 3), (true, None));
        assert_eq!(k.keep(page(16), 2, 100, 3), (false, None), "one a part");
        assert_eq!(k.keep(page(17), 3, 100, 3), (true, None));
        assert_eq!(k.keep((18 * K64, 2 * K64), 4, 100, 3), (true, None));
        assert_eq!(k.find(page(16), 250), Some(&1));
        assert_eq!(k.find(page(99), 250), None);
        // At the most, the part asked for longest ago makes room (of two
        // asked for at the same time, the lower).
        assert_eq!(k.keep(page(40), 5, 260, 3), (true, Some(3)));
        assert_eq!(k.find(page(17), 260), None);
        // A free inside the two-page part forgets that part and no other.
        assert_eq!(k.forget(19 * K64 + 0x1000, 0x2000), vec![4]);
        assert_eq!(k.forget(19 * K64, K64), Vec::<u32>::new());
        // Idle: page 16 was asked for at 250, page 40 at 260. One that
        // something else holds stays.
        assert_eq!(k.idle(5_255, 5_000, 8, |&what| what != 1), Vec::<u32>::new());
        assert_eq!(k.idle(5_255, 5_000, 8, |_| true), vec![1]);
        assert_eq!(k.idle(5_300, 5_000, 8, |_| true), vec![5]);
        // No length: all from there on, and nothing below.
        assert!(k.keep(page(16), 6, 0, 8).0 && k.keep(page(30), 7, 0, 8).0 && k.keep(page(8), 8, 0, 8).0);
        let mut gone = k.forget(16 * K64, 0);
        gone.sort_unstable();
        assert_eq!(gone, vec![6, 7]);
        assert_eq!(k.find(page(8), 1), Some(&8));
        // No more at once than asked.
        assert!(k.keep(page(50), 9, 0, 8).0 && k.keep(page(51), 10, 0, 8).0);
        assert_eq!(k.idle(9_000, 5_000, 2, |_| true).len(), 2);
        assert_eq!(k.idle(9_000, 5_000, 2, |_| true).len(), 1);
    }

    /// `VICTORY_INPLACE_KEEP` on the software adapter: two small title
    /// buffers in one page share the part opened for the first, each shows
    /// its own bytes at its offset, the part holds the page while it is
    /// kept, and forgotten it gives the page back to the title.
    #[test]
    fn warp_small_buffers_in_one_page_share_the_part_kept_for_it() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 4 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
            let page = base as u64 + K64 as u64;
            let (a, b) = ((page + 0x810, 0x148u64), (page + 0x47d0, 0x244u64));
            let found = KEPT_STATS[0].load(Ordering::Relaxed);
            let first = place_part_keeping(&device, a.0, a.1, true).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(KEPT_STATS[0].load(Ordering::Relaxed), found, "opened, not found");
            let second = place_part_keeping(&device, b.0, b.1, true).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(KEPT_STATS[0].load(Ordering::Relaxed), found + 1, "the second found the part kept");
            assert_eq!(first.buffer.as_raw(), second.buffer.as_raw(), "one buffer over the page for both");
            assert_eq!((first.bias, second.bias), (0x810, 0x47d0));
            assert_eq!(second.gpu, second.buffer.GetGPUVirtualAddress() + 0x47d0);
            let mut rig = Rig::new(&device).unwrap();
            fill(a.0 as *mut u8, a.1 as usize, 3);
            fill(b.0 as *mut u8, b.1 as usize, 9);
            let got = rig.fetch(&first.buffer, first.bias, a.1 as usize).unwrap();
            assert!(same(a.0 as *const u8, &got), "the first's bytes at its offset");
            let got = rig.fetch(&second.buffer, second.bias, b.1 as usize).unwrap();
            assert!(same(b.0 as *const u8, &got), "the second's bytes at its offset");
            // Without the keeping, a part of its own, as before.
            let own = place_part_keeping(&device, a.0, a.1, false).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_ne!(own.buffer.as_raw(), first.buffer.as_raw());
            drop((first, second, own, rig));
            // Kept, the part holds the page: the title's decommit fails.
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(mem::VirtualFree(page as *mut c_void, K64, mem::MEM_DECOMMIT) == 0, "a kept part holds its pages");
            // Forgotten (as before the title's free), the page is the
            // title's again a moment after the heap's last reference; the
            // thread is told once that its free may want another try.
            assert!(!title_memory_kept_let_go());
            forget_kept_for_free(page as usize + 0x3000, 0x1000);
            assert!(title_memory_kept_let_go() && !title_memory_kept_let_go());
            let gone = (0..500).any(|_| {
                let done = mem::VirtualFree(page as *mut c_void, K64, mem::MEM_DECOMMIT) != 0;
                if !done {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                done
            });
            assert!(gone, "forgotten, the page is given back");
            // And nothing is kept for it: the next ask finds it not
            // committed, as it is.
            assert!(matches!(place_part_keeping(&device, a.0, a.1, true), Err(None)));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    /// A measurement, not a check: how the kernel's work on one block of
    /// write-watched memory grows with the heaps opened on parts of it. The
    /// title's big block holds some 3,500 of them in a run (one for each
    /// title buffer in place), and everything asked of that block is slow:
    /// a `VirtualQuery` 8.7 ms, an opening 26 ms, a write-watch asking of
    /// 16 pages 0.12 to 0.33 ms against 0.04 ms for 4,096 pages elsewhere
    /// (x322, x323).
    ///
    /// `cargo test --offline -p victory-gpu --features diagnostics --lib heaps_on_one_block -- --ignored --nocapture`,
    /// with the game closed (it touches the whole block). `VICTORY_BENCH_CARD=1`:
    /// the card's own device instead of the software adapter;
    /// `VICTORY_BENCH_MB`: the block's megabytes (1024).
    #[test]
    #[ignore = "a measurement: a block of memory touched whole and thousands of heaps on it"]
    fn heaps_on_one_block_cost_what() {
        /// The median of 31 timings of `f`, in microseconds.
        fn median_us(mut f: impl FnMut()) -> f64 {
            let mut took: Vec<f64> = (0..31)
                .map(|_| {
                    let began = std::time::Instant::now();
                    f();
                    began.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            took.sort_by(f64::total_cmp);
            took[15]
        }
        let _turn = crate::indirect::tests::warp_turn();
        let on_card = std::env::var_os("VICTORY_BENCH_CARD").is_some_and(|v| v == "1");
        let device = if on_card {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: the default adapter's device, for this measurement alone.
            let made = unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) };
            if made.is_err() {
                eprintln!("no device on the card: {made:?}");
                return;
            }
            device
        } else {
            warp()
        };
        let Some(device) = device else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        let megabytes: usize = std::env::var("VICTORY_BENCH_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024);
        let block = megabytes << 20;
        // Heaps lie in the block's lower half, each on a 64 KiB page of its
        // own (7919 and a power of two share no factor); the upper half has
        // none.
        let lower = (block / K64 / 2).next_power_of_two() / if (block / K64 / 2).is_power_of_two() { 1 } else { 2 };
        let page_of = |i: usize| (i * 7919) % lower;
        // SAFETY: an allocation of the test's own, touched whole, and the
        // kernel's questions about it.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), block, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null(), "no block of {megabytes} MB");
            // Touched, so that the block has page tables as the title's has.
            for at in (0..block).step_by(4096) {
                base.add(at).write(1);
            }
            mem::ResetWriteWatch(base.cast(), block);
            let at_page = |page: usize| base as usize + page * K64;
            let mut found = vec![std::ptr::null_mut::<c_void>(); 64];
            let mut heaps: Vec<(ID3D12Heap, ID3D12Resource)> = Vec::new();
            eprintln!(
                "{} adapter, a block of {megabytes} MB; microseconds, medians of 31\n\
                 heaps | VirtualQuery: at the block's start, in its upper half | write-watch asking of 64 KiB: the first heap's page, a free page of the lower half, the upper half | one more opening: our question, the heap, the buffer, letting both go | opening this step's heaps, ms each",
                if on_card { "the card's" } else { "the software" }
            );
            for count in [0usize, 250, 1000, 2000, 4000] {
                let count = count.min(lower / 2);
                let began = std::time::Instant::now();
                let before = heaps.len();
                while heaps.len() < count {
                    let at = at_page(page_of(heaps.len()));
                    let heap = open(&device, From::Part(at, K64)).unwrap_or_else(|e| panic!("heap {}: {e}", heaps.len()));
                    let buffer = place(&device, &heap, 0, K64 as u64).unwrap_or_else(|e| panic!("buffer {}: {e}", heaps.len()));
                    heaps.push((heap, buffer));
                }
                let each = if heaps.len() > before { began.elapsed().as_secs_f64() * 1e3 / (heaps.len() - before) as f64 } else { 0.0 };
                let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                let query = |at: usize, info: &mut mem::MEMORY_BASIC_INFORMATION| {
                    median_us(|| {
                        mem::VirtualQuery(at as *const c_void, info, size_of::<mem::MEMORY_BASIC_INFORMATION>());
                    })
                };
                let (query_start, query_upper) = (query(base as usize, &mut info), query(base as usize + block / 4 * 3, &mut info));
                let mut ask = |at: usize| {
                    median_us(|| {
                        let (mut n, mut granularity) = (found.len(), 0u32);
                        mem::GetWriteWatch(1, at as *const c_void, K64, found.as_mut_ptr(), &mut n, &mut granularity);
                    })
                };
                let (ask_heap, ask_free, ask_upper) = (ask(at_page(page_of(0))), ask(at_page(page_of(lower - 1))), ask(base as usize + block / 4 * 3));
                // One more, on a page no heap is on (index `lower - 2`).
                let spare = at_page(page_of(lower - 2));
                let ours = median_us(|| {
                    private_whole(spare, K64);
                });
                let mut held: Vec<ID3D12Heap> = Vec::new();
                let opening = median_us(|| held.push(open(&device, From::Part(spare, K64)).unwrap()));
                let mut buffers: Vec<ID3D12Resource> = Vec::new();
                let mut k = 0;
                let placing = median_us(|| {
                    buffers.push(place(&device, &held[k], 0, K64 as u64).unwrap());
                    k += 1;
                });
                let mut pairs: Vec<(ID3D12Resource, ID3D12Heap)> = buffers.into_iter().zip(held).collect();
                let letting = median_us(|| drop(pairs.pop()));
                eprintln!(
                    "{:>5} | {query_start:>8.1} {query_upper:>8.1} | {ask_heap:>7.1} {ask_free:>7.1} {ask_upper:>7.1} | {ours:>8.1} {opening:>8.1} {placing:>8.1} {letting:>8.1} | {each:>6.3}",
                    heaps.len()
                );
            }
            // The tiny buffers' case: many heaps on one page.
            let one = at_page(page_of(lower - 3));
            let began = std::time::Instant::now();
            let same: Vec<(ID3D12Heap, ID3D12Resource)> = (0..500)
                .map(|_| {
                    let heap = open(&device, From::Part(one, K64)).unwrap();
                    let buffer = place(&device, &heap, 0, K64 as u64).unwrap();
                    (heap, buffer)
                })
                .collect();
            let each = began.elapsed().as_secs_f64() * 1e3 / same.len() as f64;
            let asked = median_us(|| {
                let (mut n, mut granularity) = (found.len(), 0u32);
                mem::GetWriteWatch(1, one as *const c_void, K64, found.as_mut_ptr(), &mut n, &mut granularity);
            });
            eprintln!("500 more heaps on ONE page: {each:.3} ms each to open; a write-watch asking of that page {asked:.1} microseconds");
            let began = std::time::Instant::now();
            let n = heaps.len() + same.len();
            drop(same);
            drop(heaps);
            eprintln!("letting {n} heaps go: {:.3} ms each", began.elapsed().as_secs_f64() * 1e3 / n as f64);
            std::thread::sleep(std::time::Duration::from_millis(500));
            let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            let after = median_us(|| {
                mem::VirtualQuery(base as *const c_void, &mut info, size_of::<mem::MEMORY_BASIC_INFORMATION>());
            });
            eprintln!("with all let go: VirtualQuery at the block's start {after:.1} microseconds");
            // An asking beside other threads' work (no heap open now): in
            // the game one costs 30 microseconds at the least and 120 to
            // 330 in the big block, here 0.3 with the process quiet.
            let low = base as usize + (8 << 20);
            let mut wide = vec![std::ptr::null_mut::<c_void>(); 4096];
            let mut asking = |at: usize, bytes: usize, reset: u32| {
                median_us(|| {
                    let (mut n, mut granularity) = (wide.len(), 0u32);
                    mem::GetWriteWatch(reset, at as *const c_void, bytes, wide.as_mut_ptr(), &mut n, &mut granularity);
                })
            };
            let upper = base as usize + block / 2;
            type Load = (&'static str, fn(usize, usize, &std::sync::atomic::AtomicBool));
            let loads: [Load; 5] = [
                ("nothing", |_, _, _| {}),
                ("12 threads spinning", |_, _, stop| {
                    while !stop.load(Ordering::Relaxed) {
                        std::hint::spin_loop();
                    }
                }),
                ("12 threads writing pages of the block's upper half", |upper, i, stop| {
                    let mine = (upper + i * (4 << 20)) as *mut u8;
                    let mut k = 0usize;
                    // (The test's own committed block.)
                    while !stop.load(Ordering::Relaxed) {
                        mine.add(k % (1 << 20)).write(k as u8);
                        k += 4096;
                    }
                }),
                ("12 threads changing a page's protection each", |_, _, stop| {
                    // (An allocation of the thread's own.)
                    let page = mem::VirtualAlloc(std::ptr::null(), K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
                    let mut old = 0;
                    while !stop.load(Ordering::Relaxed) {
                        mem::VirtualProtect(page, K64, mem::PAGE_READONLY, &mut old);
                        mem::VirtualProtect(page, K64, mem::PAGE_READWRITE, &mut old);
                    }
                    mem::VirtualFree(page, 0, mem::MEM_RELEASE);
                }),
                ("12 threads committing, touching and freeing 1 MiB each", |_, _, stop| {
                    // (Allocations of the thread's own.)
                    while !stop.load(Ordering::Relaxed) {
                        let at = mem::VirtualAlloc(std::ptr::null(), 1 << 20, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE).cast::<u8>();
                        for k in (0..1 << 20).step_by(4096) {
                            at.add(k).write(1);
                        }
                        mem::VirtualFree(at.cast(), 0, mem::MEM_RELEASE);
                    }
                }),
            ];
            eprintln!("a write-watch asking beside other work (microseconds): 64 KiB with the reset, 64 KiB without it, 16 MiB with the reset, 64 KiB written just before (with the reset)");
            for (name, load) in loads {
                let stop = std::sync::atomic::AtomicBool::new(false);
                std::thread::scope(|scope| {
                    if name != "nothing" {
                        for i in 0..12 {
                            let stop = &stop;
                            scope.spawn(move || load(upper, i, stop));
                        }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                    let small = asking(low, K64, 1);
                    let kept = asking(low, K64, 0);
                    let large = asking(low, 16 << 20, 1);
                    // Written between askings: the reset has pages to make clean.
                    let written = {
                        let mut took: Vec<f64> = (0..31)
                            .map(|_| {
                                for k in (0..K64).step_by(4096) {
                                    (low as *mut u8).add(k).write(2);
                                }
                                let began = std::time::Instant::now();
                                let (mut n, mut granularity) = (64usize, 0u32);
                                let mut some = [std::ptr::null_mut::<c_void>(); 64];
                                mem::GetWriteWatch(1, low as *const c_void, K64, some.as_mut_ptr(), &mut n, &mut granularity);
                                began.elapsed().as_secs_f64() * 1e6
                            })
                            .collect();
                        took.sort_by(f64::total_cmp);
                        took[15]
                    };
                    stop.store(true, Ordering::Relaxed);
                    eprintln!("  {name:<52} {small:>8.1} {kept:>8.1} {large:>8.1} {written:>8.1}");
                });
            }
            // (Tried and taken out again: 2,000 askings beside ONE thread that asks
            // `VirtualQuery` at the block's start over and over. They did not
            // finish in twelve minutes, so an asking does wait behind a walk of its
            // block's page tables, and a walker that never rests starves it. To be
            // written with a bound: a walker that rests between walks, askings in
            // this block and in another, and a limit on the time.)
            // (The heaps let the pages go a moment after their last
            // reference; the block is released when they have.)
            for _ in 0..500 {
                if mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    }

    /// The census names each kind of memory.
    #[test]
    fn census_tells_private_memory_from_views() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as u64;
            let view = 0x7_8000_0000u64;
            title_memory_view(view as usize, 2 * K64, 5, 0);
            title_memory_view(view as usize + 2 * K64, K64, 5, 9 * K64 as u64);
            let lines = census_of(&[(base, 2 * K64 as u64, false), (base + 4 * K64 as u64, K64 as u64, true), (view, K64 as u64, true), (view, 3 * K64 as u64, false)]);
            let text = lines.join("\n");
            assert!(text.contains("census, title buffers: 2 of"), "{text}");
            assert!(text.contains("census,   private, committed whole (a part can be opened): 1 of"), "{text}");
            assert!(text.contains("census,   view memory, scattered pages: 1 of"), "{text}");
            assert!(text.contains("census,   view memory, one run of a section (one placed buffer): 1 of"), "{text}");
            views_gone(view as usize, 3 * K64);
            mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }
}
