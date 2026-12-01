//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    if !crate::residency::on() {
        SPARES.store(spares(memory, crate::host::keep_freed()), Ordering::Relaxed);
        return;
    }
    // (`VICTORY_RESIDENCY=1`, codec-d/cool_fox c64fc9b4/e94d277a: fewer
    // spares while the system is short of memory, and idle blocks let go now,
    // not at the pool's next allocation.)
    let pressure = crate::residency::pressured();
    let limit = spares(memory, crate::host::keep_freed() && !pressure);
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    if let Ok(mut pool) = TEXTURES.try_lock() {
        pool.reclaim(tick, limit, true);
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            limit
        };
        pool.reclaim(tick, staging_limit, true);
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => SPARE_KEPT,
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    #[cfg_attr(not(test), allow(dead_code))]
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        self.take_from(0, len, align)
    }

    /// The same at `floor` or above.
    fn take_from(&mut self, floor: u64, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.0.iter().find_map(|(&start, &size)| {
            let at = start.max(floor).next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })?;
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    /// No new block is asked for before this time after one was refused
    /// ([`Pool::grow`]).
    retry_growth_at: u64,
    /// Pieces only from memory of a block never used before (above its
    /// `used_to`), which is zeros as it was made: for memory the CPU cannot
    /// clear (buffers of the card's own, [`BufferKind::Uav`]).
    fresh: bool,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Pool { blocks: Vec::new(), resting: VecDeque::new(), spare: 0, most, retry_growth_at: 0, fresh: false }
    }

    /// A pool whose pieces are only ever cut from memory never used before
    /// ([`Pool::fresh`]).
    const fn new_fresh(most: usize) -> Pool<B> {
        Pool { blocks: Vec::new(), resting: VecDeque::new(), spare: 0, most, retry_growth_at: 0, fresh: true }
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { BLOCK } else { BLOCK / 2 } {
            return None;
        }
        self.rested(now);
        let fresh = self.fresh;
        let mut found = None;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let floor = |b: &Block<B>| if fresh { b.used_to } else { 0 };
            if let Some(block) = block
                && ripe.is(block)
                && let Some(start) = block.free.take_from(floor(block), len, align)
            {
                found = Some((i, start));
                break;
            }
        }
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| {
                let b = self.blocks[i].as_mut()?;
                let floor = if fresh { b.used_to } else { 0 };
                Some((i, b.free.take_from(floor, len, align)?))
            });
        }
        let (i, start) = match found {
            Some(found) => found,
            None => {
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, ripe.started);
                (i, self.blocks[i].as_mut()?.free.take(len, align)?)
            }
        };
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(BLOCK)).count();
            if empty < ripe.ahead
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, ripe.started);
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    /// A new block from `make`, unless one was refused less than 500 ms ago
    /// (codec-d/cool_fox 08e4574d: a refused 64 MiB block is not asked for
    /// again for each small texture; the blocks there are still used).
    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block { memory, free: Ranges::new(BLOCK), used_to: 0, made, since: crate::host::now_ms() });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    /// [`Pool::rested`] with at most `limit` empty blocks kept; `sweep`: the
    /// empty blocks are looked at even if no piece came back.
    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(BLOCK);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        if sweep || any || most < self.spare {
            self.spare = most;
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(BLOCK)) {
                    spare += 1;
                    if spare > most {
                        *block = None;
                    }
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    (lock(&TEXTURES).blocks() as u64 * BLOCK).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
pub(crate) fn memory() -> [u64; 2] {
    [lock(&TEXTURES).blocks() as u64 * (BLOCK >> 20), lock(&STAGING).blocks() as u64 * (BLOCK >> 20)]
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let (piece, memory, again) = lock(&STAGING).take(bytes, 512, now(), || {
        // (`VICTORY_RESIDENCY=1`: no new block for a texture picked by index
        // while commit is short; those a draw samples now still get one.)
        let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
        if speculative && !crate::residency::allow_staging_growth(false) {
            return None;
        }
        let (buffer, data) = host.upload_buffer(BLOCK)?;
        crate::host::name(&buffer, || "staging of textures (a block)".into());
        Some(Upload(buffer, data))
    })?;
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    /// The pool it goes back to: [`TEXTURE_POOL`] or a [`BufferKind`].
    pool: u8,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            if gone.pool == TEXTURE_POOL {
                HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
                lock(&TEXTURES).give(gone.piece, now());
            } else {
                buffer_gone(gone.pool, gone.piece);
            }
        }
        left
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it (`VICTORY_POOL_SMALL=1`; otherwise
/// at multiples of 64 KiB, as every other texture).
///
/// The two device losses of the night of 2026-11-25 with the pool in the
/// report (runs steps-ab2 and start-3) faulted in the same kind of texture:
/// 256x256, block-compressed, 7 levels, placed at a 4 KiB multiple that is no
/// 64 KiB one (offsets 0x406000 and 0x3fe6000 of their blocks), never used
/// before, read by the card the moment its slot was made; the descriptor's
/// base of both lies 0xa000 into the piece, on a 64 KiB multiple, and its
/// first level of 32 KiB from there ends 0x2000 past the piece. Why the card
/// faulted there is not proven; textures at 64 KiB multiples have none of
/// that, for some memory (at most 60 KiB a small texture).
fn small_placement() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL").is_some_and(|v| v != "0"))
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly.
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            // (Debug only: it assumes a texture's address is its block's
            // start and its piece's offset, which this driver does not
            // keep: 56 false alarms in run pool-1.)
            tracing::debug!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    let finished = crate::host::submissions().1;
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
pub(crate) fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index ([`crate::descriptor::host::show_new_later`]).
/// Every device loss with the pool in the report (runs n08, n11, n15,
/// steps-ab2, start-3 and the user's play-1125-2107) was a page fault at the
/// first byte of a texture made that very millisecond, its title slot
/// changed "at once" while lists sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// Makes `texture` give `piece` back when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece) {
    give_back_to(texture, piece, TEXTURE_POOL);
}

/// The pool a texture's [`Reclaim`] goes back to (a buffer's is its
/// [`BufferKind`]).
const TEXTURE_POOL: u8 = u8::MAX;

/// Makes `resource` give `piece` back to `pool` when the last reference to
/// it goes.
fn give_back_to(texture: &ID3D12Resource, piece: Piece, pool: u8) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece, pool }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most) and [`small_placement`] says so: 64 KiB
    // each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again) = lock(&TEXTURES).take_ripe(info.SizeInBytes, info.Alignment.max(1), now(), Ripe::now(), || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, "no block of texture memory");
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        {
            tracing::warn!(error = %e, "a block of texture memory is not resident");
            return None;
        }
        heap
    })?;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(&made, piece);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                where_the_card_reads(&heap, &made, piece);
                crate::book::block(&heap, &made, piece.start, BLOCK);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(&TEXTURES).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(&TEXTURES).give(piece, now());
            None
        }
    }
}

/// Whether the host's new buffers are placed in blocks made resident once
/// (`VICTORY_BUFFER_POOL`, off by default): `1` those the CPU maps (upload,
/// shared and mapped card buffers), `2` the card's own (unordered access)
/// too. Each committed buffer waited for its residency (`MakeResident`, ~1
/// ms) and most for their mapping into the card's addresses
/// (`crate::host::mapped`, ~0.85 ms), on the thread that asked: some 88 a
/// second in busy scenes on the ROG Xbox Ally X, ~18 ms a frame, and 17 s
/// of a world's load. A block (64 MiB) waits once.
///
/// A piece comes back when the buffer's last reference goes (an object of
/// ours the buffer holds says so, as for textures: the owners' rule, a list
/// that recorded it holds it, `crate::host::retire` keeps it until the
/// submissions that may use it finished) and is used again only [`REST`] ms
/// later. A piece used before is cleared on the CPU (a committed buffer is
/// zeros); the card's own memory cannot be, so those pieces come only from
/// memory of a block never used before ([`Pool::fresh`]), which is why `2`
/// is a level of its own: a block of them is held while any of its pieces
/// is.
pub(crate) fn buffers_on() -> u8 {
    // (A/B-able by that name, at the level set, 1 if none: a buffer placed
    // in a phase with the pool gives its piece back whenever it goes.)
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_BUFFER_POOL") {
        return if on { buffers_level().max(1) } else { 0 };
    }
    buffers_level()
}

/// The level `VICTORY_BUFFER_POOL` sets (0, 1 or 2), read once.
fn buffers_level() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let level = std::env::var("VICTORY_BUFFER_POOL").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0).min(2);
        if level > 0 {
            tracing::info!(level, "new buffers placed in blocks made resident once (VICTORY_BUFFER_POOL)");
        }
        level
    })
}

/// Whether the buffer pool is asked for at all (a level set, or named in
/// `VICTORY_AB`): its empty blocks are then let go by the sweep and the
/// brake also while an A/B phase has it off.
fn buffers_wanted() -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit("VICTORY_BUFFER_POOL").is_some() {
        return true;
    }
    buffers_level() > 0
}

/// Buffers bigger than this keep an allocation of their own.
const BUFFER_MOST: u64 = 16 << 20;

/// Where buffers are placed in a block: multiples of 64 KiB.
const BUFFER_ALIGN: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;

/// The kinds of the host's buffers, each as the function that makes it
/// committed makes it (`crate::host::Host::upload_buffer`,
/// `shared_buffer`, `mapped_card_buffer`, `uav_buffer`): its heap's
/// properties, its flags and its first state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferKind {
    /// Upload memory, generic read.
    Upload = 0,
    /// The PC's memory, write-back, L0, unordered access, common.
    Shared = 1,
    /// The same write-combined (`VICTORY_SHARED_WC=1`).
    SharedWc = 2,
    /// The card's memory the CPU maps, common.
    Card = 3,
    /// The same with unordered access.
    CardWritten = 4,
    /// The card's own, unordered access, common; not mapped.
    Uav = 5,
    /// Read-back memory, copy destination (`crate::host::Host::read_back_buffer`;
    /// [`readback_pool`]).
    Readback = 6,
}

const BUFFER_KINDS: usize = 7;

/// Whether read-back buffers are placed in blocks of their own kind
/// (`VICTORY_READBACK_POOL=1`; off by default; A/B-able by that name),
/// whatever `VICTORY_BUFFER_POOL` says of the others.
///
/// Why: x321's profile (Fable) had the translators 4.4% of their time in
/// `CreateCommittedResource` for read-back buffers, about 27 thread ms a
/// frame: one made for every texture copied back (`crate::texback`, 83%)
/// and every list's read back (`crate::list`, 17%), let go when it has been
/// read. Placed in a block made resident once, a piece is given back when
/// the buffer's last reference goes (lists in flight hold theirs), so none
/// is reused under a copy still running.
pub(crate) fn readback_pool() -> bool {
    #[cfg(test)]
    if READBACK_IN_TEST.get() {
        return true;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_READBACK_POOL") {
        return on;
    }
    readback_pool_wanted()
}

#[cfg(test)]
thread_local! {
    /// [`readback_pool`] on for this test's thread alone.
    static READBACK_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether [`readback_pool`] is asked for at all (set, or named in
/// `VICTORY_AB`): the pool's empty blocks are then let go by the sweep and
/// the brake also while an A/B phase has the switch off.
fn readback_pool_wanted() -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit("VICTORY_READBACK_POOL").is_some() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READBACK_POOL").is_some_and(|v| v == "1"))
}

impl BufferKind {
    fn heap(self) -> D3D12_HEAP_PROPERTIES {
        match self {
            BufferKind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            BufferKind::Shared | BufferKind::SharedWc => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: if self == BufferKind::SharedWc {
                    D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE
                } else {
                    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
                },
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
            BufferKind::Card | BufferKind::CardWritten => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() }
            }
            BufferKind::Uav => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            BufferKind::Readback => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        }
    }

    fn flags(self) -> D3D12_RESOURCE_FLAGS {
        match self {
            BufferKind::Upload | BufferKind::Card | BufferKind::Readback => D3D12_RESOURCE_FLAG_NONE,
            _ => D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        }
    }

    fn state(self) -> D3D12_RESOURCE_STATES {
        match self {
            BufferKind::Upload => D3D12_RESOURCE_STATE_GENERIC_READ,
            // (A read-back heap's resources begin as copy destinations, as
            // `Host::read_back_buffer` makes them.)
            BufferKind::Readback => D3D12_RESOURCE_STATE_COPY_DEST,
            _ => D3D12_RESOURCE_STATE_COMMON,
        }
    }

    /// Whether the CPU maps it.
    fn mapped(self) -> bool {
        self != BufferKind::Uav
    }

    /// Whether its committed buffer also waited for the mapping into the
    /// card's addresses (`crate::host::mapped`): all but upload buffers.
    fn waited_mapping(self) -> bool {
        self != BufferKind::Upload
    }

    fn on(self) -> bool {
        if self == BufferKind::Readback {
            return readback_pool();
        }
        match buffers_on() {
            0 => false,
            1 => self != BufferKind::Uav,
            _ => true,
        }
    }

    fn from(index: u8) -> Option<BufferKind> {
        [
            BufferKind::Upload,
            BufferKind::Shared,
            BufferKind::SharedWc,
            BufferKind::Card,
            BufferKind::CardWritten,
            BufferKind::Uav,
            BufferKind::Readback,
        ]
        .get(usize::from(index))
        .copied()
    }

    fn pool(self) -> &'static Mutex<Pool<ID3D12Heap>> {
        // (By the kind's number; the place of `Uav`, which has a pool of its
        // own below, stays empty.)
        static POOLS: [Mutex<Pool<ID3D12Heap>>; BUFFER_KINDS] = [const { Mutex::new(Pool::new(1)) }; BUFFER_KINDS];
        // The card's own: nothing to clear it with, so never a piece used
        // before, and no empty block kept (it was used).
        static UAV: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new_fresh(0));
        match self {
            BufferKind::Uav => &UAV,
            other => &POOLS[other as usize],
        }
    }
}

/// Since the start: buffers placed in blocks, buffers made committed while
/// the pool was on (bigger than [`BUFFER_MOST`], a kind not pooled, or a
/// block refused), of those the big ones, residency waits saved
/// (`MakeResident` and mapping waits a committed buffer would have had, less
/// the blocks'), and blocks made.
static BUFFER_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Bytes of the pieces buffers hold now, by kind.
static BUFFER_HELD: [AtomicU64; BUFFER_KINDS] = [const { AtomicU64::new(0) }; BUFFER_KINDS];

/// A piece of a buffer that went is back in its pool ([`Reclaim`]).
fn buffer_gone(pool: u8, piece: Piece) {
    let Some(kind) = BufferKind::from(pool) else { return };
    BUFFER_HELD[kind as usize].fetch_sub(piece.len, Ordering::Relaxed);
    lock(kind.pool()).give(piece, now());
}

/// For the host's buffer functions, with the pool on: one made committed.
pub(crate) fn buffer_committed() {
    if buffers_on() > 0 {
        BUFFER_COUNTS[1].fetch_add(1, Ordering::Relaxed);
    }
}

/// A buffer of `size` bytes of `kind` placed in a block of its kind, and
/// its mapping if the CPU maps it (null otherwise; a piece used before is
/// zeros again). `None`: not pooled (off, bigger than [`BUFFER_MOST`], or
/// the host refused): the caller makes it committed, as before.
/// Blocks of buffers alive at the last tick, and made since it ([`buffer`]'s cap).
static BLOCKS_AT_TICK: AtomicU64 = AtomicU64::new(0);
static BLOCKS_SINCE_TICK: AtomicU64 = AtomicU64::new(0);
static BLOCKS_MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

pub(crate) fn buffer(device: &ID3D12Device, kind: BufferKind, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !kind.on() {
        return None;
    }
    let width = size.max(1);
    let len = width.next_multiple_of(BUFFER_ALIGN);
    if len > BUFFER_MOST {
        BUFFER_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let (piece, heap, again) = lock(kind.pool()).take(len, BUFFER_ALIGN, now(), || {
        // A cap on the blocks of all kinds together (`VICTORY_BUFFER_POOL_MB`,
        // 1536): past it a buffer is made committed as before. Uncapped, the
        // pool grew to 4.8 GB in a streaming stretch and the card was lost
        // with 580 MB of the PC's memory free (x172).
        let most = *BLOCKS_MOST.get_or_init(|| std::env::var("VICTORY_BUFFER_POOL_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1536) << 20);
        if (BLOCKS_AT_TICK.load(Ordering::Relaxed) + BLOCKS_SINCE_TICK.load(Ordering::Relaxed) + 1) * BLOCK > most {
            BUFFER_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        BLOCKS_SINCE_TICK.fetch_add(1, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: kind.heap(),
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, ?kind, "no block of buffers");
        }
        // Resident, and in the card's addresses, once for the block.
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        {
            tracing::warn!(error = %e, ?kind, "a block of buffers is not resident");
            return None;
        }
        if heap.is_some() {
            BUFFER_COUNTS[4].fetch_add(1, Ordering::Relaxed);
        }
        heap
    })?;
    debug_assert!(!(again && kind == BufferKind::Uav), "a fresh pool's piece was used before");
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: kind.flags(),
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    let mut data: *mut c_void = std::ptr::null_mut();
    // SAFETY: the piece is no one else's; the heap lives while a piece of it
    // is taken; the mapping is of a live buffer of a CPU-visible heap.
    let result = unsafe {
        device.CreatePlacedResource(&heap, piece.start, &desc, kind.state(), None, &mut made).and_then(|()| {
            match &made {
                Some(b) if kind.mapped() => b.Map(0, None, Some(&mut data)),
                Some(_) => Ok(()),
                None => Err(windows::core::Error::empty()),
            }
        })
    };
    let made = match (result, made) {
        (Ok(()), Some(made)) if !kind.mapped() || !data.is_null() => made,
        (result, made) => {
            if let Err(e) = result {
                tracing::warn!(error = %e, ?kind, size, "a buffer could not be placed in its block");
            }
            // (No give-back object on it yet: the piece is given back here.)
            drop(made);
            lock(kind.pool()).give(piece, now());
            return None;
        }
    };
    // (A read-back buffer is written by the card's copy before it is read:
    // nothing to clear.)
    if again && kind != BufferKind::Readback {
        // A committed buffer is zeros, and some are read before all of them
        // is written (a window of title memory where nothing was copied).
        // SAFETY: the mapping's `width` bytes, ours alone.
        unsafe { std::ptr::write_bytes(data.cast::<u8>(), 0, width as usize) };
    }
    BUFFER_HELD[kind as usize].fetch_add(piece.len, Ordering::Relaxed);
    give_back_to(&made, piece, kind as u8);
    BUFFER_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    BUFFER_COUNTS[3].fetch_add(1 + u64::from(kind.waited_mapping()), Ordering::Relaxed);
    Some((made, data.cast()))
}

/// The memory brake (`crate::brake`): every empty block goes now, of
/// buffers, textures and staging buffers (as [`buffer_tick`] and [`room`]
/// do while the system is short of memory, keeping none). A pool another
/// thread holds is passed over. The bytes let go.
pub(crate) fn brake_reclaim() -> u64 {
    fn empty<B: Clone>(pool: &Mutex<Pool<B>>, tick: u64) -> u64 {
        let Ok(mut pool) = pool.try_lock() else { return 0 };
        let before = pool.blocks();
        pool.reclaim(tick, 0, true);
        before.saturating_sub(pool.blocks()) as u64 * BLOCK
    }
    let tick = now();
    let mut bytes = 0;
    // (The read-back kind has a switch of its own, [`readback_pool`].)
    if buffers_wanted() || readback_pool_wanted() {
        for index in 0..BUFFER_KINDS as u8 {
            if let Some(kind) = BufferKind::from(index) {
                bytes += empty(kind.pool(), tick);
            }
        }
    }
    if on() {
        bytes += empty(&TEXTURES, tick) + empty(&STAGING, tick);
    }
    bytes
}

/// Once a second (the host's sweep): empty blocks of buffers past those
/// kept go (none kept while the system is short of memory), and the pool
/// is said.
pub(crate) fn buffer_tick() {
    if !buffers_wanted() && !readback_pool_wanted() {
        return;
    }
    let tick = now();
    let pressure = crate::residency::pressured();
    let mut blocks = 0u64;
    for index in 0..BUFFER_KINDS as u8 {
        let Some(kind) = BufferKind::from(index) else { continue };
        if let Ok(mut pool) = kind.pool().try_lock() {
            let most = if pressure { 0 } else { pool.most };
            pool.reclaim(tick, most, true);
            blocks += pool.blocks() as u64;
        }
    }
    BLOCKS_AT_TICK.store(blocks, Ordering::Relaxed);
    BLOCKS_SINCE_TICK.store(0, Ordering::Relaxed);
    static SAID: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    let counts: [u64; 4] = std::array::from_fn(|i| BUFFER_COUNTS[i].load(Ordering::Relaxed));
    let since: [u64; 4] = std::array::from_fn(|i| counts[i] - SAID[i].swap(counts[i], Ordering::Relaxed));
    if since.iter().all(|&n| n == 0) {
        return;
    }
    let held: u64 = BUFFER_HELD.iter().map(|b| b.load(Ordering::Relaxed)).sum();
    // Less the blocks' own waits (residency and mapping, once each).
    let made = BUFFER_COUNTS[4].load(Ordering::Relaxed);
    let saved = counts[3].saturating_sub(2 * made);
    tracing::info!(
        "buffer pool (VICTORY_BUFFER_POOL): {} MiB in {blocks} blocks, {} MiB held by buffers; this second {} placed against {} made committed ({} too big), {} residency waits saved; since the start {} placed, {} committed, {} waits saved, {} blocks made",
        blocks * (BLOCK >> 20),
        held >> 20,
        since[0],
        since[1],
        since[2],
        since[3],
        counts[0],
        counts[1],
        saved,
        made,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_pool_never_cuts_memory_used_before() {
        let mut pool: Pool<u32> = Pool::new_fresh(0);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let (a, _, again) = pool.take(65536, 65536, 0, make).unwrap();
        assert!(!again);
        let (b, _, _) = pool.take(65536, 65536, 0, make).unwrap();
        // `a` back and rested: still not used again while `b` is in its block.
        pool.give(a, 0);
        let (c, _, again) = pool.take(65536, 65536, REST, make).unwrap();
        assert!(!again);
        assert_eq!(c.block, a.block);
        assert!(c.start > b.start);
        // Everything back: the empty block goes (none kept), the next is new.
        pool.give(b, REST);
        pool.give(c, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
        let (d, memory, again) = pool.take(65536, 65536, 2 * REST, make).unwrap();
        assert_eq!((d.start, again), (0, false));
        assert_eq!(memory, made.get());
    }

    #[test]
    fn buffer_kinds_match_their_committed_buffers() {
        for index in 0..BUFFER_KINDS as u8 {
            let kind = BufferKind::from(index).unwrap();
            assert_eq!(kind as u8, index);
        }
        assert_eq!(BufferKind::Upload.heap().Type, D3D12_HEAP_TYPE_UPLOAD);
        assert_eq!(BufferKind::Upload.state(), D3D12_RESOURCE_STATE_GENERIC_READ);
        let shared = BufferKind::Shared.heap();
        assert_eq!((shared.Type, shared.CPUPageProperty, shared.MemoryPoolPreference), (D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0));
        assert_eq!(BufferKind::SharedWc.heap().CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE);
        assert_eq!(BufferKind::Shared.flags(), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        assert_eq!(BufferKind::Card.flags(), D3D12_RESOURCE_FLAG_NONE);
        assert_eq!(BufferKind::CardWritten.flags(), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        assert_eq!(BufferKind::Uav.heap().Type, D3D12_HEAP_TYPE_DEFAULT);
        assert!(!BufferKind::Uav.mapped());
        // As `crate::host::Host::read_back_buffer` makes one committed.
        assert_eq!(BufferKind::Readback.heap().Type, D3D12_HEAP_TYPE_READBACK);
        assert_eq!(BufferKind::Readback.state(), D3D12_RESOURCE_STATE_COPY_DEST);
        assert_eq!(BufferKind::Readback.flags(), D3D12_RESOURCE_FLAG_NONE);
        assert!(BufferKind::Readback.mapped());
        assert!(BufferKind::Uav.pool().lock().unwrap().fresh);
        assert!(!BufferKind::Shared.pool().lock().unwrap().fresh);
    }

    /// A pooled buffer is placed at a multiple of 64 KiB, its piece comes
    /// back when its last reference goes, and a piece used again is zeros.
    #[test]
    fn a_pooled_buffer_gives_its_piece_back_and_comes_back_cleared() {
        let Some(host) = crate::host::host() else { return };
        if buffers_on() == 0 {
            // (Only with the switch: its level is read once.)
            return;
        }
        let kind = BufferKind::Shared;
        let resting = || lock(kind.pool()).resting.len();
        let before = resting();
        let (b, data) = buffer(&host.device, kind, 1000).unwrap();
        // SAFETY: the mapping's first 1000 bytes.
        unsafe { std::ptr::write_bytes(data, 0xAB, 1000) };
        let other = b.clone();
        drop(b);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        lock(kind.pool()).rested(u64::MAX);
        let (_b, data) = buffer(&host.device, kind, 1000).unwrap();
        // SAFETY: as above.
        assert!(unsafe { (0..1000).all(|i| *data.add(i) == 0) });
    }

    /// A read-back buffer from the pool (`VICTORY_READBACK_POOL`) takes the
    /// card's copy and is read as a committed one is, and its piece comes
    /// back when its last reference goes.
    #[test]
    fn a_pooled_read_back_buffer_takes_a_copy_and_gives_its_piece_back() {
        use windows::core::Interface;
        let Some(host) = crate::host::host() else { return };
        super::READBACK_IN_TEST.set(true);
        let kind = BufferKind::Readback;
        let resting = || lock(kind.pool()).resting.len();
        let before = resting();
        const SIZE: usize = 4096;
        let (back, _) = buffer(&host.device, kind, SIZE as u64).expect("a read-back buffer placed in a block");
        let (from, data) = host.upload_buffer(SIZE as u64).expect("an upload buffer");
        // SAFETY: the upload buffer's mapping, SIZE bytes; plain creation,
        // recording and a wait; the read-back buffer's mapping, SIZE bytes,
        // read after the copy has run.
        unsafe {
            for i in 0..SIZE {
                *data.add(i) = (i % 251) as u8;
            }
            let device = &host.device;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).unwrap();
            list.CopyBufferRegion(&back, 0, &from, 0, SIZE as u64);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            let mut read: *mut c_void = std::ptr::null_mut();
            back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: SIZE }), Some(&mut read)).unwrap();
            let bytes = std::slice::from_raw_parts(read.cast::<u8>(), SIZE);
            assert!(bytes.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8), "the copy is in the buffer");
            back.Unmap(0, Some(&D3D12_RANGE::default()));
            assert!(device.GetDeviceRemovedReason().is_ok());
        }
        drop(back);
        assert_eq!(resting(), before + 1, "the piece is back");
        super::READBACK_IN_TEST.set(false);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || {
            calls.set(calls.get() + 1);
            None
        };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// A texture placed in a heap holds no reference to it that its count
    /// shows (this host, 2026-11-25: 1 before placing, 1 with the texture):
    /// the pool must not count on one, and does not (a block goes only with
    /// every piece back and rested, [`Pool::rested`]). Said here, and the
    /// count is the same again once the texture went.
    #[test]
    fn a_placed_texture_holds_its_heap() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: 1 << 20,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe { host.device.CreateHeap(&desc, &mut heap) }.unwrap();
        let heap = heap.unwrap();
        let before = crate::host::references(&heap);
        let texture_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a live heap, a valid description.
        unsafe { host.device.CreatePlacedResource(&heap, 0, &texture_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }.unwrap();
        let made = made.unwrap();
        let held = crate::host::references(&heap);
        println!("heap references: {before} before placing, {held} with a texture in it");
        assert!(held >= before);
        drop(made);
        assert_eq!(crate::host::references(&heap), before);
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// What this PC's driver says a texture of the texture queue takes in a
    /// block, at multiples of 64 KiB and of 4 KiB (`VICTORY_POOL_SMALL=1`),
    /// for the sides `VICTORY_TEXTURE_MAX` leaves: printed, nothing judged.
    /// `cargo test -p victory-gpu --locked what_a_texture_takes -- --ignored --nocapture`
    #[test]
    #[ignore = "prints what this PC's driver says; nothing to pass or fail"]
    fn what_a_texture_takes_in_a_block() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = crate::host::host() else {
            eprintln!("no host device");
            return;
        };
        // Block-compressed ones with their levels down to 4x4, as the title
        // has them; bytes a texel in eighths (BC1 and BC4: half a byte).
        let formats = [
            ("BC1", DXGI_FORMAT_BC1_UNORM, 4u64),
            ("BC3", DXGI_FORMAT_BC3_UNORM, 8),
            ("BC5", DXGI_FORMAT_BC5_UNORM, 8),
            ("BC7", DXGI_FORMAT_BC7_UNORM, 8),
            ("RGBA8", DXGI_FORMAT_R8G8B8A8_UNORM, 32),
        ];
        // (Which card: by its memory's budget.)
        if let Some([budget, used, ..]) = host.video_memory() {
            eprintln!("the card's memory: a budget of {} MB, {} MB in use", budget >> 20, used >> 20);
        }
        eprintln!("format side levels: the levels' own bytes; at 64 KiB multiples (bytes, alignment); at 4 KiB ones");
        for (name, format, bits) in formats {
            for side in [1024u64, 512, 256, 128, 64, 32] {
                let levels = (side.trailing_zeros() - 1) as u16;
                let own: u64 = (0..u32::from(levels)).map(|l| ((side >> l) * (side >> l) * bits / 8).max(bits * 2)).sum();
                let ask = |alignment: u64| {
                    let d = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Alignment: alignment,
                        Width: side,
                        Height: side as u32,
                        DepthOrArraySize: 1,
                        MipLevels: levels,
                        Format: format,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                        Flags: D3D12_RESOURCE_FLAG_NONE,
                    };
                    // SAFETY: a plain query of a valid description.
                    let info = unsafe { host.device.GetResourceAllocationInfo(0, &[d]) };
                    if info.SizeInBytes == u64::MAX { "refused".to_string() } else { format!("{} KiB, {}", info.SizeInBytes >> 10, info.Alignment) }
                };
                eprintln!(
                    "{name} {side} {levels}: {} KiB; {}; {}",
                    own.div_ceil(1024),
                    ask(0),
                    ask(u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT))
                );
            }
        }
    }

    /// What this PC's driver takes for host lists: the card's memory in use
    /// and the process's private bytes after making 256 allocators with a
    /// list each (as `Host::make_list` does), after recording into them,
    /// after their reset, and after letting them go. Printed, nothing judged.
    /// `cargo test -p victory-gpu --locked what_host_lists_take -- --ignored --nocapture`
    #[test]
    #[ignore = "prints what this PC's driver says; nothing to pass or fail"]
    fn what_host_lists_take() {
        fn private() -> u64 {
            use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
            // SAFETY: our own process and a sized structure.
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
            c.PagefileUsage as u64
        }
        let Some(host) = crate::host::host() else {
            eprintln!("no host device");
            return;
        };
        const LISTS: usize = 256;
        let look = |what: &str, base: Option<(u64, u64)>| {
            // (The system's count follows a moment later.)
            std::thread::sleep(std::time::Duration::from_millis(500));
            let card = host.video_memory().map_or(0, |[_, used, ..]| used);
            let private = private();
            match base {
                Some((card0, private0)) => eprintln!(
                    "{what}: the card {:+} KiB a list, private bytes {:+} KiB a list",
                    (card as i64 - card0 as i64) / 1024 / LISTS as i64,
                    (private as i64 - private0 as i64) / 1024 / LISTS as i64
                ),
                None => eprintln!("{what}: the card {} MB in use, {} MB private", card >> 20, private >> 20),
            }
            (card, private)
        };
        let base = look("before", None);
        // SAFETY: plain object creation and recording on a device of ours.
        unsafe {
            let mut lists = Vec::new();
            for _ in 0..LISTS {
                let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
                lists.push((allocator, list));
            }
            look("256 allocators with an open list each", Some(base));
            // State a list takes with no pipeline: 2,000 and then 50,000
            // calls more in each.
            let record = |calls: usize| {
                for (_, list) in &lists {
                    for i in 0..calls {
                        let side = (i % 64 + 1) as f32;
                        list.RSSetViewports(&[D3D12_VIEWPORT { Width: side, Height: side, MaxDepth: 1.0, ..Default::default() }]);
                        list.OMSetStencilRef(i as u32 & 0xff);
                    }
                }
            };
            record(1000);
            look("after 2,000 calls in each", Some(base));
            record(25_000);
            look("after 52,000 calls in each", Some(base));
            for (allocator, list) in &lists {
                list.Close().unwrap();
                allocator.Reset().unwrap();
                list.Reset(allocator, None).unwrap();
            }
            look("closed and reset", Some(base));
            drop(lists);
            look("let go", Some(base));
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }
}
