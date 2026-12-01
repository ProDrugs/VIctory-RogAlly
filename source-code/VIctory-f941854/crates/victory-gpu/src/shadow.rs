//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `copied`. Locked inside
    /// `copied`'s lock.
    ranged: Mutex<[(usize, usize, u64); 2]>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// With diagnostics: the places in our source that asked for the copy
    /// without a length, a bit each ([`asker`]), for the memory line.
    unsized_by: AtomicU64,
    /// When a draw last read the copy itself (`crate::host::moment`): through
    /// a table, a root view, a vertex or index buffer, or as arguments; not
    /// the pass over the heap that keeps every slot's copy ready for shaders
    /// that pick by index ([`Shadow::drawn`], for [`valve`]).
    drawn: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// A window on tiled memory (`crate::sparse`, `VICTORY_SPARSE_WINDOWS=1`):
    /// per 64 KiB slot of `buffer`, a reserved one, the tile that holds its
    /// bytes (`crate::sparse::take`'s code; 0: none, and the slot reads as
    /// zeros for the card and the CPU alike). `data` is then null: the
    /// copy's bytes are reached through [`Shadow::cpu_read`] and
    /// [`Shadow::cpu_write`], a tile at a time. Such a window starts on a
    /// 64 KiB line of title memory, so a 64 KiB piece of title memory is
    /// one slot.
    tiles: Option<Box<[AtomicU64]>>,
    /// Of such a window: shaders may write it anywhere, and its slots take
    /// tiles of their own ([`Shadow::writable`]); and the giving of them,
    /// done once.
    whole: std::sync::atomic::AtomicBool,
    whole_done: std::sync::Once,
    /// With `crate::watch::refresh_skip`: numbers the changes of what
    /// [`Shadow::nothing_new`] reads of the copy itself (`copied`, `ranged`,
    /// `pending`, `watched`), each made under the lock it is read under, or
    /// after the store.
    moved: AtomicU64,
    /// With the same switch: ranges [`Shadow::nothing_new`] found unchanged,
    /// and as of when ([`Known`]).
    known: Mutex<Known>,
    /// With `crate::watch::refresh_gen` (`VICTORY_REFRESH_GEN=1`): per page
    /// of title memory from `start`'s on, as `copied`, one more than the
    /// number of the changes (`crate::watch::generation`) read before the last
    /// [`Shadow::nothing_new`] that found all of the page's bytes in the
    /// buffer unchanged (0: none did). Made at the first.
    clean: std::sync::OnceLock<Box<[AtomicU64]>>,
    /// With the same switch: a number (`crate::watch::next_change`) above
    /// that of every generation in `clean` made before the copy stopped being
    /// known unchanged as a whole (no longer write-watched).
    forgot: AtomicU64,
    /// With `VICTORY_SECTIONS_V2=1`: bytes refreshed since the last pass
    /// ([`sections_v2_pass`]), which opens the hottest sections first.
    refreshed: AtomicU64,
    /// With the same switch: the copy (or part of our view) lies in one run
    /// of a section open as a heap now, and is to be replaced by a buffer in
    /// it as soon as nothing holds it ([`sections_v2_pass`], [`loose`]).
    to_place: std::sync::atomic::AtomicBool,
    /// The frame ([`crate::host::moment`]'s) an ask last tried that.
    tried: AtomicU64,
}

/// Ranges of a copy [`Shadow::nothing_new`] found would copy nothing: each
/// `(from, to, changes, ahead, own)`, with the numbers read before it looked
/// (`crate::watch::moves`, `Shadow::moved`). Empty: `from == to`.
#[derive(Default)]
struct Known {
    at: [(usize, usize, u64, u64, u64); 4],
    next: usize,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, 512)
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("VICTORY_CARD_BUFFERS_MIN_MB"),
            env_mb("VICTORY_CARD_BUFFERS_MB"),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of title-memory-by-address (RT BVH) arenas placed in local VRAM.
static BY_ADDRESS_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Local-VRAM buffer breakdown for the HUD: `[card_buffers_and_windows, bvh_arenas]`.
pub(crate) fn vram_breakdown() -> [u64; 2] {
    let bvh = BY_ADDRESS_CARD_BYTES.load(Ordering::Relaxed);
    let win = WINDOW_CARD_BYTES.load(Ordering::Relaxed).saturating_sub(bvh);
    let buf = CARD_BYTES[0].load(Ordering::Relaxed)
        + CARD_BYTES[1].load(Ordering::Relaxed)
        + win
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    [buf, bvh]
}

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Bytes of buffer copies in the card's memory and in windows (for the
/// memory pressure log, [`crate::residency`]).
pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_WINDOWS_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let mut out = Vec::new();
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let ranges = shadow
            .card
            .as_ref()
            .filter(|c| c.touched.swap(false, Ordering::AcqRel))
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = joined(std::mem::take(&mut *dirty));
                if relay() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, ranges.clone());
                }
                ranges
            })
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, ranges));
        }
        true
    });
    out
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.write().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    // (A window under more than one name, [`dedup`]: once.)
    all.dedup_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping (or one tile: a page of title
            // memory); nothing is in the air and the submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.piece_read(lo - start, hi - lo), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect()
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs};

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > KEPT {
            break;
        }
        kept += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    /// Each with the role of the thread that gave it (`crate::chain`).
    jobs: Mutex<std::collections::VecDeque<(crate::chain::Role, Job)>>,
    more: std::sync::Condvar,
    /// How many jobs there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame. Named in `VICTORY_AB` it spins in the phases
/// that have it (`VICTORY_WIDE_SPIN_US` microseconds, 300 unless set) and
/// not in the others: x287's busiest frames waited 7.5 ms for the threads
/// beside, 3.3 ms of it before the first began, in 49 spreads.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let mut most = *MOST.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_WIDE_SPIN") {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let us = *US.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN_US").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(300));
        most = if on { us } else { 0 };
    }
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// How many threads are kept for [`wide`].
fn wide_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6)
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0);
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = jobs.pop_front() {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let (role, job) = job;
                    crate::chain::be(role);
                    let _timed = crate::chain::timer(crate::chain::Pool::Wide);
                    let _working = crate::timeline::span("a job for another thread");
                    job();
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    // On the thread that sends submissions: when the jobs were given, and
    // how long after that the first of the threads beside began one
    // (nanoseconds, +1; 0: none yet).
    let timed = WIDE_TIMED.get().then(|| Arc::new((std::time::Instant::now(), std::sync::atomic::AtomicU64::new(0))));
    let role = crate::chain::current();
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            let timed = timed.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back((role, Box::new(move || {
                if let Some(timed) = timed
                    && !WIDE_TIMED.get()
                    && timed.1.load(Ordering::Relaxed) == 0
                {
                    let _ = timed.1.compare_exchange(0, timed.0.elapsed().as_nanos() as u64 + 1, Ordering::Relaxed, Ordering::Relaxed);
                }
                job();
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            })));
        }
    }
    workers.more.notify_all();
    loop {
        let job = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match job {
            Some((_, job)) => {
                workers.there.fetch_sub(1, Ordering::AcqRel);
                job()
            }
            None => break,
        }
    }
    let waiting = std::time::Instant::now();
    spin(|| left.0.try_lock().is_ok_and(|n| *n == 0));
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
    drop(n);
    if let Some(timed) = timed {
        WIDE_WAITS[0].fetch_add(waiting.elapsed().as_nanos() as u64, Ordering::Relaxed);
        WIDE_WAITS[1].fetch_add(timed.1.load(Ordering::Relaxed).saturating_sub(1), Ordering::Relaxed);
        WIDE_WAITS[2].fetch_add(1, Ordering::Relaxed);
    }
}

thread_local! {
    /// [`wide`] is timed on this thread ([`wide_timed_here`]).
    static WIDE_TIMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Since the last look: nanoseconds the timed thread waited at the end of
/// [`wide`] for the threads beside to finish, nanoseconds from giving the
/// jobs to the first of those threads beginning one, and the spreads.
static WIDE_WAITS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`wide`] called by this thread is timed (the thread that sends
/// submissions, for the frame-rate line).
pub(crate) fn wide_timed_here() {
    WIDE_TIMED.set(true);
}

/// [`WIDE_WAITS`], taken.
pub(crate) fn wide_waits() -> [u64; 3] {
    WIDE_WAITS.each_ref().map(|n| n.swap(0, Ordering::Relaxed))
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) if shadow.tiles.is_none() => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                _ => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    let mut found = find_pieces(scans);
    // A window on tiled memory: its bytes do not lie one after the other
    // for the CPU; compared here, a slot at a time (shaders write few).
    for (i, (shadow, address, end)) in work.iter().enumerate() {
        if shadow.tiles.is_none() {
            continue;
        }
        let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
        let before = shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|b| b.as_ptr() as usize);
        if let Some(before) = before
            && from < to
        {
            // SAFETY: as above; the snapshot holds the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts((before as *const u8).add(from), to - from) };
            found[i] = shadow.differing(from, to, before);
        }
    }
    found
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// Since the last frame-rate line, where [`Shadow::merge_under_writes`]'s
/// time went, in ns: 0 asking which pages were written, 1 finding the
/// stale ones, 2 waiting for the locks, 3 the pages compared (the wall
/// time), 4 noting the runs; summed over threads: 5 reading title memory,
/// 6 comparing and putting in. Then 7 (unused), 8 stale pages, 9 calls.
pub(crate) static UNDER_NS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn under_ns(i: usize, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    UNDER_NS[i].fetch_add((now - since).as_nanos() as u64, Ordering::Relaxed);
    now
}

/// [`UNDER_NS`], taken.
pub(crate) fn under_stats() -> [u64; 10] {
    std::array::from_fn(|i| UNDER_NS[i].swap(0, Ordering::Relaxed))
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Adds the time since it was made to [`UNDER_NS`]`[6]` when dropped.
struct Compared(std::time::Instant);

impl Drop for Compared {
    fn drop(&mut self) {
        under_ns(6, self.0);
    }
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether [`Shadow::merge_under_writes`] puts the title's bytes into the
/// CPU's side of a copy in the card's memory as it compares, a block of 32
/// bytes where one of its words differs (`VICTORY_UNDER_FUSED=0`: the runs
/// are found first and copied one by one afterwards, as before). The same
/// bytes end up there: the words of a block that do not differ are equal.
/// In session play-1125-1724 a frame had 190,000 runs in 400 pages, each
/// a copy of a few bytes of its own.
fn under_fused() -> bool {
    crate::toggled!("VICTORY_UNDER_FUSED")
}

/// [`word_runs`], and every 32-byte block of `held` in which a word differs
/// takes `title`'s bytes (the words of the tail that differ, one by one):
/// `held` is `title` afterwards.
fn word_runs_put(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_put_avx2(title, held) };
    }
    let runs = dword_runs(at, title, held, 0);
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
    }
    runs
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_put_avx2(title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            let at = i + 32 * k;
            // SAFETY: inside both slices (`i + 256 <= n`).
            unsafe {
                let now = _mm256_loadu_si256(title.as_ptr().add(at).cast());
                let old = _mm256_loadu_si256(held.as_ptr().add(at).cast());
                let block = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(now, old))) as u8;
                if block != 0 {
                    _mm256_storeu_si256(held.as_mut_ptr().add(at).cast(), now);
                }
                differ |= u64::from(block) << (8 * k);
            }
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            held[i..i + 4].copy_from_slice(&title[i..i + 4]);
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = dword_runs(at, title, merged, 0);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PAGE, PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs, word_runs_put};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_put_finds_the_word_runs_and_puts_the_title_in() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..300 {
            let n = [PAGE, 4096, 256, 260, 4, 0, 1000][round % 7];
            let held: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut title = held.clone();
            // Sparse words, dense stretches, single bytes of words.
            let changes = (next() % 600) as usize;
            for _ in 0..changes.min(n) {
                let at = (next() as usize) % n.max(1);
                let len = [1, 3, 4, 40, 300][(next() % 5) as usize].min(n - at);
                for b in &mut title[at..at + len] {
                    *b = b.wrapping_add(1 + (next() % 255) as u8);
                }
            }
            let want = word_runs(0, &title, &held);
            let mut merged = held.clone();
            let runs = word_runs_put(0, &title, &mut merged);
            assert_eq!(runs, want, "round {round}");
            assert_eq!(merged, title, "round {round}");
            // At most this many runs of more than 256 bytes (the page's
            // copies of their own, `merge_page_under_writes`).
            assert!(runs.iter().filter(|r| r.1 > 256).count() <= n / 260 + 1, "round {round}");
        }
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// In a window on tiled memory's table of slots: the slot's tile is its page
/// of title memory's, shared with every window over that page that shaders
/// only read (`crate::sparse::share`), not its own.
const SHARED_TILE: u64 = 1 << 63;

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        // A window on tiled memory: its tiles go back to the pool once every
        // submission that may still read it has finished (with the buffer,
        // which lives as long).
        if let Some(tiles) = self.tiles.take() {
            // Its own tiles, and the pages whose shared tiles it showed.
            let (mut own, mut shared) = (Vec::new(), Vec::new());
            for (slot, tile) in tiles.iter().enumerate() {
                match tile.load(Ordering::Acquire) {
                    0 => {}
                    code if code & SHARED_TILE != 0 => shared.push(self.page_of(slot)),
                    code => own.push(code),
                }
            }
            crate::sparse::window_gone(self.len, own, shared, self.buffer.clone());
        }
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // (Each window once, under its own name: [`dedup`].)
        loose
            .iter()
            .filter_map(|(key, s)| (*key == s.span()).then_some(s))
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    // Each window once, under its own name; held by a list if more than
    // the table's names of it hold it ([`dedup`]).
    let names = names(&loose);
    for s in loose.iter().filter_map(|(key, s)| (*key == s.span()).then_some(s)) {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if !table_alone(s, &names) {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Whether the window budget is strict (`VICTORY_WINDOW_BUDGET_STRICT=1`,
/// off by default). As the budget is otherwise, it counts only the windows
/// that could go (idle, held by no list and no slot), and only in the Watch
/// and High bands: the windows slots hold, most of them, were never counted,
/// and the copies held 3.4 to 4.3 GB with a 2,048 MiB cap (x150 to x167).
/// Strict, every window's copy counts (each once; not those in place,
/// which are the title's own memory), in every band; those no list and no
/// slot holds go oldest first until the total fits, idle or not (but none
/// asked for in the last [`STRICT_FRAMES`] frames, nor the last second);
/// and while the total is still over the cap, a draw's new window is cut on
/// a finer grid ([`STRICT_GRID`], [`over_cap`]). Without
/// `VICTORY_WINDOW_BUDGET_MB` the cap is 2,048 MiB.
fn window_strict() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_BUDGET_STRICT").is_some_and(|v| v == "1"))
}

/// With the strict budget: a window asked for in fewer frames back than
/// this, or less than [`STRICT_MS`] ago, stays even over the cap. A list
/// holds its copy (its count) and a slot its buffer (the buffer's count),
/// which is what keeps a window from going; this is room for a caller
/// between the handing out and the hold.
const STRICT_FRAMES: u64 = 2;
const STRICT_MS: u64 = 1_000;

/// With the strict budget over its cap, the grid a draw's new window is
/// cut on (or the finer one `VICTORY_WINDOW_KB` names).
const STRICT_GRID: u64 = 1 << 20;

/// Whether, at the last sweep, the strict budget's windows were over its
/// cap after all that could go went.
static OVER_CAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether new windows of draws are cut finer: the strict budget is over
/// its cap ([`window_strict`]).
fn over_cap() -> bool {
    window_strict() && OVER_CAP.load(Ordering::Relaxed)
}

/// With the strict budget: of `entries` (bytes, unique copy identity) that
/// may go, oldest first, those to remove until `total` (every window's
/// bytes, each copy once) fits `keep`.
fn window_victims_strict(total: u64, entries: &[(u64, usize)], keep: u64) -> Vec<usize> {
    let mut left = total;
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (i, &(bytes, id)) in entries.iter().enumerate() {
        if left <= keep {
            break;
        }
        if seen.insert(id) {
            left = left.saturating_sub(bytes);
            out.push(i);
        }
    }
    out
}

/// Since the start, with the strict budget: windows let go over the cap,
/// and their bytes.
static STRICT_LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Optional byte cap for loose title-window copies, in MiB. Unset or `0`
/// keeps today's sweep. A positive value caps the copies only in the Watch
/// and High RAM bands; Calm is unchanged (but see [`window_strict`]).
fn window_budget() -> Option<u64> {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_WINDOW_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .map(|v| v.saturating_mul(1 << 20))
    })
}

/// Oldest eligible copies to remove until their unique bytes fit `keep`.
/// Entries are `(last-used moment, bytes, unique copy identity)`, already
/// sorted oldest first; one copy standing under several keys counts once.
fn window_victims(entries: &[(u64, u64, usize)], keep: u64) -> Vec<usize> {
    let mut left = 0u64;
    let mut seen = std::collections::HashSet::new();
    for &(_, bytes, id) in entries {
        if seen.insert(id) {
            left = left.saturating_add(bytes);
        }
    }
    let mut out = Vec::new();
    for (i, &(_, bytes, id)) in entries.iter().enumerate() {
        if left <= keep {
            break;
        }
        if seen.remove(&id) {
            left = left.saturating_sub(bytes);
            out.push(i);
        }
    }
    out
}

/// Kept between sweeps so one sample near a watermark does not toggle the
/// policy on the next submission.
static WINDOW_BAND: std::sync::Mutex<crate::host::RamBand> =
    std::sync::Mutex::new(crate::host::RamBand::Calm);

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let strict = window_strict();
    let budget = window_budget().or(strict.then_some(2048 << 20));
    let mut idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    let mut keep = u64::MAX;
    // With the strict budget: the cap in every band (halved in High).
    let mut cap = u64::MAX;
    if let Some(bytes) = budget
        && let Some((working, private, free, commit, total, limit)) = crate::host::ram_sample()
    {
        let mut band = WINDOW_BAND.lock().unwrap_or_else(|e| e.into_inner());
        *band = crate::host::ram_band(*band, working, private, free, commit, total, limit);
        match *band {
            crate::host::RamBand::Calm => {
                if strict {
                    cap = bytes;
                }
            }
            crate::host::RamBand::Watch => {
                idle_ms = idle_ms.min(10_000);
                keep = bytes;
                cap = bytes;
            }
            crate::host::RamBand::High => {
                idle_ms = idle_ms.min(2_000);
                keep = bytes / 2;
                cap = bytes / 2;
            }
        }
    } else if strict && let Some(bytes) = budget {
        // (No sample: the cap still holds.)
        cap = bytes;
    }
    if strict {
        // Strict: the idle ones go as in Calm, and then what the cap asks.
        keep = u64::MAX;
    }
    idle_ms = idle_ms.max(crate::host::free_floor_ms());
    let mut strict_said: Option<(u64, u64, usize, u64)> = None;
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            // (No window at all: none is over the cap.)
            OVER_CAP.store(false, Ordering::Relaxed);
            return;
        }
        // (A window under each of its names, [`dedup`]: it goes with all.)
        let names = names(&map);
        let mut eligible: Vec<(u64, (u64, u64), usize, u64)> = map
            .iter()
            .filter(|(_, s)| {
                table_alone(s, &names)
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(&key, s)| {
                (s.used.load(Ordering::Relaxed), key, Arc::as_ptr(s) as usize, s.len)
            })
            .collect();
        eligible.sort_unstable_by_key(|&(used, _, _, _)| used);
        let victims = if keep == u64::MAX {
            (0..eligible.len()).collect()
        } else {
            let entries: Vec<(u64, u64, usize)> = eligible
                .iter()
                .map(|&(used, _, id, len)| (used, len, id))
                .collect();
            window_victims(&entries, keep)
        };
        let gone: Vec<Arc<Shadow>> = victims.into_iter().filter_map(|i| map.remove(&eligible[i].1)).collect();
        let mut gone = with_all_names(&mut map, gone);
        if strict && cap != u64::MAX {
            // Every copy's bytes, each once, but for those in place (the
            // title's own memory: nothing of the PC's is held for them).
            let mut seen = std::collections::HashSet::new();
            let total: u64 = map
                .values()
                .filter(|s| s.place.is_none() && seen.insert(Arc::as_ptr(s) as usize))
                .map(|s| s.len)
                .sum();
            let mut went = (0usize, 0u64);
            if total > cap {
                // Correctness first: only a copy the table alone holds (no
                // list in flight or recorded, no pass, no submission) whose
                // buffer no slot holds, as above; and not one just handed
                // out. Oldest first.
                let mut more: Vec<(u64, (u64, u64), usize, u64)> = map
                    .iter()
                    .filter(|(_, s)| {
                        s.place.is_none()
                            && table_alone(s, &names)
                            && crate::host::long_ago(s.used.load(Ordering::Relaxed), STRICT_MS, STRICT_FRAMES)
                            && crate::host::references(&s.buffer) == 1
                    })
                    .map(|(&key, s)| (s.used.load(Ordering::Relaxed), key, Arc::as_ptr(s) as usize, s.len))
                    .collect();
                more.sort_unstable_by_key(|&(used, _, _, _)| used);
                let entries: Vec<(u64, usize)> = more.iter().map(|&(_, _, id, len)| (len, id)).collect();
                let taken: Vec<Arc<Shadow>> =
                    window_victims_strict(total, &entries, cap).into_iter().filter_map(|i| map.remove(&more[i].1)).collect();
                for shadow in with_all_names(&mut map, taken) {
                    went.0 += 1;
                    went.1 += shadow.len;
                    gone.push(shadow);
                }
            }
            let left = total.saturating_sub(went.1);
            OVER_CAP.store(left > cap, Ordering::Relaxed);
            STRICT_LET_GO[0].fetch_add(went.0 as u64, Ordering::Relaxed);
            STRICT_LET_GO[1].fetch_add(went.1, Ordering::Relaxed);
            strict_said = Some((total, cap, went.0, went.1));
        }
        gone
    };
    if let Some((total, cap, went, bytes)) = strict_said {
        // Once a second (the sweep's pace).
        let left = total.saturating_sub(bytes);
        tracing::info!(
            "window budget (strict): {} MiB of windows against a cap of {} MiB, {went} let go over the cap ({} MiB), {} MiB left{}; since the start {} let go over the cap ({} MiB)",
            total >> 20,
            cap >> 20,
            bytes >> 20,
            left >> 20,
            if left > cap { ", still over: new windows of draws on the finer grid" } else { "" },
            STRICT_LET_GO[0].load(Ordering::Relaxed),
            STRICT_LET_GO[1].load(Ordering::Relaxed) >> 20,
        );
    }
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// The safety valve's limit, in bytes of the card's memory in use
/// (`VICTORY_VALVE_MB=<MB>`; 0, the default: off).
fn valve_limit() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| std::env::var("VICTORY_VALVE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)) << 20
}

/// A window no draw read itself for this long ([`Shadow::drawn`]) may go
/// by the valve ([`valve`]): milliseconds and frames, both.
const VALVE_IDLE_MS: u64 = 3_000;
const VALVE_IDLE_FRAMES: u64 = 30;

/// The most bytes of windows one pass of the valve lets go.
const VALVE_MOST: u64 = 1 << 30;

/// When the valve last let windows go ([`crate::host::now_ms`]).
static VALVE_AT: AtomicU64 = AtomicU64::new(0);

/// Since the start: passes of the valve that let windows go, the windows,
/// their bytes, and the slots of the title's heaps made null for them.
static VALVE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The safety valve (`VICTORY_VALVE_MB=<MB>`; off unless set): when the
/// card's memory in use, as the memory brake reads it, passes that many MB,
/// windows outside buffers that no draw has read itself for
/// [`VALVE_IDLE_MS`] ([`Shadow::drawn`]) are let go, the longest unread
/// first, until what is over and 256 MiB more went ([`VALVE_MOST`] at
/// most): the slots of the title's heaps that show them are made null, as
/// a slot whose record holds no view of ours is
/// (`HostHeap::drop_buffer_slots`), and they leave the table under all
/// their names; each goes when the last list that holds it is done. A pass
/// a second at most, before a submission ([`crate::host`]'s sweep).
///
/// Why: x249 to x253 all lost the card at 10.5 to 10.7 GB in use, with the
/// windows growing some 0.5 GB a minute in the streets and nearly all of
/// them kept by slots of the heap (x250: 4,714 windows, 4,741 MB, shown by
/// slots), which [`let_go_idle`] never takes.
///
/// shortcut: a shader that picks a slot made null by a computed index reads
/// zeros until a draw reads that slot through a table and makes it again:
/// an object may show wrong or not at all for a while, where the card was
/// reset before.
pub(crate) fn valve() {
    let limit = valve_limit();
    if limit == 0 {
        return;
    }
    let now = crate::host::now_ms();
    if now.saturating_sub(VALVE_AT.load(Ordering::Relaxed)) < 1_000 {
        return;
    }
    let Some(used) = host().and_then(|h| h.video_memory()).map(|m| m[1]) else {
        return;
    };
    if used <= limit {
        return;
    }
    VALVE_AT.store(now, Ordering::Relaxed);
    let want = (used - limit + (256 << 20)).min(VALVE_MOST);
    let gone: Vec<Arc<Shadow>> = {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // Each window once, by its own range; not those in place (the title's
        // own memory) nor those the CPU maps on the card.
        let mut unread: Vec<(u64, (u64, u64), u64)> = map
            .iter()
            .filter(|(key, s)| {
                **key == s.span()
                    && s.place.is_none()
                    && !s.mapped
                    && crate::host::long_ago(s.drawn.load(Ordering::Relaxed), VALVE_IDLE_MS, VALVE_IDLE_FRAMES)
            })
            .map(|(&key, s)| (s.drawn.load(Ordering::Relaxed), key, s.len))
            .collect();
        unread.sort_unstable_by_key(|&(drawn, ..)| drawn);
        let mut bytes = 0;
        let mut taken = Vec::new();
        for (_, key, len) in unread {
            if bytes >= want {
                break;
            }
            if let Some(s) = map.remove(&key) {
                bytes += len;
                taken.push(s);
            }
        }
        with_all_names(&mut map, taken)
    };
    if gone.is_empty() {
        return;
    }
    let buffers: std::collections::HashSet<usize> =
        gone.iter().map(|s| windows::core::Interface::as_raw(&s.buffer) as usize).collect();
    // (Without the windows' lock: making a slot again finds its copy under it.)
    let slots = crate::descriptor::drop_buffer_slots(&buffers);
    let bytes: u64 = gone.iter().map(|s| s.len).sum();
    VALVE[0].fetch_add(1, Ordering::Relaxed);
    VALVE[1].fetch_add(gone.len() as u64, Ordering::Relaxed);
    VALVE[2].fetch_add(bytes, Ordering::Relaxed);
    VALVE[3].fetch_add(slots, Ordering::Relaxed);
    tracing::warn!(
        "safety valve (VICTORY_VALVE_MB): {} MB of the card's memory in use over {} MB: {} windows ({} MB) no draw read for {} s let go, {} slots of the title's heaps made null",
        used >> 20,
        limit >> 20,
        gone.len(),
        bytes >> 20,
        VALVE_IDLE_MS / 1000,
        slots
    );
    for shadow in gone {
        crate::host::retire(shadow);
    }
}

/// For the memory line: [`VALVE`].
#[cfg(feature = "diagnostics")]
pub(crate) fn valve_counts() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| VALVE[i].load(Ordering::Relaxed))
}

/// With the memory brake on (`crate::brake`): lets go of every window the
/// strict budget could let go of over its cap ([`window_strict`]), whatever
/// the band, the cap and the switch: a copy the table alone holds (no list
/// in flight or recorded, no pass, no submission), whose buffer no slot
/// holds, asked for neither in the last [`STRICT_FRAMES`] frames nor in the
/// last [`STRICT_MS`]; not one in place (it holds none of the PC's memory).
/// Called as [`let_go_idle`], by the thread that submits with nothing in the
/// air. The windows let go and their bytes, and the bytes of those left
/// (each copy once, but those in place).
pub(crate) fn let_go_eligible() -> (u64, u64, u64) {
    let (gone, left): (Vec<Arc<Shadow>>, u64) = {
        // Held from the look to the removal, as in `let_go_idle`.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let names = names(&map);
        let keys: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                s.place.is_none()
                    && table_alone(s, &names)
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), STRICT_MS, STRICT_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(&key, _)| key)
            .collect();
        let gone: Vec<Arc<Shadow>> = keys.into_iter().filter_map(|key| map.remove(&key)).collect();
        let gone = with_all_names(&mut map, gone);
        let mut seen = std::collections::HashSet::new();
        let left = map
            .values()
            .filter(|s| s.place.is_none() && seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (gone, left)
    };
    let (went, bytes) = (gone.len() as u64, gone.iter().map(|s| s.len).sum::<u64>());
    if went > 0 {
        crate::host::trail(|| {
            format!("memory brake: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        crate::host::retire(shadow);
    }
    (went, bytes, left)
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// A draw reads the copy itself ([`Shadow::drawn`]'s field), for the
    /// safety valve ([`valve`]). (Read first: the line is shared by all
    /// recording threads.)
    pub(crate) fn drawn(&self) {
        let now = crate::host::moment();
        if self.drawn.load(Ordering::Relaxed) != now {
            self.drawn.store(now, Ordering::Relaxed);
        }
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            ranged: Mutex::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            unsized_by: AtomicU64::new(0),
            drawn: AtomicU64::new(crate::host::moment()),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            mapped: false,
            place: None,
            tiles: None,
            whole: Default::default(),
            whole_done: std::sync::Once::new(),
            moved: AtomicU64::new(0),
            known: Mutex::default(),
            clean: std::sync::OnceLock::new(),
            forgot: AtomicU64::new(0),
            refreshed: AtomicU64::new(0),
            to_place: Default::default(),
            tried: AtomicU64::new(u64::MAX),
        }
    }

    /// A window of title memory `[start, start + len)` on tiled memory
    /// (`crate::sparse`): a reserved buffer whose slots all show the pool's
    /// tile of zeros until they get tiles of their own. `None` unless the
    /// switch is on and the window starts and ends on 64 KiB lines.
    fn sparse(start: u64, len: u64) -> Option<Shadow> {
        if !crate::sparse::on() {
            return None;
        }
        Shadow::tiled(start, len)
    }

    /// [`Shadow::sparse`], the switch aside.
    fn tiled(start: u64, len: u64) -> Option<Shadow> {
        let tile = crate::sparse::TILE as u64;
        if !start.is_multiple_of(tile) || !len.is_multiple_of(tile) || len == 0 {
            return None;
        }
        let buffer = crate::sparse::reserve(len)?;
        // No slot without memory under it: a read of one at one address for
        // all of a shader's threads hangs this card (`crate::sparse::ZERO`).
        if !crate::sparse::zeros_later(&buffer, (len / tile) as u32) {
            return None;
        }
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        shadow.window = true;
        shadow.tiles = Some((0..len / tile).map(|_| AtomicU64::new(0)).collect());
        crate::sparse::window_made(len);
        Some(shadow)
    }

    /// Where the CPU reads the copy's bytes from offset `at` (inside the
    /// copy) on, and how many lie one after the other there: of a window on
    /// tiled memory the rest of the slot (zeros for a slot without a tile);
    /// of any other copy all the rest (`usize::MAX`: as before, the callers
    /// keep inside it).
    fn cpu_read(&self, at: usize) -> (*const u8, usize) {
        let Some(tiles) = &self.tiles else {
            // SAFETY: inside the copy's mapping (the caller's `at`).
            return (unsafe { self.data.add(at) }.cast_const(), usize::MAX);
        };
        let (slot, inner) = (at / crate::sparse::TILE, at % crate::sparse::TILE);
        let code = tiles.get(slot).map_or(0, |t| t.load(Ordering::Acquire)) & !SHARED_TILE;
        let base = if code == 0 { crate::sparse::ZEROS.as_ptr() } else { crate::sparse::cpu(code).cast_const() };
        // SAFETY: inside a tile, or the tile of zeros.
        (unsafe { base.add(inner) }, crate::sparse::TILE - inner)
    }

    /// As [`Shadow::cpu_read`], for writing: a slot without a tile is given
    /// one, zeroed, which shows in the window from the next lists sent on
    /// (`crate::sparse::flush`): the tile of that page of title memory every
    /// window there shares (`crate::sparse::share`), or one of its own if
    /// shaders may write the window. If none can be had, the bytes go where
    /// none reads them, and the slot keeps reading as zeros.
    fn cpu_write(&self, at: usize) -> (*mut u8, usize) {
        let Some(tiles) = &self.tiles else {
            // SAFETY: inside the copy's mapping (the caller's `at`).
            return (unsafe { self.data.add(at) }, usize::MAX);
        };
        let (slot, inner) = (at / crate::sparse::TILE, at % crate::sparse::TILE);
        let base = match self.tile_of(tiles, slot, self.whole.load(Ordering::Acquire)) {
            0 => crate::sparse::sink(),
            code => crate::sparse::cpu(code),
        };
        // SAFETY: inside a tile, or the sink, which is a tile's size.
        (unsafe { base.add(inner) }, crate::sparse::TILE - inner)
    }

    /// The page of title memory slot `slot` holds (64 KiB pages).
    fn page_of(&self, slot: usize) -> u64 {
        self.start / crate::sparse::TILE as u64 + slot as u64
    }

    /// Slot `slot`'s tile, given one if it has none: its code (0: none could
    /// be had). `own`: a tile of its own, for what shaders may write there
    /// (a slot showing its page's shared tile gets one with the same bytes);
    /// otherwise the page's shared tile will do. Two threads that give one at
    /// once keep one of them.
    fn tile_of(&self, tiles: &[AtomicU64], slot: usize, own: bool) -> u64 {
        let Some(cell) = tiles.get(slot) else {
            return 0;
        };
        loop {
            let code = cell.load(Ordering::Acquire);
            if code != 0 && (!own || code & SHARED_TILE == 0) {
                return code & !SHARED_TILE;
            }
            if code != 0 {
                return self.unshare(cell, slot, code);
            }
            let page = self.page_of(slot);
            let shared = !own && crate::sparse::share_on();
            let new = if shared { crate::sparse::share(page) } else { crate::sparse::take() };
            let (new, held) = match new {
                Some(new) => (new, if shared { new | SHARED_TILE } else { new }),
                // None to be had: what shaders may write goes where nothing
                // reads it (`crate::sparse::LOST`), not into the tile of
                // zeros other windows show; the CPU's bytes go nowhere.
                None if own => (crate::sparse::LOST, crate::sparse::LOST),
                None => return 0,
            };
            // The code and its mapping's ask together (`crate::sparse::publish`).
            match crate::sparse::publish(cell, 0, held, &self.buffer, slot as u32, new) {
                Ok(()) => return new,
                // Another thread gave it one first: that one is looked at
                // again (it may be the shared one where this one is wanted).
                Err(_) => {
                    if shared {
                        crate::sparse::release_unmapped(page);
                    } else {
                        crate::sparse::give_back(&[new]);
                    }
                }
            }
        }
    }

    /// Slot `slot` shows its page's shared tile (`held`) and is to have a
    /// tile of its own: one with the shared one's bytes now. The shared
    /// one stays its page's for the other windows, and this window's share
    /// of it goes once nothing in the air may read it through this window.
    /// Returns the slot's tile ([`crate::sparse::LOST`] if none could be
    /// had). The caller holds the page's lock (`crate::sparse::page_lock`),
    /// or is a copy of title memory into this slot: the shared tile's bytes
    /// are not written meanwhile by this window's own copies.
    fn unshare(&self, cell: &AtomicU64, slot: usize, held: u64) -> u64 {
        let own = crate::sparse::take();
        if let Some(own) = own {
            // SAFETY: two tiles of the pool's, apart; the shared one may be
            // written meanwhile by another window's copy of the same title
            // bytes, each of which is one title memory held at some moment.
            unsafe { std::ptr::copy_nonoverlapping(crate::sparse::cpu(held & !SHARED_TILE).cast_const(), crate::sparse::cpu(own), crate::sparse::TILE) };
        }
        let own = own.unwrap_or(crate::sparse::LOST);
        match crate::sparse::publish(cell, held, own, &self.buffer, slot as u32, own) {
            Ok(()) => {
                crate::sparse::release_later(self.page_of(slot), &self.buffer);
                own
            }
            Err(theirs) => {
                crate::sparse::give_back(&[own]);
                if theirs & SHARED_TILE == 0 { theirs } else { self.unshare(cell, slot, theirs) }
            }
        }
    }

    /// `[at, at + len)` of the copy, cut where its bytes stop lying one
    /// after the other for the CPU (at slots, for a window on tiled memory):
    /// (offset, bytes) each.
    fn runs(&self, at: usize, len: usize) -> impl Iterator<Item = (usize, usize)> + use<> {
        let step = if self.tiles.is_some() { crate::sparse::TILE } else { 0 };
        let end = at + len;
        let mut now = at;
        std::iter::from_fn(move || {
            (now < end).then(|| {
                let n = if step == 0 { end - now } else { (step - now % step).min(end - now) };
                let run = (now, n);
                now += n;
                run
            })
        })
    }

    /// Copies `[at, at + len)` of the copy (inside it) to `to`.
    ///
    /// # Safety
    /// `to` holds `len` bytes, apart from the copy's.
    unsafe fn read_out(&self, at: usize, to: *mut u8, len: usize) {
        for (a, n) in self.runs(at, len) {
            let (from, _) = self.cpu_read(a);
            // SAFETY: `n` bytes lie one after the other at `from`; the
            // caller's `to`.
            unsafe { std::ptr::copy_nonoverlapping(from, to.add(a - at), n) };
        }
    }

    /// Where the CPU reads `[at, at + len)` of the copy, a piece whose bytes
    /// lie one after the other: for a window on tiled memory, a piece inside
    /// one 64 KiB piece of title memory (such a window starts on a 64 KiB
    /// line, so that is one slot). Any other piece of such a window stops
    /// the program here rather than read past its slot.
    fn piece_read(&self, at: usize, len: usize) -> *const u8 {
        let (at, n) = self.cpu_read(at);
        assert!(len <= n, "a piece across slots of a window on tiled memory");
        at
    }

    /// As [`Shadow::piece_read`], for writing ([`Shadow::cpu_write`]).
    fn piece_write(&self, at: usize, len: usize) -> *mut u8 {
        let (at, n) = self.cpu_write(at);
        assert!(len <= n, "a piece across slots of a window on tiled memory");
        at
    }

    /// Of a window on tiled memory: every slot of `[from, to)` (offsets) has
    /// a tile of its own, for what shaders write there (a write into a slot
    /// showing the tile of zeros or a shared tile would reach every window
    /// that shows it).
    fn give_tiles(&self, from: usize, to: usize) {
        let Some(tiles) = &self.tiles else {
            return;
        };
        let tile = crate::sparse::TILE;
        for slot in from / tile..to.div_ceil(tile).min(tiles.len()) {
            // (Under its page's lock: a slot leaving its page's shared tile
            // takes the shared one's bytes, which no copy into it changes
            // meanwhile.)
            let _page = (tiles[slot].load(Ordering::Acquire) & SHARED_TILE != 0).then(|| crate::sparse::page_lock(self.page_of(slot)));
            self.tile_of(tiles, slot, true);
        }
    }

    /// Shaders may write the copy through a view: of a window on tiled
    /// memory, every slot of it gets a tile of its own, once. What a shader
    /// writes through a view need not be declared, nor stay inside the
    /// view's own range (the console's structure builder writes through a
    /// view of the whole window that `crate::memory` makes, at addresses it
    /// reads out of memory), and a slot without a tile of its own shows the
    /// tile of zeros all windows share (`crate::sparse::ZERO`), which such a
    /// write would spoil for every one of them. A second caller waits until
    /// the first has given them all: its view may go to the card next.
    pub(crate) fn writable(&self) {
        if self.tiles.is_some() {
            // (Copies into the window take tiles of their own from here on.)
            self.whole.store(true, Ordering::Release);
            self.whole_done.call_once(|| self.give_tiles(0, self.len as usize));
        }
    }

    /// Nothing waits to be copied back from the copy, and nothing lands in
    /// it: it may be replaced ([`sections_v2_pass`]).
    fn quiet(&self) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.flights.lock().unwrap_or_else(|e| e.into_inner()).0.is_empty()
            && !self.landing.load(Ordering::SeqCst)
            && self.landings.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// With `crate::watch::refresh_gen`: no generation of the copy's made
    /// until now holds any more.
    fn forget(&self) {
        if crate::watch::refresh_gen() {
            self.forgot.fetch_max(crate::watch::next_change(), Ordering::SeqCst);
        }
    }

    /// With `crate::watch::refresh_gen`: [`Shadow::nothing_new`] found
    /// `[from, to)` (inside the buffer) unchanged, having read `changes`
    /// (`crate::watch::generation`) before it looked. The pages whose bytes in
    /// the buffer the range holds whole are known so as of then.
    fn stamp(&self, from: usize, to: usize, changes: u64) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let base = start / PAGE;
        let clean = self.clean.get_or_init(|| {
            let pages = (self.start + self.len).div_ceil(PAGE as u64) - self.start / PAGE as u64;
            (0..pages).map(|_| AtomicU64::new(0)).collect()
        });
        for page in from / PAGE..=(to - 1) / PAGE {
            // (A page the range holds in part says nothing of the rest.)
            if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                if let Some(at) = clean.get(page - base) {
                    at.fetch_max(changes + 1, Ordering::SeqCst);
                }
            }
        }
    }

    /// With `crate::watch::refresh_gen` (`VICTORY_REFRESH_GEN=1`): whether
    /// [`Shadow::update`] of `[address, address + len)` is known to copy
    /// nothing from the generations alone, with no lock of the copy's or the
    /// journal's taken and nothing asked: every page of it was found
    /// unchanged ([`Shadow::stamp`]) as of a number no piece of it moved after
    /// (`crate::watch::unmoved_since`), nor the copy as a whole
    /// ([`Shadow::forget`]); it is write-watched; and the range is provably
    /// watched now: known by its bits (guarded view memory nothing wrote, a
    /// write faulting first), or, `asked`, after the submission's asking
    /// ahead, held by it (`crate::watch::still_known`). `false` says nothing:
    /// it is then refreshed as before.
    ///
    /// Why nothing is missed: after a yes of [`Shadow::nothing_new`] the copy
    /// held the title's bytes of the range as of every write the journal and
    /// the bits knew. A write to title memory since is known by its bits or
    /// the journal only after its page's piece moved (a fault clears the
    /// block's `PUBLISHED` bit before it opens the block; the kernel's and the
    /// guards' answers, our own writes and landings are noted, and put in
    /// beside a guard sets `BESIDE`; all move it). The copy's bytes change
    /// apart from title memory only under shader writes, whose ranges move
    /// their pieces when declared (`Shadow::writing`). What is not write-
    /// watched is never dropped. Memory the kernel watches, not known by its
    /// bits, is only dropped after the asking that would have found its
    /// writes noted them. Of the copy's own notes (`copied`, `ranged`) a yes
    /// changes only by a range taken whole being put out of `ranged`, which
    /// leaves the bytes as they were: the refresh would copy them again as
    /// they are.
    pub(crate) fn gen_same(&self, address: usize, len: usize, asked: bool) -> bool {
        if !crate::watch::refresh_gen() {
            return false;
        }
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        let Some(clean) = self.clean.get() else {
            return false;
        };
        if !matches!(self.watched.load(Ordering::SeqCst), 1 | GUARDED) {
            return false;
        }
        let forgot = self.forgot.load(Ordering::SeqCst);
        let base = start / PAGE;
        let mut since = u64::MAX;
        for page in from / PAGE..=(to - 1) / PAGE {
            let at = clean.get(page - base).map_or(0, |at| at.load(Ordering::SeqCst));
            // (`at` is one more than the number.)
            if at == 0 || at - 1 < forgot {
                return false;
            }
            since = since.min(at - 1);
        }
        let known = crate::watch::known_by_bits(from, to) || asked && crate::watch::still_known(from, to);
        if !known || !crate::watch::unmoved_since(from, to, since) {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        true
    }

    /// With `crate::watch::refresh_skip`: what [`Shadow::nothing_new`] reads
    /// of the copy itself just changed (or is changing, under the lock it is
    /// read under).
    fn moved(&self) {
        if crate::watch::refresh_skip() {
            self.moved.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // (Pushed below, with the lock held.)
        self.moved();
        // (`VICTORY_REFRESH_GEN=1`: the copy's bytes there may change apart
        // from title memory's; no generation made before holds of them.)
        if crate::watch::refresh_gen() {
            crate::watch::moved_range(range.0, range.1);
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            return;
        }
        // A window on tiled memory: a tile under every slot of the range
        // first, or what the shaders write into a slot without one is lost.
        // (Before the lists go, `crate::sparse::flush` maps them.)
        if self.tiles.is_some() {
            let (from, to) = self.inside(address, len);
            self.give_tiles(from, to);
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`; a piece is one slot
                    // of a window on tiled memory.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.piece_read(lo, hi - lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let snapshot = snapshot.as_mut_ptr() as usize;
            // (A window on tiled memory: a copy for each slot; its tiles
            // stay where they are while the window lives.)
            for (from, to) in parts.into_iter().filter(|&(from, to)| from < to) {
                snaps.extend(self.runs(from, to - from).map(|(a, n)| (self.cpu_read(a).0 as usize, snapshot + a, n)));
            }
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    if self.tiles.is_some() {
                        self.read_out(from, snapshot.as_mut_ptr().add(from), to - from);
                    } else {
                        copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                    }
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping (a piece: one slot of a window
                // on tiled memory); only the submitting thread writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.piece_write(at, n), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above; a tile at a time
        // for a window on tiled memory), read into room just reserved; the
        // card may write the mapping meanwhile, and each byte read is one it
        // held at some moment.
        unsafe {
            self.read_out(at, now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let start = self.start as usize;
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping (a piece: one slot of a window
                // on tiled memory), which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts(self.piece_read(at, n), n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            (at - (start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        self.moved();
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        UNDER_NS[9].fetch_add(1, Ordering::Relaxed);
        for (a, e) in busy {
            let t = std::time::Instant::now();
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let t = under_ns(0, t);
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_in(base, &copied, a, e, &written)
            };
            UNDER_NS[8].fetch_add(stale.len() as u64, Ordering::Relaxed);
            let t = under_ns(1, t);
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                self.data as usize
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            let t = under_ns(2, t);
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            let t = under_ns(3, t);
            *runs_left = left.into_inner().max(0) as usize;
            let mut taken = Vec::new();
            // The runs of all the pages, noted at once (`card.dirty` is
            // sorted and joined when it is taken).
            let mut changed: Vec<(usize, usize)> = Vec::new();
            let (mut runs_in, mut bytes_in) = (0u64, 0u64);
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                runs_in += runs.len() as u64;
                bytes_in += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                if self.card.is_some() {
                    changed.extend(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                }
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            MERGED[1].fetch_add(runs_in, Ordering::Relaxed);
            MERGED[2].fetch_add(bytes_in, Ordering::Relaxed);
            self.card_changed_runs(changed.into_iter());
            drop(before);
            drop(merging);
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                for page in taken {
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
                self.moved();
            }
            under_ns(4, t);
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            let t = std::time::Instant::now();
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            let t = under_ns(5, t);
            let _compared = Compared(t);
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                // Compared and put in, in one pass ([`under_fused`]), where
                // the most copies of their own the page can have are left
                // to take: they are taken first, and what is not used is
                // given back. (Whole words at word offsets of the copy: a
                // copy of its own is a run of more than 256 bytes.)
                let most = (n / 260 + 1) as i64;
                let fused = crate::host::words_under()
                    && under_fused()
                    && !crate::host::upcheck::on()
                    && at.is_multiple_of(4)
                    && lo.is_multiple_of(4)
                    && n.is_multiple_of(4)
                    && {
                        if left.fetch_sub(most, Ordering::Relaxed) >= most {
                            true
                        } else {
                            left.fetch_add(most, Ordering::Relaxed);
                            false
                        }
                    };
                let runs = if fused {
                    word_runs_put(lo, title, held)
                } else if crate::host::words_under() {
                    word_runs(lo, title, held)
                } else {
                    changed_runs(title, held)
                };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if fused {
                    debug_assert!(copies <= most);
                    left.fetch_add(most - copies, Ordering::Relaxed);
                    return Ok(Some(runs));
                }
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                if !fused {
                    for &(r, m) in &runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping (a page's part: one
                // slot of a window on tiled memory). The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.piece_write(at + r, m), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let bytes = self.update_copy(address, len);
        if bytes > 0 && crate::inplace::v2() {
            self.refreshed.fetch_add(bytes as u64, Ordering::Relaxed);
        }
        bytes
    }

    fn update_copy(&self, address: usize, len: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        // (`VICTORY_REFRESH_GEN=1`: read before anything is looked at, kept
        // with a yes as the generation it found, `Shadow::stamp`.)
        let changes = crate::watch::refresh_gen().then(crate::watch::generation);
        if !matches!(self.watched.load(Ordering::SeqCst), 1 | GUARDED) {
            return false;
        }
        // Around ranges shaders are writing the refresh asks gap by gap.
        if self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from) {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let same = crate::watch::nothing_new(from, to, start / PAGE, &copied, self.ranged(from, to));
        drop(copied);
        if let Some(changes) = changes
            && same
        {
            self.stamp(from, to, changes);
        }
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// [`Shadow::nothing_new`], and with `crate::watch::refresh_skip` a yes
    /// kept ([`Shadow::know`]) with the numbers of the changes read before it
    /// looked. Only where a later [`Shadow::known_same`] can use it
    /// (`crate::host`'s refreshes in front): elsewhere, [`Shadow::nothing_new`]
    /// alone, as before.
    pub(crate) fn nothing_new_known(&self, address: usize, len: usize) -> bool {
        if !crate::watch::refresh_skip() || self.place.is_some() {
            return self.nothing_new(address, len);
        }
        let ((changes, ahead), own) = (crate::watch::moves(), self.moved.load(Ordering::SeqCst));
        let same = self.nothing_new(address, len);
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if same && from < to {
            self.know(from, to, changes, ahead, own);
        }
        same
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known). The caller holds `copied`'s lock.
    fn ranged(&self, from: usize, to: usize) -> u64 {
        let ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
        ranged.iter().filter(|r| r.0 <= from && to <= r.1).map(|r| r.2).max().unwrap_or(0)
    }

    /// With `crate::watch::refresh_skip`: [`Shadow::nothing_new`] found that
    /// `[from, to)` (inside the buffer) would copy nothing, having read the
    /// numbers `changes` and `ahead` (`crate::watch::moves`) and `own`
    /// ([`Shadow::moved`]) before it looked.
    fn know(&self, from: usize, to: usize, changes: u64, ahead: u64, own: u64) {
        // Another thread at it (the heap's views, many to a copy): not kept,
        // and looked at again next time.
        let Ok(mut known) = self.known.try_lock() else {
            return;
        };
        // One that holds it, as of then or later, will do.
        if known.at.iter().any(|k| k.0 <= from && to <= k.1 && k.0 < k.1 && k.2 >= changes && k.4 == own) {
            return;
        }
        // In place of one that this holds, or of one as of an older own
        // number, or the next.
        let at = known
            .at
            .iter()
            .position(|k| k.0 >= k.1 || (from <= k.0 && k.1 <= to) || k.4 != own)
            .unwrap_or_else(|| {
                known.next = (known.next + 1) % known.at.len();
                known.next
            });
        known.at[at] = (from, to, changes, ahead, own);
    }

    /// With `crate::watch::refresh_skip` (`VICTORY_REFRESH_SKIP=1`): whether
    /// [`Shadow::nothing_new`] of `[address, address + len)` is known to say
    /// yes without its looking: a range that holds it was found so
    /// ([`Shadow::know`]), and nothing it read changed since, neither of the
    /// copy's own nor any page of the range
    /// (`crate::watch::unmoved_since`); if the ranges asked ahead changed,
    /// the range is still held by one or known by its bits
    /// (`crate::watch::still_known`). `false` if that is not known, which
    /// says nothing: [`Shadow::nothing_new`] is then asked as before.
    ///
    /// Why the answer is the same: [`Shadow::nothing_new`] reads `watched`,
    /// `pending`, `copied` and `ranged` of the copy, each change of which
    /// moves its number ([`Shadow::moved`]) under the lock it reads it with
    /// (or after the store); and of the range, the journal's notes and the
    /// blocks' bits, each change of which gives the pages' piece a number
    /// above all before (`crate::watch::moved_page`). The numbers were read
    /// before it looked: a change it did not see has a higher one. Of a
    /// range that holds this one, a yes holds for this one too: fewer pages
    /// to have been written, and every range taken whole that holds the
    /// other holds it.
    pub(crate) fn known_same(&self, address: usize, len: usize) -> bool {
        if !crate::watch::refresh_skip() {
            return false;
        }
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        let own = self.moved.load(Ordering::SeqCst);
        let ahead = crate::watch::moves_ahead();
        let Ok(mut known) = self.known.try_lock() else {
            return false;
        };
        let Some(k) = known.at.iter_mut().find(|k| k.0 <= from && to <= k.1 && k.0 < k.1 && k.4 == own) else {
            return false;
        };
        // The ranges asked ahead first, then the pages (a page noted as an
        // asking ahead set its ranges is noted before they are set).
        if k.3 != ahead {
            if !crate::watch::still_known(k.0, k.1) {
                return false;
            }
            k.3 = ahead;
        }
        if !crate::watch::unmoved_since(k.0, k.1, k.2) {
            // Not again: a change of it stays.
            *k = (0, 0, 0, 0, 0);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        true
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            if let Some((now, written)) = crate::watch::writes(from, to, true) {
                // (A range whose blocks rest after a write has no guard now.)
                let guarded = crate::watch::guarded(from, to) || self.watched.load(Ordering::Relaxed) == GUARDED;
                self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
                self.moved();
                let copied = self.copy_stale(from, to, now, &written);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::SeqCst);
            self.moved();
            self.forget();
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut held = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy (read a tile at a time
                // for a window on tiled memory); `held` holds `n`.
                unsafe { self.read_out(at - start, held.as_mut_ptr(), n) };
                let copy = &held[..n];
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let base = self.start as usize / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        // (`copied` and `ranged` change below, with `copied`'s lock held.)
        self.moved();
        let mut writes = written.iter().peekable();
        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let ranged = if crate::watch::light() { self.ranged(from, to) } else { 0 };
        let (mut runs, mut run) = (Vec::new(), None::<(usize, bool)>);
        // Pages taken before and written since: in the order of their runs.
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            let taken = (*at).max(ranged);
            if taken == 0 || write > taken {
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                // Cut where pages taken before meet pages never taken.
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                }
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else if let Some((first, known)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        let runs = by_parts(runs, &again_at, &crate::watch::parts_written(&again_at));
        let bytes = self.take_all(runs);
        if crate::watch::light() {
            // All of the range is in the copy as of this asking.
            let mut ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
            ranged[0] = (from, to, now);
            if to - from >= ranged[1].1 - ranged[1].0 {
                ranged[1] = (from, to, now);
            }
        }
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> usize {
        const LONG: usize = 1 << 20;
        const PART: usize = 256 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            for (from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            this.take(from, to, known);
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), next - at) };
                    if title == held {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        held.copy_from_slice(title);
                        self.changed(at - start, next - start);
                        self.card_changed(at - start, next - start);
                    }
                    at = next;
                }
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let Some(card) = self.card.as_ref().filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed()) else {
            if known && self.card.is_some() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                return self.take_landed(from, to);
            }
            return self.copy(from, to);
        };
        let whole = !known && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let start = self.start as usize;
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                let runs = if whole { vec![(0, n)] } else { dword_runs(at, held, title, 0) };
                for &(a, len) in &runs {
                    held[a..a + len].copy_from_slice(&title[a..a + len]);
                    self.changed(at - start + a, at - start + a + len);
                }
                self.card_changed_runs(runs.iter().map(|&(a, len)| (at - start + a, at - start + a + len)));
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                SEND[0].fetch_add(n as u64, Ordering::Relaxed);
                if runs.is_empty() {
                    SEND[1].fetch_add(n as u64, Ordering::Relaxed);
                }
                SEND[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                SEND[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                at += n;
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if self.tiles.is_some() {
            if from < to {
                self.copy_tiled(from - start, to - start);
            }
        } else if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            // SAFETY: inside the mapping (`from` and `to` are within the buffer).
            let at = unsafe { self.data.add(from - start) };
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// [`Shadow::copy`] of a window on tiled memory: offsets `[a, b)`, a slot
    /// at a time. A slot without a tile is given one only for bytes that are
    /// not all zeros: without one it reads as zeros, which is what title
    /// memory holds there (or has not mapped).
    fn copy_tiled(&self, a: usize, b: usize) {
        thread_local! {
            /// A slot's bytes of title memory, as read.
            static SLOT: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let tile = crate::sparse::TILE;
        let Some(tiles) = &self.tiles else {
            return;
        };
        for (at, n) in self.runs(a, b - a) {
            let title = (start + at) as *const u8;
            let slot = at / tile;
            let held = tiles.get(slot).map_or(0, |t| t.load(Ordering::Acquire));
            if held != 0 && held & SHARED_TILE == 0 {
                let (to, _) = self.cpu_write(at);
                crate::host::copy_mapped(to, title, n, false);
                continue;
            }
            // A shared tile, or none yet: under the page's lock, from the
            // read of title memory to the last byte written (two windows over
            // the page leave the newer bytes last).
            let _page = crate::sparse::page_lock(self.page_of(slot));
            if held != 0 {
                let (to, _) = self.cpu_write(at);
                crate::host::copy_mapped(to, title, n, false);
                continue;
            }
            SLOT.with_borrow_mut(|bytes| {
                bytes.resize(tile, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(bytes.as_mut_ptr(), title, n, false);
                if crate::sparse::all_zeros(&bytes[..n]) {
                    crate::sparse::left_zeros(n);
                    return;
                }
                // The slot's tile, filled whole from title memory: a shared
                // one may hold older bytes of another window's copy around
                // this run, a new one zeros where title memory holds bytes.
                let (to, _) = self.cpu_write(slot * tile);
                crate::host::copy_mapped(to, (start + slot * tile) as *const u8, tile, false);
            });
        }
    }

    /// Of a window on tiled memory: whether the slot of offset `at` has a
    /// tile (every other copy: true).
    #[cfg(test)]
    fn has_tile(&self, at: usize) -> bool {
        self.tiles.as_ref().is_none_or(|tiles| tiles.get(at / crate::sparse::TILE).is_some_and(|t| t.load(Ordering::Acquire) != 0))
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let most = runs.size_hint().0;
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        dirty.reserve(most);
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // (Under the lock: what takes the list sees it or finds it set.)
        card.touched.store(true, Ordering::Release);
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                staging: none(),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                size: len.next_multiple_of(PIECE as u64),
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            let near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
            let parts: Vec<(usize, usize)> = outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.data.add(lo), &parts, true, notes, self) };
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.note_landing(lo, hi);
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands. (A piece is one slot of a window on tiled memory.)
        unsafe { crate::land::piece(self.start as usize + at, self.piece_read(at, n), held.add(at), &[(0, n)], false, notes, self) }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = copied.get_mut(page) else {
            return false;
        };
        let held = *at != 0 && *at >= before && crate::watch::block_published(block);
        if held {
            *at = (*at).max(now);
            self.moved();
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            staging: buffer,
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
                touched: Default::default(),
            size: len as u64,
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| !(*b as u32 * 5 + round).is_multiple_of(3)) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// Answers a thread remembers.
const FOUND_MOST: usize = 1024;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize % FOUND_MOST
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

/// Whether a thread remembers the asks that no title buffer holds too
/// (`VICTORY_FIND_NONE=1`; off by default; named in `VICTORY_AB`, on and off
/// while the title runs): such an ask then goes to the windows ([`loose`])
/// at once, without the table of title buffers.
///
/// Why: nearly every host copy is a window outside title buffers (x312 at
/// eleven minutes: 2,402 of them, 3,060 MB, beside a handful of buffers'
/// copies), and [`FOUND`] holds buffers' answers only. So each ask about a
/// window took [`BUFFERS`] shared and went back over up to 64 of its entries
/// to find that none holds it, at every view of every draw, from eight
/// translating threads at once. In x312's profile [`lookup`] was 13.7% of
/// those threads' running time (a quarter of it that walk back), and a fifth
/// of all their waiting was for this lock (`buffers_read`), behind whoever
/// took it to change the table.
fn find_none() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Result<bool, u32>> = std::sync::OnceLock::new();
        match BIT.get_or_init(|| match crate::ab::bit("VICTORY_FIND_NONE") {
            Some(bit) => Err(bit),
            None => Ok(std::env::var_os("VICTORY_FIND_NONE").is_some_and(|v| v == "1")),
        }) {
            Ok(on) => *on,
            Err(bit) => crate::ab::on(*bit),
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_FIND_NONE").is_some_and(|v| v == "1"))
    }
}

/// An ask (address, bytes) no title buffer held, and the count of changes of
/// [`BUFFERS`] it was so at.
type FoundNone = (u64, u64, u64);

thread_local! {
    /// The asks of [`lookup`] that no title buffer held ([`find_none`]), by
    /// the hash [`FOUND`] is kept by. (The count is never 0, so an empty
    /// place answers no ask.)
    static NONE: std::cell::RefCell<Vec<FoundNone>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether what this thread remembers at an ask's place ([`NONE`]) is that
/// ask, with [`BUFFERS`] at the same count of changes as then.
fn none_is(kept: Option<&FoundNone>, address: u64, len: u64, changed: u64) -> bool {
    kept.is_some_and(|&kept| kept == (address, len, changed))
}

/// Whether this thread remembers that no title buffer holds an ask, with
/// nothing changed in [`BUFFERS`] since. (Whoever changes the table counts
/// first, under its lock, and changes it after: an answer given at the old
/// count is one given before the change, as an ask that held the table
/// shared just before it would have got.)
fn found_none(address: u64, len: u64) -> bool {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    NONE.with(|n| none_is(n.borrow().get(found_at(address, len)), address, len, changed))
}

/// Remembers that no title buffer held an ask while `changed` was the count.
fn remember_none(address: u64, len: u64, changed: u64) {
    NONE.with(|n| {
        let mut n = n.borrow_mut();
        if n.is_empty() {
            n.resize(FOUND_MOST, (0, 0, 0));
        }
        n[found_at(address, len)] = (address, len, changed);
    });
}

#[cfg(test)]
mod find_none_tests {
    use super::{NONE, found_at, none_is, remember_none};

    /// An ask remembered as held by no title buffer is that ask, at that
    /// count of the table's changes, and nothing else.
    #[test]
    fn an_ask_no_buffer_held_is_remembered_until_the_table_changes() {
        let (address, len) = (0x9_5700_0000_u64, 0x3740_u64);
        let kept = |a: u64, l: u64, at: u64| NONE.with(|n| none_is(n.borrow().get(found_at(a, l)), a, l, at));
        // Nothing is remembered at first, and no count is 0.
        assert!(!kept(address, len, 7));
        assert!(!kept(0, 0, 0));
        remember_none(address, len, 7);
        assert!(kept(address, len, 7));
        // The table changed since; another length; another address.
        assert!(!kept(address, len, 8));
        assert!(!kept(address, len + 1, 7));
        assert!(!kept(address + 0x1000, len, 7));
        // Remembered again at the new count, the old one is gone.
        remember_none(address, len, 8);
        assert!(kept(address, len, 8));
        assert!(!kept(address, len, 7));
    }
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    // (Each window once, by its own range: [`dedup`].)
    spans.extend(loose.iter().filter(|(key, s)| **key == s.span()).map(|(&(start, len), _)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
///
/// (`#[track_caller]`: the memory line names the place that asked for a
/// window without a length, [`unsized_askers`].)
#[track_caller]
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
#[track_caller]
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    // With the strict window budget over its cap ([`over_cap`]), a new
    // window of a draw is cut finer: as with a finer grid. So too with the
    // memory brake on (`crate::brake`).
    if !fine() && !over_cap() && !crate::brake::engaged() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

#[track_caller]
fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let at = std::panic::Location::caller();
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    // `VICTORY_FIND_NONE=1`: an ask this thread found in no title buffer,
    // the table unchanged since, goes to the windows at once.
    let none = quick && find_none();
    if none && found_none(address, len) {
        return loose(address, end, len <= 1, any, at);
    }
    {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((_, Entry { shadow: Some(shadow), .. })) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, BUFFERS_CHANGED.load(Ordering::SeqCst), shadow);
                }
                return Some(shadow.clone());
            }
            Some(_) => {}
            None => {
                // (The count as it is under the lock, as above.)
                let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
                drop(map);
                if none {
                    remember_none(address, len, changed);
                }
                return loose(address, end, len <= 1, any, at);
            }
        }
    }
    // The buffer's copy is not made yet (its first use).
    if lookup_outside() {
        return lookup_made_outside(address, end, len, any, at, make_copy);
    }
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any, at);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        // (With the table held for writing: every ask of every thread waits
        // meanwhile. Not so with `VICTORY_LOOKUP_OUTSIDE=1`, above.)
        let len = entry.end - key.0;
        entry.shadow = make_copy(key.0, len, false);
    }
    entry.shadow.clone()
}

/// Whether a title buffer's copy is made outside the table's lock
/// (`VICTORY_LOOKUP_OUTSIDE=1`; off by default; A/B-able by that name).
///
/// Why: [`lookup`] made the copy with [`BUFFERS`] held for writing, and
/// making one can take long: in place it opens the title's memory as a host
/// heap (`crate::inplace::place_for`, `OpenExistingHeapFromAddress1`). In
/// x321's profile the table was held that way for 3 s of a minute, up to
/// 0.44 s at a time, and every ask of every translating thread stood at
/// [`buffers_read`] meanwhile: 5.7% of those threads' time, in stalls.
///
/// With it the table is held only to look and to put the copy in. One thread
/// makes a buffer's copy ([`MAKING`]); others that ask for the same buffer
/// wait for that one, and asks for other buffers go on.
fn lookup_outside() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LOOKUP_OUTSIDE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOOKUP_OUTSIDE").is_some_and(|v| v == "1"))
}

/// A title buffer's copy being made outside the table's lock
/// ([`lookup_outside`]): who else asks for that buffer waits here.
#[derive(Default)]
struct Making {
    done: Mutex<bool>,
    moved: std::sync::Condvar,
}

impl Making {
    fn wait(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.moved.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// The title buffers whose copies are being made ([`lookup_outside`]), by
/// their key in [`BUFFERS`]. [`BUFFERS`] may be taken shared with this held;
/// this is never taken with [`BUFFERS`] held.
static MAKING: Mutex<Vec<((u64, usize), Arc<Making>)>> = Mutex::new(Vec::new());

/// Takes a buffer out of [`MAKING`] and wakes who waits for its copy,
/// however the making ends.
struct Made<'a>((u64, usize), &'a Making);

impl Drop for Made<'_> {
    fn drop(&mut self) {
        MAKING.lock().unwrap_or_else(|e| e.into_inner()).retain(|(key, _)| *key != self.0);
        *self.1.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.1.moved.notify_all();
    }
}

/// [`lookup`] of an ask that a title buffer holds whose copy is not made,
/// with [`lookup_outside`]: `make` (the buffer's start and bytes, and that
/// it is outside the lock) makes it with no lock held.
fn lookup_made_outside(
    address: u64,
    end: u64,
    len: u64,
    any: bool,
    at: &'static std::panic::Location<'static>,
    make: impl Fn(u64, u64, bool) -> Option<Arc<Shadow>>,
) -> Option<Arc<Shadow>> {
    loop {
        // Looked at with the makers' table held: a maker puts its copy in
        // before it leaves that table, so a buffer found here without a copy
        // and without a maker has none coming.
        let mut making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
        let (key, bytes) = {
            let map = buffers_read();
            match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
                Some((_, Entry { shadow: Some(shadow), .. })) => return Some(shadow.clone()),
                Some((key, entry)) => (*key, entry.end - key.0),
                None => {
                    drop(map);
                    drop(making);
                    return loose(address, end, len <= 1, any, at);
                }
            }
        };
        // Another thread is making it: this one waits for that, and looks
        // again.
        if let Some(theirs) = making.iter().find(|(k, _)| *k == key).map(|(_, m)| m.clone()) {
            drop(making);
            let began = std::time::Instant::now();
            theirs.wait();
            MADE_STATS[4].fetch_add(1, Ordering::Relaxed);
            MADE_STATS[5].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            continue;
        }
        let mine = Arc::new(Making::default());
        making.push((key, mine.clone()));
        drop(making);
        let _made = Made(key, &mine);
        let copy = make(key.0, bytes, true);
        let mut map = buffers();
        return match map.get_mut(&key) {
            // Still the buffer it was made for, and still without a copy.
            Some(entry) if entry.shadow.is_none() && entry.end == key.0 + bytes => {
                entry.shadow = copy;
                entry.shadow.clone()
            }
            // A copy came meanwhile (one made under the lock while the
            // switch changed): that one stands, this one goes.
            Some(Entry { shadow: Some(there), end: its_end }) if *its_end >= end => Some(there.clone()),
            // The title let the buffer go, or made another at its place: the
            // ask keeps the copy made for it, as one whose buffer goes right
            // after ("lists that still hold its copy keep it alive").
            _ => copy,
        };
    }
}

/// Title buffers' copies made since the start ([`make_copy`]): under the
/// table's lock, how many and the microseconds they took; outside it
/// ([`lookup_outside`]), the same; asks that waited for a copy another thread
/// was making, and the microseconds they waited.
static MADE_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// [`make_copy_now`], timed. One that takes long is said, with the sums:
/// under the lock it is a stall of every thread that asks about a buffer.
fn make_copy(start: u64, len: u64, outside: bool) -> Option<Arc<Shadow>> {
    let began = std::time::Instant::now();
    let made = make_copy_now(start, len);
    let us = began.elapsed().as_micros() as u64;
    let place = if outside { 2 } else { 0 };
    MADE_STATS[place].fetch_add(1, Ordering::Relaxed);
    MADE_STATS[place + 1].fetch_add(us, Ordering::Relaxed);
    if us >= 2_000 {
        let n: [u64; 6] = std::array::from_fn(|i| MADE_STATS[i].load(Ordering::Relaxed));
        tracing::info!(
            "a title buffer's copy took {:.1} ms to make {} the table's lock (VICTORY_LOOKUP_OUTSIDE): {start:#x}+{len:#x}{}; since the start {} made under it in {:.0} ms, {} outside it in {:.0} ms, {} asks waited {:.0} ms for a copy being made",
            us as f64 / 1e3,
            if outside { "outside" } else { "under" },
            if made.is_some() { "" } else { " (none could be made)" },
            n[0],
            n[1] as f64 / 1e3,
            n[2],
            n[3] as f64 / 1e3,
            n[4],
            n[5] as f64 / 1e3,
        );
    }
    made
}

/// The copy of the title buffer `[start, start + len)`, made now: in place
/// where the title's memory can be opened, else a host buffer (and with
/// `cards` one in the card's memory for a big one).
fn make_copy_now(start: u64, len: u64) -> Option<Arc<Shadow>> {
    // (The lines below name the buffer's start as they did in `lookup`.)
    let key = (start,);
    {
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        let big = cards() && (size >= card_limits().0 || card_all());
        // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
        // title's 32-bit graphics heap in place, big or not.
        if let Some(placed) = crate::port::place_for(key.0, len, false) {
            return Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
        }
        // `VICTORY_INPLACE_BIG=1`: big ones are tried in place too, and only
        // those that cannot be opened (pages scattered over the pool) get the
        // card's copy. On a shared-memory GPU (ROG Xbox Ally X) the card's
        // copy is the same memory twice, and its sending up and compares
        // were ~22 ms of the card a frame (x110); without the card's copy at
        // all the scattered ones were compared on the CPU, 145 ms (x143).
        let big_in_place = big_in_place();
        if (!big || big_in_place) && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            return Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
        }
        let (buffer, data) = host()?.shared_buffer(size)?;
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        let (buffer, card) = match card_for(size) {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                let card = Card {
                    staging: buffer,
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                touched: Default::default(),
                    size,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&shadow));
        }
        Some(shadow)
    }
}

#[cfg(test)]
mod lookup_outside_tests {
    use super::{Arc, MAKING, Shadow, lookup_made_outside, peek, register, unregister};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    /// A copy with no host buffer behind it, of `[start, start + len)`.
    fn copy(start: u64, len: u64) -> Arc<Shadow> {
        let bytes: &'static mut [u8] = Box::leak(vec![0u8; len as usize].into_boxed_slice());
        Shadow::unbacked(start, bytes.as_mut_ptr(), len, false)
    }

    fn here() -> &'static std::panic::Location<'static> {
        std::panic::Location::caller()
    }

    /// Whether a copy of the buffer with this key is being made.
    fn making(key: (u64, usize)) -> bool {
        MAKING.lock().unwrap().iter().any(|(k, _)| *k == key)
    }

    #[test]
    fn a_copy_made_outside_the_lock_is_put_in_and_found_again() {
        let (resource, start, len) = (0x71_0001_usize, 0x71_2300_0000_u64, 0x1000_u64);
        register(resource, start, len);
        let made = AtomicU32::new(0);
        let ask = || {
            lookup_made_outside(start + 16, start + 48, 32, true, here(), |s, n, outside| {
                assert!(outside);
                assert_eq!((s, n), (start, len));
                made.fetch_add(1, Ordering::Relaxed);
                Some(copy(s, n))
            })
        };
        let first = ask().expect("its buffer is there");
        assert_eq!(first.span(), (start, len));
        // In the table now: found by anyone, and not made again.
        assert!(Arc::ptr_eq(&first, &peek(start + 16, 32).expect("put in")));
        assert!(Arc::ptr_eq(&first, &ask().expect("found")));
        assert_eq!(made.load(Ordering::Relaxed), 1);
        assert!(!making((start, resource)));
        unregister(resource, start);
    }

    #[test]
    fn other_buffers_are_found_while_one_is_made_and_the_same_one_is_waited_for() {
        let (slow, quick) = ((0x71_0002_usize, 0x71_2400_0000_u64), (0x71_0003_usize, 0x71_2500_0000_u64));
        let len = 0x1000_u64;
        register(slow.0, slow.1, len);
        register(quick.0, quick.1, len);
        let ready = lookup_made_outside(quick.1, quick.1 + 8, 8, true, here(), |s, n, _| Some(copy(s, n))).expect("made");
        let (began_tx, began_rx) = mpsc::channel::<()>();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let made = AtomicU32::new(0);
        let made = &made;
        std::thread::scope(|scope| {
            // The first asks for the slow buffer; its making stands until
            // told to go on.
            let first = scope.spawn(move || {
                lookup_made_outside(slow.1, slow.1 + 8, 8, true, here(), |s, n, _| {
                    made.fetch_add(1, Ordering::Relaxed);
                    began_tx.send(()).unwrap();
                    go_rx.recv().unwrap();
                    Some(copy(s, n))
                })
            });
            began_rx.recv_timeout(Duration::from_secs(10)).expect("the making began");
            // Meanwhile the table is free: another buffer is found. (On a
            // thread of its own, so that a table held fails the test and
            // does not hang it.)
            let (found_tx, found_rx) = mpsc::channel();
            scope.spawn(move || found_tx.send(peek(quick.1, 8)).unwrap());
            let found = found_rx.recv_timeout(Duration::from_secs(10)).expect("the table is not held while a copy is made");
            assert!(Arc::ptr_eq(&ready, &found.expect("there")));
            assert!(making((slow.1, slow.0)));
            // A second ask for the slow buffer waits for the first's copy
            // and makes none.
            let second = scope.spawn(move || {
                lookup_made_outside(slow.1 + 64, slow.1 + 72, 8, true, here(), |_, _, _| {
                    made.fetch_add(1, Ordering::Relaxed);
                    None
                })
            });
            std::thread::sleep(Duration::from_millis(50));
            assert!(!second.is_finished());
            go_tx.send(()).unwrap();
            let (a, b) = (first.join().unwrap().expect("made"), second.join().unwrap().expect("waited for"));
            assert!(Arc::ptr_eq(&a, &b));
        });
        assert_eq!(made.load(Ordering::Relaxed), 1);
        assert!(!making((slow.1, slow.0)));
        unregister(slow.0, slow.1);
        unregister(quick.0, quick.1);
    }

    #[test]
    fn a_buffer_let_go_while_its_copy_is_made_leaves_the_ask_its_copy() {
        let (resource, start, len) = (0x71_0004_usize, 0x71_2600_0000_u64, 0x1000_u64);
        register(resource, start, len);
        let got = lookup_made_outside(start, start + 8, 8, true, here(), |s, n, _| {
            // (No lock is held here: the title's release goes through.)
            unregister(resource, start);
            Some(copy(s, n))
        })
        .expect("the copy made for it");
        assert_eq!(got.span(), (start, len));
        assert!(peek(start, 8).is_none());
        assert!(!making((start, resource)));
    }

    #[test]
    fn a_copy_that_cannot_be_made_is_asked_for_again() {
        let (resource, start, len) = (0x71_0005_usize, 0x71_2700_0000_u64, 0x1000_u64);
        register(resource, start, len);
        // (No host: nothing is made, the ask gets none, as before.)
        assert!(lookup_made_outside(start, start + 8, 8, true, here(), |_, _, _| None).is_none());
        assert!(!making((start, resource)));
        // The next ask tries again, and its copy is put in.
        let got = lookup_made_outside(start, start + 8, 8, true, here(), |s, n, _| Some(copy(s, n))).expect("made");
        assert!(Arc::ptr_eq(&got, &peek(start, 8).expect("put in")));
        unregister(resource, start);
    }
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether an ask with a length whose own window is not there takes a
/// window there already that holds what it needs, before one is made
/// (`VICTORY_WINDOW_DEDUP=1`; off by default).
///
/// On a grid finer than 4 MiB the same memory lay in several windows, each
/// a copy of its own: root views take their whole 4 MiB cell, and every
/// slot's and draw's ask its own window on the grid inside it. In x173's
/// load burst the windows held 3,956 MB and lay over 2,441 MB of title
/// memory, and the card was lost with 50 MB of the PC's memory free.
///
/// - A slot's ask (`find`) takes a window that holds all of the window it
///   is named by ([`window_of`]), and that window then stands under the
///   ask's name too: every later ask by that name (the pass over the heap
///   that brings the slot's copy up to date, `buffer_copy`; a list's root
///   view found again) finds the same window, as it found the one made for
///   the name. A name stands for one window until that window goes, and a
///   window goes with all of its names at once ([`names`]), only when
///   nothing but the table holds it: no list (its count), no slot (its
///   buffer's count), as before.
/// - A draw's ask (`find_any`) takes, beyond [`holder`]'s windows of its own
///   cell, one that begins up to [`WINDOW`] below and holds its range.
/// - An ask without a length (a root view, which reads on to its window's
///   end) is left as it was: another window would change what it reads;
///   so is a slot's ask named by a whole 4 MiB cell, the name a root view
///   takes too.
/// - Windows in place are not taken (`in_place_let_go` takes them out of
///   the table by their own range, and a name standing for one elsewhere
///   would be left behind).
///
/// shortcut: windows made before a longer one that holds them stay (the
/// slots that show them are not made again); later asks take the longer.
fn dedup() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_DEDUP").is_some_and(|v| v == "1"))
}

/// Since the start, with [`dedup`]: asks of slots that took a window there
/// already and the bytes of the windows they did not make, and the same of
/// draws' asks.
static DEDUP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// For the memory line ([`dedup`]): since the start, asks of slots that
/// took a window there already and the bytes they did not make, the same
/// of draws, and the names that stand for another window now.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_dedup() -> [u64; 5] {
    let aliases = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        loose.iter().filter(|(key, s)| **key != s.span()).count() as u64
    };
    [
        DEDUP[0].load(Ordering::Relaxed),
        DEDUP[1].load(Ordering::Relaxed),
        DEDUP[2].load(Ordering::Relaxed),
        DEDUP[3].load(Ordering::Relaxed),
        aliases,
    ]
}

/// With [`dedup`]: of the windows of `map` that begin up to [`WINDOW`]
/// below `address`, the one that holds `[address, end)` ([`holder`]'s
/// choice, by each window's own range), but not one in place.
fn holding(map: &BTreeMap<(u64, u64), Arc<Shadow>>, address: u64, end: u64) -> Option<Arc<Shadow>> {
    let there = || {
        map.range((address.saturating_sub(WINDOW), 0)..=(address, u64::MAX))
            .map(|(_, s)| s)
            .filter(|s| s.place.is_none())
    };
    let best = holder(there().map(|s| s.span()), address, end)?;
    there().find(|s| s.span() == best).cloned()
}

/// How many names of the table of windows stand for each window (by the
/// copy's address): one, unless [`dedup`] gave a window more (without
/// it, none are counted: each window has one).
fn names(map: &BTreeMap<(u64, u64), Arc<Shadow>>) -> std::collections::HashMap<usize, usize> {
    let mut names = std::collections::HashMap::new();
    if !dedup() {
        return names;
    }
    for s in map.values() {
        *names.entry(Arc::as_ptr(s) as usize).or_insert(0) += 1;
    }
    names
}

/// Whether only the table of windows holds `s`, under all of its `names`.
fn table_alone(s: &Arc<Shadow>, names: &std::collections::HashMap<usize, usize>) -> bool {
    Arc::strong_count(s) == names.get(&(Arc::as_ptr(s) as usize)).copied().unwrap_or(1)
}

/// Takes out of `map` every other name of the windows in `gone`, and gives
/// each window once.
fn with_all_names(map: &mut BTreeMap<(u64, u64), Arc<Shadow>>, mut gone: Vec<Arc<Shadow>>) -> Vec<Arc<Shadow>> {
    if !dedup() {
        return gone;
    }
    let ids: std::collections::HashSet<usize> = gone.iter().map(|s| Arc::as_ptr(s) as usize).collect();
    if ids.is_empty() {
        return gone;
    }
    let keys: Vec<(u64, u64)> = map
        .iter()
        .filter(|(_, s)| ids.contains(&(Arc::as_ptr(s) as usize)))
        .map(|(key, _)| *key)
        .collect();
    gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    let mut seen = std::collections::HashSet::new();
    gone.retain(|s| seen.insert(Arc::as_ptr(s) as usize));
    gone
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    // (Each window by its own range: a name [`dedup`] gave it lies inside.)
    cover(loose.iter().filter(|(key, s)| **key == s.span()).map(|(key, _)| *key))
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    let (staging, data) = host.shared_buffer(len)?;
    let on_card = if room && USED.fetch_add(len, Ordering::Relaxed) + len <= most {
        host.uav_buffer(len).or_else(|| {
            USED.fetch_sub(len, Ordering::Relaxed);
            None
        })
    } else {
        if room {
            USED.fetch_sub(len, Ordering::Relaxed);
        }
        None
    };
    let buffer = match on_card {
        Some(buffer) => {
            BY_ADDRESS_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
            buffer
        }
        None => host.shared_buffer(len)?.0,
    };
    crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        size: len,
    });
    let shadow = Arc::new(shadow);
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&shadow));
    Some(shadow)
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());

/// The places in our source that asked for a window without a length, in
/// the order they first did: each a call of [`find`] or [`find_any`]
/// (`#[track_caller]`), known by its file, line and column. Their bit in a
/// window's `unsized_by` is their place here; the last bit stands for any
/// place past the table's end.
static ASKERS: [std::sync::OnceLock<&'static std::panic::Location<'static>>; 63] = [const { std::sync::OnceLock::new() }; 63];

/// The bit of the place `at` ([`ASKERS`]), the first free one taken for a
/// place not seen before; 63 once the table is full.
fn asker(at: &'static std::panic::Location<'static>) -> u32 {
    let same = |l: &std::panic::Location<'_>| std::ptr::eq(l, at) || (l.line() == at.line() && l.column() == at.column() && l.file() == at.file());
    for (i, slot) in ASKERS.iter().enumerate() {
        if same(slot.get_or_init(|| at)) {
            return i as u32;
        }
    }
    ASKERS.len() as u32
}

/// For the memory line, of the windows alive that were asked for without a
/// length (those of [`window_use`]): by the place in our source that asked
/// for them so ([`asker`]), the place, its windows, their bytes, and how
/// many of them no other place asked for so; most bytes first. A window two
/// places asked for counts under both.
#[cfg(feature = "diagnostics")]
pub(crate) fn unsized_askers() -> Vec<(String, u64, u64, u64)> {
    let mut by = [(0u64, 0u64, 0u64); 64];
    {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // Each window once, under its own name ([`dedup`]).
        for s in loose.iter().filter_map(|(key, s)| (*key == s.span()).then_some(s)) {
            if s.unsized_asks.load(Ordering::Relaxed) == 0 {
                continue;
            }
            let mask = s.unsized_by.load(Ordering::Relaxed);
            for (bit, place) in by.iter_mut().enumerate() {
                if (mask >> bit) & 1 == 1 {
                    place.0 += 1;
                    place.1 += s.len;
                    place.2 += u64::from(mask.count_ones() == 1);
                }
            }
        }
    }
    let name = |bit: usize| -> String {
        let Some(at) = ASKERS.get(bit).and_then(|slot| slot.get()) else {
            return "other places".into();
        };
        let file = at.file().replace('\\', "/");
        let file = file.rsplit_once("/src/").map_or(file.as_str(), |(_, f)| f);
        format!("{file}:{}", at.line())
    };
    let mut out: Vec<(String, u64, u64, u64)> = by
        .iter()
        .enumerate()
        .filter(|(_, place)| place.0 > 0)
        .map(|(bit, &(windows, bytes, alone))| (name(bit), windows, bytes, alone))
        .collect();
    out.sort_by_key(|place| std::cmp::Reverse(place.2));
    out
}

#[cfg(test)]
mod asker_tests {
    use super::asker;

    #[track_caller]
    fn here() -> &'static std::panic::Location<'static> {
        std::panic::Location::caller()
    }

    /// Two places get two bits, and a place keeps its bit.
    #[test]
    fn places_are_told_apart_and_keep_their_bit() {
        let first = here();
        let second = here();
        assert_ne!(asker(first), asker(second));
        assert_eq!(asker(first), asker(first));
        assert_eq!(asker(second), asker(second));
    }
}

/// Whether an ask with a length takes the window of a root view's 4 MiB
/// cell instead of making one of its own on the finer grid
/// (`VICTORY_WINDOW_ROOT_CELLS=1`; off by default).
///
/// A root view (`draw.rs` `root_srv_table`, a mesh stream bound as a
/// one-view table) asks without a length and takes its whole 4 MiB cell;
/// slots' and draws' asks inside that cell take windows of 256 KiB, each
/// another copy of the same memory. x250: 4,762 MB of windows over 3,525 MB
/// of title memory, the root views' cells 3,232 MB of them. On the 4 MiB
/// grid for all (x252) the second copies went from 1,237 to 444 MB, but
/// whole cells were made where no root view reads, and the windows' bytes
/// stayed as they were. With this, only the cells root views have had a
/// window in are taken whole.
///
/// shortcut: a window made inside such a cell before its root view came
/// stays, as [`dedup`]'s do (the slots that show it are not made again);
/// so does the memory below a root view's address in its cell, which no
/// one reads.
fn root_cells() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_ROOT_CELLS").is_some_and(|v| v == "1"))
}

/// The 4 MiB cells root views have had a window made in, by their first
/// byte ([`root_cells`]). Taken only under the windows' lock for writing.
static ROOT_CELLS: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());

fn in_root_cell(cell: u64) -> bool {
    ROOT_CELLS.lock().unwrap_or_else(|e| e.into_inner()).contains(&cell)
}

fn root_cell_seen(cell: u64) {
    ROOT_CELLS.lock().unwrap_or_else(|e| e.into_inner()).insert(cell);
}

/// Since the start, with [`root_cells`]: asks with a length that took a
/// root view's cell window there already, asks that made one, and the
/// bytes of the windows they made.
static ROOT_CELL_ASKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For the memory line: the cells known as root views' ([`root_cells`]),
/// and [`ROOT_CELL_ASKS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn root_cell_counts() -> [u64; 4] {
    [
        ROOT_CELLS.lock().unwrap_or_else(|e| e.into_inner()).len() as u64,
        ROOT_CELL_ASKS[0].load(Ordering::Relaxed),
        ROOT_CELL_ASKS[1].load(Ordering::Relaxed),
        ROOT_CELL_ASKS[2].load(Ordering::Relaxed),
    ]
}

/// The window an ask named `asked` takes instead of its own
/// ([`root_cells`]): its 4 MiB cell from `cell`, if the ask is cut finer and
/// lies wholly in the cell and a root view has had a window there (`known`,
/// asked last); `None` if `off`.
fn promote(off: bool, asked: (u64, u64), cell: u64, known: impl FnOnce() -> bool) -> Option<(u64, u64)> {
    let (start, len) = asked;
    if off || len >= WINDOW || start < cell || start + len > cell + WINDOW || !known() {
        return None;
    }
    Some((cell, WINDOW))
}

#[cfg(test)]
mod root_cell_tests {
    use super::{WINDOW, promote};

    /// An ask on the finer grid inside a root view's cell takes the cell;
    /// one in a cell no root view had, one that reaches past its cell, one
    /// already a whole cell, and every ask with the switch off keep their own.
    #[test]
    fn asks_inside_a_root_views_cell_take_the_cell() {
        let cell = 16 * WINDOW;
        let step = 256 << 10;
        let fine = (cell + 3 * step, step);
        assert_eq!(promote(false, fine, cell, || true), Some((cell, WINDOW)));
        assert_eq!(promote(false, fine, cell, || false), None);
        assert_eq!(promote(true, fine, cell, || true), None);
        assert_eq!(promote(false, (cell + WINDOW - step, 2 * step), cell, || true), None);
        assert_eq!(promote(false, (cell, WINDOW), cell, || true), None);
    }
}

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool, at: &'static std::panic::Location<'static>) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    // With diagnostics, the bit of the place that asks without a length, for
    // the memory line ([`unsized_askers`]).
    let by = if cfg!(feature = "diagnostics") && unsized_ask { 1u64 << asker(at) } else { 0 };
    // A draw's ask (`any`) with the strict budget over its cap: a finer grid
    // for a window it makes. Only a draw's: a slot's window is named by the
    // ask alone, and the pass that brings it up to date must find it again.
    // With the memory brake on (`crate::brake`), finer still.
    let braked = any && !unsized_ask && crate::brake::engaged();
    let finer = braked || (any && !unsized_ask && over_cap());
    let grid = if unsized_ask {
        WINDOW
    } else if braked {
        window().min(crate::brake::GRID)
    } else if finer {
        window().min(STRICT_GRID)
    } else {
        window()
    };
    let named = window_of(address, end, grid);
    let any_fine = any && (fine() || finer) && !unsized_ask;
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
            // (Read first, as above: set once for each place.)
            if by != 0 && shadow.unsized_by.load(Ordering::Relaxed) & by == 0 {
                shadow.unsized_by.fetch_or(by, Ordering::Relaxed);
            }
        }
    };
    // The window is there already (nearly always): readers share the lock.
    if !(unsized_ask && tails()) && !any_fine {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // (`VICTORY_SECTIONS_V2=1`: one to be replaced by a buffer in its
        // section's heap is replaced under the lock for writing, below.)
        if let Some(shadow) = map.get(&named)
            && !wants_place(shadow)
        {
            note(shadow);
            return Some(shadow.clone());
        }
        if let Some(shadow) = cut_holder(&map, named, address, end, unsized_ask) {
            note(&shadow);
            return Some(shadow);
        }
    }
    // A tail that is there already (nearly always, as the windows above):
    // found under the shared lock too, by the same choice as under the lock
    // for writing below, which is taken only when no tail holds the ask yet
    // or the one there is to be placed. Before, every ask without a length
    // (each root view of each draw, from all the translating threads at
    // once) came through the lock for writing, one after the other; the
    // windows' answers are not remembered by a thread ([`FOUND`] holds
    // buffers' only).
    if unsized_ask && tails() {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let there = map.range((cell, 0)..=(address, u64::MAX)).filter(|(key, s)| **key == s.span()).map(|(key, _)| *key);
        if let Some(key) = longest_tail(there, address, end)
            && let Some(shadow) = map.get(&key)
            && !wants_place(shadow)
        {
            note(shadow);
            return Some(shadow.clone());
        }
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    let (start, len) = if unsized_ask && tails() {
        // (Windows by their own range: a name [`dedup`] gave a longer one
        // would hand a root view more than its tail.)
        let there = map.range((cell, 0)..=(address, u64::MAX)).filter(|(key, s)| **key == s.span()).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any_fine {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    if let Some(shadow) = map.get(&(start, len)) {
        if wants_place(shadow)
            && let Some(placed) = replace_window(&mut map, (start, len))
        {
            note(&placed);
            return Some(placed);
        }
        let shadow = map.get(&(start, len))?;
        note(shadow);
        return Some(shadow.clone());
    }
    if let Some(shadow) = cut_holder(&map, (start, len), address, end, unsized_ask) {
        note(&shadow);
        return Some(shadow);
    }
    // `VICTORY_WINDOW_DEDUP=1`: a window there already that holds what the
    // ask needs, rather than one more copy of the same memory ([`dedup`]).
    // Not under the name of a whole 4 MiB cell, which an ask without a
    // length (a root view) is named by too: it reads on to its window's
    // end, and would read past the cell.
    let cell_name = len == WINDOW && start % WINDOW == 0;
    if dedup() && !unsized_ask && (any || !cell_name) {
        // A slot's ask: all of the window it is named by, which then stands
        // under that name too; a draw's: its range.
        let (from, to) = if any { (address, end) } else { (start, start + len) };
        if let Some(shadow) = holding(&map, from, to) {
            note(&shadow);
            if !any {
                map.insert((start, len), shadow.clone());
            }
            DEDUP[usize::from(any) * 2].fetch_add(1, Ordering::Relaxed);
            DEDUP[usize::from(any) * 2 + 1].fetch_add(len, Ordering::Relaxed);
            return Some(shadow);
        }
    }
    // `VICTORY_WINDOW_ROOT_CELLS=1` ([`root_cells`]): an ask with a length
    // that would make a window of its own on the finer grid, in a 4 MiB cell
    // a root view has had a window in, takes the cell's window instead, made
    // as the root view's is; its name then stands for that window, as a
    // name [`dedup`] gives does. A root view and the asks inside its cell
    // share one copy where each made its own.
    let asked = (start, len);
    let promoted = promote(unsized_ask || any_fine || tails() || !root_cells(), asked, cell, || in_root_cell(cell));
    let (start, len) = promoted.unwrap_or(asked);
    // The asks' name too, for a slot's ask (a draw's is named by nothing).
    let also = promoted.filter(|_| !any).map(|_| asked);
    if promoted.is_some()
        && let Some(shadow) = map.get(&(start, len)).cloned()
    {
        note(&shadow);
        if let Some(name) = also {
            map.insert(name, shadow.clone());
        }
        ROOT_CELL_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Some(shadow);
    }
    if promoted.is_some() {
        ROOT_CELL_ASKS[1].fetch_add(1, Ordering::Relaxed);
        ROOT_CELL_ASKS[2].fetch_add(len, Ordering::Relaxed);
    }
    if unsized_ask && root_cells() {
        root_cell_seen(cell);
    }
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    // With `VICTORY_ARRANGE_ALL=1` a window of view memory with a hole is
    // cut before it if the ask lies there (`crate::inplace::place_window`),
    // and stands under its own range ([`cut_holder`] finds it). Not for an
    // ask without a length, nor one that takes a root view's cell: it reads
    // on to its window's end.
    let need = if unsized_ask || promoted.is_some() { len } else { end.saturating_sub(start) };
    // `VICTORY_WINDOW_OUTSIDE=1` ([`window_outside`]): the window is made
    // with the table let go, by one thread a cell at a time. Another thread
    // that comes to make one in the same cell waits for that one and decides
    // again, as it would have behind the lock; asks for windows that are
    // there go on meanwhile.
    if window_outside() {
        let theirs = {
            let mut making = MAKING_WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
            let theirs = making.iter().find(|(c, _)| *c == cell).map(|(_, m)| m.clone());
            if theirs.is_none() {
                making.push((cell, Arc::new(Making::default())));
            }
            theirs
        };
        drop(map);
        if let Some(theirs) = theirs {
            let began = std::time::Instant::now();
            theirs.wait();
            WINDOW_STATS[4].fetch_add(1, Ordering::Relaxed);
            WINDOW_STATS[5].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            return loose(address, end, unsized_ask, any, at);
        }
        // (Out of the makers' table and its waiters woken however this ends,
        // and after the table of windows is let go.)
        let _made = MadeWindow(cell);
        let (shadow, held) = make_window(start, len, need, true)?;
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // One under its name meanwhile (made under the lock while the switch
        // changed, or named so by another cell's window): that one stands.
        if let Some(there) = map.get(&(start, held)).cloned() {
            note(&there);
            return Some(there);
        }
        note(&shadow);
        map.insert((start, held), shadow.clone());
        if let Some(name) = also {
            map.insert(name, shadow.clone());
        }
        return Some(shadow);
    }
    let (shadow, held) = make_window(start, len, need, false)?;
    note(&shadow);
    map.insert((start, held), shadow.clone());
    if let Some(name) = also {
        map.insert(name, shadow.clone());
    }
    Some(shadow)
}

/// Whether a window's copy is made outside the table's lock
/// (`VICTORY_WINDOW_OUTSIDE=1`; off by default; A/B-able by that name), as
/// [`lookup_outside`] does for title buffers.
///
/// Why: [`loose`] made a window with [`LOOSE`] held for writing. On tiles
/// (`VICTORY_SPARSE_WINDOWS=1`) that reserves a buffer
/// (`crate::sparse::reserve`, `CreateReservedResource`), in place it opens
/// the title's memory. In x321's profile the table was held that way for
/// about 1.2 s of a minute, and every ask about a window stood at the lock
/// meanwhile (4.2% of the translating threads' time; 0.27 s in one second).
fn window_outside() -> bool {
    // (A test's thread that makes its own windows is on.)
    #[cfg(test)]
    if TEST_WINDOWS.with(|t| t.borrow().is_some()) {
        return true;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_WINDOW_OUTSIDE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_OUTSIDE").is_some_and(|v| v == "1"))
}

/// The 4 MiB cells a window is being made in ([`window_outside`]). Taken
/// with [`LOOSE`] held for writing, briefly, or alone; [`LOOSE`] is never
/// taken with this held.
static MAKING_WINDOWS: Mutex<Vec<(u64, Arc<Making>)>> = Mutex::new(Vec::new());

/// What makes a test's windows (start, bytes): there is no host to make
/// them.
#[cfg(test)]
type TestWindows = Box<dyn Fn(u64, u64) -> Option<(Arc<Shadow>, u64)>>;

#[cfg(test)]
thread_local! {
    /// For tests: this thread's windows are made outside the lock
    /// ([`window_outside`]), by this.
    static TEST_WINDOWS: std::cell::RefCell<Option<TestWindows>> = const { std::cell::RefCell::new(None) };
}

/// Takes a cell out of [`MAKING_WINDOWS`] and wakes who waits for its
/// window, however the making ends.
struct MadeWindow(u64);

impl Drop for MadeWindow {
    fn drop(&mut self) {
        let mut making = MAKING_WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = making.iter().position(|(cell, _)| *cell == self.0) else {
            return;
        };
        let (_, mine) = making.swap_remove(at);
        drop(making);
        *mine.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        mine.moved.notify_all();
    }
}

/// Windows' copies made since the start ([`make_window`]): under the table's
/// lock, how many and the microseconds they took; outside it
/// ([`window_outside`]), the same; asks that waited for a window being made
/// in their cell, and the microseconds they waited.
static WINDOW_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// [`make_window_now`], timed. One that takes long is said, with the sums:
/// under the lock it is a stall of every thread that asks about a window.
fn make_window(start: u64, len: u64, need: u64, outside: bool) -> Option<(Arc<Shadow>, u64)> {
    let began = std::time::Instant::now();
    let made = make_window_now(start, len, need);
    let us = began.elapsed().as_micros() as u64;
    let place = if outside { 2 } else { 0 };
    WINDOW_STATS[place].fetch_add(1, Ordering::Relaxed);
    WINDOW_STATS[place + 1].fetch_add(us, Ordering::Relaxed);
    if us >= 2_000 {
        let n: [u64; 6] = std::array::from_fn(|i| WINDOW_STATS[i].load(Ordering::Relaxed));
        tracing::info!(
            "a window's copy took {:.1} ms to make {} the table's lock (VICTORY_WINDOW_OUTSIDE): {start:#x}+{len:#x}{}; since the start {} made under it in {:.0} ms, {} outside it in {:.0} ms, {} asks waited {:.0} ms for a window being made",
            us as f64 / 1e3,
            if outside { "outside" } else { "under" },
            if made.is_some() { "" } else { " (none could be made)" },
            n[0],
            n[1] as f64 / 1e3,
            n[2],
            n[3] as f64 / 1e3,
            n[4],
            n[5] as f64 / 1e3,
        );
    }
    made
}

/// The copy of a window of title memory `[start, start + len)`, made now,
/// and the bytes it holds (fewer than `len` for one placed before a hole;
/// `need` is how much of it the ask reads): in place where the memory can be
/// opened, else mapped on the card, on tiles, or a host buffer (with a card's
/// side where there is room).
fn make_window_now(start: u64, len: u64, need: u64) -> Option<(Arc<Shadow>, u64)> {
    #[cfg(test)]
    if let Some(made) = TEST_WINDOWS.with(|t| t.borrow().as_ref().map(|make| make(start, len))) {
        return made;
    }
    let placed = crate::port::place_for(start, len, true).map(|p| (p, len)).or_else(|| crate::inplace::place_window(start, len, need));
    if let Some((placed, held)) = placed {
        return Some((Arc::new(Shadow::placed(placed, start, held, true)), held));
    }
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        return Some((Arc::new(shadow), len));
    }
    // On tiled memory (`VICTORY_SPARSE_WINDOWS=1`, `crate::sparse`): a
    // reserved buffer whose 64 KiB slots take memory only where something
    // is copied or written. (Ahead of the card's side, which it has none of.)
    if let Some(shadow) = Shadow::sparse(start, len) {
        crate::host::name(&shadow.buffer, || format!("title memory {start:#x}+{len:#x} on tiles"));
        return Some((Arc::new(shadow), len));
    }
    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card) = match window_card_for(len) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                size: len,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&shadow));
    }
    Some((shadow, len))
}

#[cfg(test)]
mod window_outside_tests {
    use super::{Arc, LOOSE, MAKING_WINDOWS, Shadow, TEST_WINDOWS, loose};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    /// A copy with no host buffer behind it, of `[start, start + len)`.
    fn copy(start: u64, len: u64) -> Arc<Shadow> {
        let bytes: &'static mut [u8] = Box::leak(vec![0u8; len as usize].into_boxed_slice());
        Shadow::unbacked(start, bytes.as_mut_ptr(), len, false)
    }

    fn here() -> &'static std::panic::Location<'static> {
        std::panic::Location::caller()
    }

    /// This thread's windows are made by `make` from here on, outside the
    /// lock.
    fn makes(make: impl Fn(u64, u64) -> Option<(Arc<Shadow>, u64)> + 'static) {
        TEST_WINDOWS.with(|t| *t.borrow_mut() = Some(Box::new(make)));
    }

    /// Whether a window is being made in this cell.
    fn making(cell: u64) -> bool {
        MAKING_WINDOWS.lock().unwrap().iter().any(|(c, _)| *c == cell)
    }

    #[test]
    fn a_window_made_outside_the_lock_is_put_in_and_found_again() {
        static MADE: AtomicU32 = AtomicU32::new(0);
        let cell = 0x72_0000_0000_u64;
        makes(|start, len| {
            MADE.fetch_add(1, Ordering::Relaxed);
            Some((copy(start, len), len))
        });
        let first = loose(cell + 0x100, cell + 0x200, false, false, here()).expect("made");
        let (start, len) = first.span();
        assert!(start <= cell + 0x100 && start + len >= cell + 0x200);
        // In the table under its name: found again, and not made twice.
        assert!(LOOSE.read().unwrap().get(&(start, len)).is_some_and(|there| Arc::ptr_eq(there, &first)));
        let again = loose(cell + 0x100, cell + 0x200, false, false, here()).expect("found");
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(MADE.load(Ordering::Relaxed), 1);
        assert!(!making(cell));
    }

    #[test]
    fn windows_there_are_found_while_one_is_made_and_its_cell_is_waited_for() {
        static MADE: AtomicU32 = AtomicU32::new(0);
        let (slow, quick) = (0x73_0000_0000_u64, 0x73_4000_0000_u64);
        makes(|start, len| Some((copy(start, len), len)));
        let ready = loose(quick + 8, quick + 16, false, false, here()).expect("made");
        let (began_tx, began_rx) = mpsc::channel::<()>();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        std::thread::scope(|scope| {
            // The first makes a window in the slow cell; its making stands
            // until told to go on.
            let first = scope.spawn(move || {
                makes(move |start, len| {
                    MADE.fetch_add(1, Ordering::Relaxed);
                    began_tx.send(()).unwrap();
                    go_rx.recv().unwrap();
                    Some((copy(start, len), len))
                });
                loose(slow + 8, slow + 16, false, false, here())
            });
            began_rx.recv_timeout(Duration::from_secs(10)).expect("the making began");
            // Meanwhile the table is free: a window that is there is found.
            // (On a thread of its own, so that a table held fails the test
            // and does not hang it.)
            let (found_tx, found_rx) = mpsc::channel();
            scope.spawn(move || {
                makes(|_, _| panic!("it is there already"));
                found_tx.send(loose(quick + 8, quick + 16, false, false, here())).unwrap();
            });
            let found = found_rx.recv_timeout(Duration::from_secs(10)).expect("the table is not held while a window is made");
            assert!(Arc::ptr_eq(&ready, &found.expect("there")));
            assert!(making(slow));
            // A second ask in the slow cell waits for the first's window and
            // makes none.
            let second = scope.spawn(move || {
                makes(|_, _| {
                    MADE.fetch_add(1, Ordering::Relaxed);
                    None
                });
                loose(slow + 64, slow + 72, false, false, here())
            });
            std::thread::sleep(Duration::from_millis(50));
            assert!(!second.is_finished());
            go_tx.send(()).unwrap();
            let (a, b) = (first.join().unwrap().expect("made"), second.join().unwrap().expect("waited for"));
            assert!(Arc::ptr_eq(&a, &b));
        });
        assert_eq!(MADE.load(Ordering::Relaxed), 1);
        assert!(!making(slow));
    }

    #[test]
    fn a_window_that_cannot_be_made_is_asked_for_again() {
        let cell = 0x74_0000_0000_u64;
        // (No host: nothing is made, the ask gets none, as before.)
        makes(|_, _| None);
        assert!(loose(cell, cell + 8, false, false, here()).is_none());
        assert!(!making(cell));
        // The next ask tries again.
        makes(|start, len| Some((copy(start, len), len)));
        assert!(loose(cell, cell + 8, false, false, here()).is_some());
        assert!(!making(cell));
    }
}

/// With `VICTORY_SECTIONS_V2=1`, since the start: copies of windows let go
/// for a buffer in an open section heap, their bytes; copies of title
/// buffers, their bytes; parts of our view, their bytes.
static V2_DROPPED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `VICTORY_INPLACE_BIG=1`: big title buffers are tried in place too
/// ([`lookup`]).
fn big_in_place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INPLACE_BIG").is_some_and(|v| v == "1"))
}

/// Whether `s`, marked to be placed in its section's open heap
/// ([`sections_v2_pass`]), is worth trying to replace now ([`replaceable`]
/// says whether it may): once a frame, and a copy only if no descriptor
/// slot holds its buffer.
fn wants_place(s: &Arc<Shadow>) -> bool {
    if !s.to_place.load(Ordering::Relaxed) {
        return false;
    }
    let frame = crate::host::moment() >> 32;
    s.tried.load(Ordering::Relaxed) != frame && (s.place.is_some() || crate::host::references(&s.buffer) == 1)
}

/// Whether `s` may be replaced by a buffer over the same title memory in
/// its section's heap: a part of our view always (the same bytes, any
/// holder may keep it); a copy if no descriptor slot views its buffer (a
/// slot would keep showing a copy nothing brings up to date), shaders were
/// never declared to write it (nothing of theirs is still to be copied
/// back to the title's memory) and nothing lands in it. Lists that bound
/// the copy keep it, and bring it up to date when they are submitted, as
/// before.
fn replaceable(s: &Shadow) -> bool {
    if s.place.is_some() {
        return true;
    }
    !s.written.load(Ordering::Relaxed) && (s.card.is_none() || s.window || big_in_place()) && crate::host::references(&s.buffer) == 1 && s.quiet()
}

/// Counts what [`replace_window`] or [`sections_v2_pass`] let go for a
/// buffer in a section's heap.
fn count_replaced(old: &Shadow) {
    let at = if old.place.is_some() {
        4
    } else if old.window {
        0
    } else {
        2
    };
    V2_DROPPED[at].fetch_add(1, Ordering::Relaxed);
    V2_DROPPED[at + 1].fetch_add(old.len, Ordering::Relaxed);
}

/// With `VICTORY_SECTIONS_V2=1`: the window under `key` replaced by a buffer
/// in its section's open heap, under every name it stands under, if it may
/// be ([`replaceable`]); the old one goes when the lists that hold it are
/// done with it.
fn replace_window(map: &mut BTreeMap<(u64, u64), Arc<Shadow>>, key: (u64, u64)) -> Option<Arc<Shadow>> {
    let old = map.get(&key)?.clone();
    old.tried.store(crate::host::moment() >> 32, Ordering::Relaxed);
    if !replaceable(&old) {
        return None;
    }
    let (start, len) = old.span();
    let Some(placed) = crate::inplace::place_in_open(start, len, true) else {
        // (No longer one run of an open section: it stays as it is.)
        old.to_place.store(false, Ordering::Relaxed);
        return None;
    };
    let new = Arc::new(Shadow::placed(placed, start, len, true));
    let keys: Vec<(u64, u64)> = if dedup() {
        map.iter().filter(|(_, s)| Arc::ptr_eq(s, &old)).map(|(k, _)| *k).collect()
    } else {
        vec![key]
    };
    for k in keys {
        map.insert(k, new.clone());
    }
    count_replaced(&old);
    crate::host::retire(old);
    Some(new)
}

/// Of a section, what [`sections_v2_pass`] found there: its bytes; bytes of
/// copies that could go for a buffer in its heap; bytes of parts of our
/// view; bytes of copies a slot holds (or shaders write), which stay; bytes
/// refreshed since the last pass.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Demand {
    bytes: u64,
    copies: u64,
    parts: u64,
    held: u64,
    hot: u64,
}

/// The sections worth opening, the hottest first: those not open whose
/// copies that could go and parts are worth at least their bytes.
fn worth_opening(demand: &std::collections::HashMap<usize, Demand>, open: &std::collections::HashSet<usize>) -> Vec<(usize, Demand)> {
    let mut wait: Vec<(usize, Demand)> =
        demand.iter().filter(|(s, d)| !open.contains(s) && d.copies + d.parts >= d.bytes).map(|(s, d)| (*s, *d)).collect();
    wait.sort_by_key(|&(s, d)| (std::cmp::Reverse(d.hot), std::cmp::Reverse(d.copies + d.parts), s));
    wait
}

/// With `VICTORY_SECTIONS_V2=1` (`crate::inplace::v2`), once a second from
/// the sweep: sums by section the copies that are one run of it and the
/// parts of our view placed there; opens (at most two a pass) the sections
/// where those are worth the section's bytes, the hottest first, if
/// `crate::inplace::open_section_v2` admits them; marks what lies in an
/// open section's run, and replaces what may be replaced now (windows are
/// also replaced when next asked for, [`loose`]). Says once a second what
/// is open, what went for it and the net change.
pub(crate) fn sections_v2_pass() {
    if !crate::inplace::v2() || crate::inplace::level() < 3 {
        return;
    }
    let heaps = crate::inplace::section_heaps_now();
    let heap_raws: std::collections::HashSet<usize> = heaps.iter().map(|h| h.1).collect();
    let mut open: std::collections::HashSet<usize> = heaps.iter().map(|h| h.0).collect();
    // Each copy once (a window may stand under several names).
    let mut all: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut seen = std::collections::HashSet::new();
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        all.extend(loose.values().filter(|s| seen.insert(Arc::as_ptr(s) as usize)).cloned());
        drop(loose);
        let map = buffers_read();
        all.extend(map.values().filter_map(|e| e.shadow.as_ref()).filter(|s| seen.insert(Arc::as_ptr(s) as usize)).cloned());
    }
    let mut demand: std::collections::HashMap<usize, Demand> = std::collections::HashMap::new();
    let mut sections: Vec<Option<usize>> = Vec::with_capacity(all.len());
    for s in &all {
        let hot = s.refreshed.swap(0, Ordering::Relaxed);
        let in_heap = s.place.as_ref().is_some_and(|(heap, _)| heap_raws.contains(&(windows::core::Interface::as_raw(heap) as usize)));
        let (start, len) = s.span();
        let run = if in_heap { None } else { crate::inplace::openable_run(start, len) };
        sections.push(run.map(|r| r.0));
        let Some((section, bytes)) = run else {
            continue;
        };
        let d = demand.entry(section).or_insert(Demand { bytes, ..Demand::default() });
        d.hot += hot;
        if s.place.is_some() {
            d.parts += len;
        } else if !s.written.load(Ordering::Relaxed) && (s.card.is_none() || s.window || big_in_place()) && crate::host::references(&s.buffer) == 1 {
            d.copies += len;
        } else {
            d.held += len;
        }
    }
    let mut opened = 0u64;
    let wait = worth_opening(&demand, &open);
    for &(section, d) in wait.iter().take(2) {
        match crate::inplace::open_section_v2(section, d.bytes) {
            Ok(()) => {
                open.insert(section);
                opened += d.bytes;
                tracing::info!(
                    section = format_args!("{section:#x}"),
                    "section opened for {} MB of copies that may go and {} MB of parts ({} MB of copies held by slots or written stay), {} MB refreshed in the last second",
                    d.copies >> 20,
                    d.parts >> 20,
                    d.held >> 20,
                    d.hot >> 20
                );
            }
            // (Nothing more fits now; the host refusing one may not refuse the next.)
            Err(crate::inplace::Admission::Host) => {}
            Err(_) => break,
        }
    }
    for (s, section) in all.iter().zip(&sections) {
        if section.is_some_and(|x| open.contains(&x)) && !s.to_place.load(Ordering::Relaxed) {
            s.to_place.store(true, Ordering::Relaxed);
        }
    }
    // (Not held while the tables are changed: a copy counted as held by
    // something else would not go.)
    drop(all);
    let before: [u64; 6] = std::array::from_fn(|i| V2_DROPPED[i].load(Ordering::Relaxed));
    if !open.is_empty() {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map.iter().filter(|(_, s)| s.to_place.load(Ordering::Relaxed)).map(|(k, _)| *k).collect();
        for key in keys {
            if map.get(&key).is_some_and(|s| s.to_place.load(Ordering::Relaxed)) {
                let _ = replace_window(&mut map, key);
            }
        }
        drop(map);
        let mut gone: Vec<Arc<Shadow>> = Vec::new();
        let mut map = buffers();
        for entry in map.values_mut() {
            let Some(old) = entry.shadow.as_ref().filter(|s| s.to_place.load(Ordering::Relaxed)) else {
                continue;
            };
            if !replaceable(old) {
                continue;
            }
            let (start, len) = old.span();
            let Some(placed) = crate::inplace::place_in_open(start, len, false) else {
                old.to_place.store(false, Ordering::Relaxed);
                continue;
            };
            let new = Arc::new(Shadow::placed(placed, start, len, false));
            if let Some(old) = entry.shadow.replace(new) {
                count_replaced(&old);
                gone.push(old);
            }
        }
        drop(map);
        for old in gone {
            crate::host::retire(old);
        }
    }
    say_v2(&demand, &open, opened, &before);
}

/// The line of [`sections_v2_pass`], once a second.
fn say_v2(demand: &std::collections::HashMap<usize, Demand>, open: &std::collections::HashSet<usize>, opened: u64, before: &[u64; 6]) {
    let now: [u64; 6] = std::array::from_fn(|i| V2_DROPPED[i].load(Ordering::Relaxed));
    let open_bytes = crate::inplace::sections_open_bytes();
    let stats: [u64; 7] = std::array::from_fn(|i| crate::inplace::V2_STATS[i].load(Ordering::Relaxed));
    let copies = now[1] + now[3];
    let parts = now[5];
    // Net: what went (copies and parts) less what is open.
    let net = (copies + parts) as i64 - open_bytes as i64;
    let waiting = worth_opening(demand, open);
    let best = demand.iter().filter(|(s, _)| !open.contains(s)).map(|(_, d)| d.copies + d.parts).max().unwrap_or(0);
    let mb = |b: u64| b >> 20;
    tracing::info!(
        "title memory by section, v2 (VICTORY_SECTIONS_V2): {} sections open {} MB ({} MB opened this second, {} since the start); \
         let go for them since the start: {} copies of windows {} MB, {} copies of title buffers {} MB, {} parts of our view {} MB \
         (this second: {} copies {} MB, {} parts {} MB); net change {}{} MB (what went less what is open); {} asks placed in open heaps; {} sections worth opening wait \
         (the most there of any not open: {} MB); refused: {} over VICTORY_SECTIONS_MB, {} over the card's budget, {} for the PC's free memory, {} by the host; \
         the PC has {} MB free",
        open.len(),
        mb(open_bytes),
        mb(opened),
        mb(stats[1]),
        now[0],
        mb(now[1]),
        now[2],
        mb(now[3]),
        now[4],
        mb(now[5]),
        (now[0] - before[0]) + (now[2] - before[2]),
        mb((now[1] - before[1]) + (now[3] - before[3])),
        now[4] - before[4],
        mb(now[5] - before[5]),
        if net >= 0 { "-" } else { "+" },
        net.unsigned_abs() >> 20,
        stats[6],
        waiting.len(),
        mb(best),
        stats[2],
        stats[3],
        stats[4],
        stats[5],
        crate::host::available_physical_ram().unwrap_or(0) >> 20,
    );
}

/// A window in place that a window `named` (start, bytes) was cut to before
/// a hole (`crate::inplace::place_window`, `VICTORY_ARRANGE_ALL=1`): same
/// start, fewer bytes, and holding the ask `[address, end)`. Never for an
/// ask without a length.
fn cut_holder(map: &BTreeMap<(u64, u64), Arc<Shadow>>, named: (u64, u64), address: u64, end: u64, unsized_ask: bool) -> Option<Arc<Shadow>> {
    if unsized_ask || !crate::inplace::sections_on() {
        return None;
    }
    map.range((named.0, 0)..(named.0, named.1))
        .rev()
        .find(|(key, shadow)| shadow.in_place() && key.0 <= address && key.0 + key.1 >= end)
        .map(|(_, shadow)| shadow.clone())
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || *used + LATELY > now
        });
    }
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert((address, len), (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, cover, default_card_limits_mb, grid, holder, longest_tail, resolve_card_limits,
        tail_of, window_of, window_victims, window_victims_strict,
    };

    #[test]
    fn strict_window_budget_counts_every_window() {
        const M: u64 = 1 << 20;
        // 100 MiB of windows, of which only 30 MiB could go (oldest first:
        // 10 and 20 MiB). A 90 MiB cap takes the oldest alone, though what
        // could go is well under the cap: slots' windows count.
        let entries = [(10 * M, 1usize), (20 * M, 2)];
        assert_eq!(window_victims_strict(100 * M, &entries, 90 * M), vec![0]);
        // A cap under what may stay takes all that may go, and no more.
        assert_eq!(window_victims_strict(100 * M, &entries, 50 * M), vec![0, 1]);
        // Under the cap nothing goes.
        assert!(window_victims_strict(100 * M, &entries, 100 * M).is_empty());
        // One copy under two keys is taken once.
        let twice = [(10 * M, 1usize), (10 * M, 1), (20 * M, 2)];
        assert_eq!(window_victims_strict(100 * M, &twice, 75 * M), vec![0, 2]);
    }

    #[test]
    fn window_budget_evicts_oldest_only_until_it_fits() {
        const M: u64 = 1 << 20;
        // Oldest first: 10, 20 and 30 MiB. Keeping 50 MiB must free only the
        // oldest copy (60 MiB left before, 50 MiB after).
        let entries = [(1u64, 10 * M, 1usize), (2, 20 * M, 2), (3, 30 * M, 3)];
        assert_eq!(window_victims(&entries, 50 * M), vec![0]);
        // A tighter cap takes the newest as well.
        assert_eq!(window_victims(&entries, 20 * M), vec![0, 1, 2]);
    }

    #[test]
    fn window_budget_counts_one_copy_under_several_keys_once() {
        const M: u64 = 1 << 20;
        // The first two entries are one copy; 50 MiB is live, not 80.
        // Without dedupe both would be picked to reach a 40 MiB cap.
        let entries = [(1u64, 30 * M, 7usize), (2, 30 * M, 7), (3, 20 * M, 8)];
        assert_eq!(window_victims(&entries, 40 * M), vec![0]);
    }

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure) and <= 12 GiB keep the 12 GB baseline.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(11 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod sections_v2_tests {
    use super::{Demand, worth_opening};

    /// `VICTORY_SECTIONS_V2`: a section is worth opening only where the
    /// copies that may go and the parts there are worth all of it (x205
    /// opened 64 MB sections for a few small windows); the hottest first.
    #[test]
    fn a_section_is_opened_only_for_copies_worth_it() {
        const MB: u64 = 1 << 20;
        let mut demand = std::collections::HashMap::new();
        // Small windows in a big section: not worth it.
        demand.insert(1, Demand { bytes: 256 * MB, copies: 8 * MB, parts: 2 * MB, held: 0, hot: 900 * MB });
        // Copies held by slots do not count.
        demand.insert(2, Demand { bytes: 64 * MB, copies: 10 * MB, parts: 0, held: 200 * MB, hot: 50 * MB });
        // Worth it, the cooler.
        demand.insert(3, Demand { bytes: 64 * MB, copies: 60 * MB, parts: 4 * MB, held: 0, hot: 1 * MB });
        // Worth it, the hotter.
        demand.insert(4, Demand { bytes: 185 * MB, copies: 190 * MB, parts: 0, held: 0, hot: 40 * MB });
        // Worth it but open already.
        demand.insert(5, Demand { bytes: 64 * MB, copies: 64 * MB, parts: 0, held: 0, hot: 99 * MB });
        let open = std::collections::HashSet::from([5]);
        let order: Vec<usize> = worth_opening(&demand, &open).into_iter().map(|(s, _)| s).collect();
        assert_eq!(order, [4, 3]);
    }
}

/// Windows on tiled memory (`crate::sparse`), on the software adapter.
#[cfg(test)]
mod sparse_tests {
    use super::*;

    const TILE: usize = crate::sparse::TILE;

    /// A window on tiled memory over title memory of the test's own, six
    /// slots of which two hold bytes: copied whole, only those two get a
    /// tile; the CPU reads the window back as title memory is, across
    /// slots, and so does the card; a range declared written gets tiles
    /// under all of it; what changes there goes back to title memory, and
    /// only that.
    #[test]
    fn a_window_on_tiles_takes_memory_only_where_bytes_are() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::sparse::tests::warp() else {
            eprintln!("no software adapter with tiled resources: not tried");
            return;
        };
        crate::sparse::test_device(&device);
        let queue = crate::sparse::tests::queue(&device);
        let len = 6 * TILE;
        // SAFETY: an allocation of the test's own, on a 64 KiB line as
        // every allocation is.
        let title = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!title.is_null());
        // SAFETY: the allocation, `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(title, len) };
        bytes[TILE..2 * TILE].iter_mut().enumerate().for_each(|(i, b)| *b = (i * 13 + 1) as u8);
        bytes[5 * TILE - 100..5 * TILE].fill(0x77);
        let start = title as usize;
        let shadow = Shadow::tiled(start as u64, len as u64).expect("a window on tiles");
        let held = crate::sparse::counts()[0];
        shadow.copy(start, start + len);
        assert_eq!(crate::sparse::counts()[0] - held, 2, "tiles for the two slots with bytes, and no more");
        let tiled: Vec<bool> = (0..6).map(|s| shadow.has_tile(s * TILE)).collect();
        assert_eq!(tiled, [false, true, false, false, true, false]);
        // The CPU's side, read across slots.
        let mut back = vec![0u8; len - 100];
        // SAFETY: `back` holds `len - 100` bytes.
        unsafe { shadow.read_out(50, back.as_mut_ptr(), len - 100) };
        assert!(back == bytes[50..len - 50], "the CPU reads the window as title memory is");
        // The card's side, once the mappings are made.
        crate::sparse::flush(&queue);
        let seen = crate::sparse::tests::read_back(&device, &queue, &shadow.buffer, len as u64);
        assert!(seen == *bytes, "the card reads the window as title memory is");
        // A range shaders are declared to write: tiles under all of it, and
        // its snapshot (taken with the submission's others).
        let (from, n) = (start + 2 * TILE - 8, TILE + 16);
        shadow.writing(from, n);
        take_snapshots();
        let tiled: Vec<bool> = (0..6).map(|s| shadow.has_tile(s * TILE)).collect();
        assert_eq!(tiled, [false, true, true, true, true, false], "tiles under the declared range");
        // What a shader writes there (the CPU puts it where the card would)
        // goes back to title memory, and nothing else does.
        let (at, _) = shadow.cpu_write(2 * TILE + 100);
        // SAFETY: inside the slot's tile.
        unsafe { at.write(0x5a) };
        let put = shadow.copy_back(from, n);
        assert!(put >= 1, "the shader's byte is put back");
        assert_eq!(bytes[2 * TILE + 100], 0x5a, "the shader's byte in title memory");
        assert!(bytes[2 * TILE..2 * TILE + 100].iter().all(|&b| b == 0), "and nothing around it");
        assert!(bytes[TILE..2 * TILE].iter().enumerate().all(|(i, &b)| b == (i * 13 + 1) as u8), "the slot before as it was");
        shadow.copy_back_done(&[(from, from + n)]);
        // A view shaders may write through: tiles of its own under all of the
        // window, the slots that had one keeping theirs (and their bytes):
        // slots 0 and 5, which had none, and slot 4, which showed its page's
        // shared tile (`VICTORY_SPARSE_SHARE`).
        let held = crate::sparse::counts()[0];
        shadow.writable();
        assert!((0..6).all(|s| shadow.has_tile(s * TILE)), "a window shaders may write through a view is tiled whole");
        let fresh = if crate::sparse::share_on() { 3 } else { 2 };
        assert_eq!(crate::sparse::counts()[0] - held, fresh, "tiles for the slots that had none of their own, and no more");
        shadow.writable();
        assert_eq!(crate::sparse::counts()[0] - held, fresh, "and once");
        // SAFETY: `back` holds `len - 100` bytes.
        unsafe { shadow.read_out(50, back.as_mut_ptr(), len - 100) };
        assert!(back == bytes[50..len - 50], "the window still reads as title memory is");
        drop(shadow);
        // SAFETY: the test's allocation, nothing of it in use now.
        unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) };
        eprintln!(
            "a window on tiles: 2 of 6 slots tiled by the copy, 4 after the declared write, 6 once a view may write it; \
             CPU, card and copy-back agree"
        );
    }

    /// Two windows on tiled memory over the same title memory in part (pages
    /// 2 and 3 of title memory of the test's own): copied whole, they show
    /// one tile for each of those pages (four tiles for six slots with
    /// bytes), and the card reads each window as title memory is. A range of
    /// the second one shaders are declared to write leaves the shared tile
    /// for one of its own with the same bytes; what the second then holds
    /// there is not what the first shows. The windows go, and so do the
    /// shared tiles once the last showing them has.
    #[test]
    fn windows_over_the_same_memory_share_its_tiles() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::sparse::tests::warp() else {
            eprintln!("no software adapter with tiled resources: not tried");
            return;
        };
        if !crate::sparse::share_on() {
            eprintln!("VICTORY_SPARSE_SHARE=0: not tried");
            return;
        }
        crate::sparse::test_device(&device);
        let queue = crate::sparse::tests::queue(&device);
        let len = 6 * TILE;
        // SAFETY: an allocation of the test's own, on a 64 KiB line.
        let title = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!title.is_null());
        // SAFETY: the allocation, `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(title, len) };
        bytes[TILE..5 * TILE].iter_mut().enumerate().for_each(|(i, b)| *b = (i * 7 + i / 4093 + 1) as u8);
        let start = title as usize;
        // The first over pages 0 to 3, the second over 2 to 5.
        let first = Shadow::tiled(start as u64, 4 * TILE as u64).expect("a window on tiles");
        let second = Shadow::tiled((start + 2 * TILE) as u64, 4 * TILE as u64).expect("a window on tiles");
        let [held, took] = [0, 12].map(|i| crate::sparse::counts()[i]);
        first.copy(start, start + 4 * TILE);
        second.copy(start + 2 * TILE, start + 6 * TILE);
        let [held_now, took_now] = [0, 12].map(|i| crate::sparse::counts()[i]);
        assert_eq!(held_now - held, 4, "pages 1 to 4 have bytes: a tile each, not six");
        assert_eq!(took_now - took, 2, "the second window took the first's tiles of pages 2 and 3");
        crate::sparse::flush(&queue);
        let seen = crate::sparse::tests::read_back(&device, &queue, &first.buffer, 4 * TILE as u64);
        assert!(seen == bytes[..4 * TILE], "the card reads the first window as title memory is");
        let seen = crate::sparse::tests::read_back(&device, &queue, &second.buffer, 4 * TILE as u64);
        assert!(seen == bytes[2 * TILE..], "the card reads the second window as title memory is");
        // Shaders are declared to write the second's part of page 3: a tile
        // of its own there, with the shared one's bytes.
        let left = crate::sparse::counts()[13];
        second.writing(start + 3 * TILE + 100, 64);
        take_snapshots();
        assert_eq!(crate::sparse::counts()[13] - left, 1, "page 3's slot left the shared tile");
        let mut was = vec![0u8; TILE];
        // SAFETY: `was` holds a slot.
        unsafe { second.read_out(TILE, was.as_mut_ptr(), TILE) };
        assert!(was == bytes[3 * TILE..4 * TILE], "with the shared one's bytes");
        // What a shader writes there (the CPU puts it where the card would):
        // in the second's tile, not in what the first shows.
        let (at, _) = second.cpu_write(TILE + 100);
        // SAFETY: inside the slot's own tile.
        unsafe { at.write(0xee) };
        let mut shows = vec![0u8; TILE];
        // SAFETY: `shows` holds a slot.
        unsafe { first.read_out(3 * TILE, shows.as_mut_ptr(), TILE) };
        assert!(shows == bytes[3 * TILE..4 * TILE], "the first still shows title memory there");
        second.copy_back_done(&[(start + 3 * TILE + 100, start + 3 * TILE + 164)]);
        // Windows going: tiles for pages 1, 4 and 5 go with their windows,
        // page 2's with the second (the last to show it), page 3's shared
        // one with the first.
        let shared = crate::sparse::counts()[14];
        drop(first);
        assert_eq!(shared - crate::sparse::counts()[14], 2, "pages 1 and 3: the first was the last to show their shared tiles");
        drop(second);
        assert_eq!(shared - crate::sparse::counts()[14], 4, "and pages 2 and 4 with the second");
        // SAFETY: the test's allocation, nothing of it in use now.
        unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) };
        eprintln!("two windows over the same memory: 4 tiles for 6 slots with bytes, a write left the shared tile, the other window unchanged");
    }

    /// A window that joins its page's shared tile through a copy of part of
    /// the page takes all of the page from title memory: the shared tile may
    /// hold older bytes of another window's copy elsewhere in the page. Here
    /// the first window copies page 0 while it holds one pattern; title
    /// memory then takes another; the second window copies 100 bytes of the
    /// page. Both windows then show all of the page as title memory holds it.
    #[test]
    fn a_slot_joining_a_shared_tile_takes_all_of_its_page() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::sparse::tests::warp() else {
            eprintln!("no software adapter with tiled resources: not tried");
            return;
        };
        if !crate::sparse::share_on() {
            eprintln!("VICTORY_SPARSE_SHARE=0: not tried");
            return;
        }
        crate::sparse::test_device(&device);
        let len = 2 * TILE;
        // SAFETY: an allocation of the test's own, on a 64 KiB line.
        let title = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!title.is_null());
        // SAFETY: the allocation, `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(title, len) };
        let start = title as usize;
        bytes[..TILE].fill(0x11);
        let first = Shadow::tiled(start as u64, len as u64).expect("a window on tiles");
        first.copy(start, start + TILE);
        bytes[..TILE].iter_mut().enumerate().for_each(|(i, b)| *b = (i % 251) as u8 + 1);
        let second = Shadow::tiled(start as u64, len as u64).expect("a window on tiles");
        let took = crate::sparse::counts()[12];
        second.copy(start + 1000, start + 1100);
        assert_eq!(crate::sparse::counts()[12] - took, 1, "the second window took the first's tile of the page");
        let mut seen = vec![0u8; TILE];
        for (window, which) in [(&second, "the second"), (&first, "the first")] {
            // SAFETY: `seen` holds a slot.
            unsafe { window.read_out(0, seen.as_mut_ptr(), TILE) };
            assert!(seen == bytes[..TILE], "{which} window shows all of the page as title memory holds it");
        }
        drop((first, second));
        // SAFETY: the test's allocation, nothing of it in use now.
        unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) };
        eprintln!("a slot joining a shared tile through a part of its page took all of the page from title memory");
    }
}
