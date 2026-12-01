//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// Where the heap's records begin, and the bytes they take.
    #[cfg(windows)]
    pub(crate) fn records(&self) -> Option<(u64, u64)> {
        let step = u64::from(increment(self.desc.kind)?);
        Some((self.start, u64::from(self.desc.count) * step))
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    // Renderer port #2: its record is looked at again with the title's own.
    crate::port_descriptors::mark(handle);
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
///
/// Named in `VICTORY_AB` (diagnostics builds) there are none in the phases
/// it is off in, and those of the value given in the others: one run says
/// what they give. (x313, with 1 ms: 31 of a frame's 54 rounds were such
/// rounds, each with its asking of the write watch, while the thread that
/// sends waited 5 to 7 ms a frame for the rounds asked for.)
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_HEAP_SYNC_EARLY") == Some(false) {
        return None;
    }
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            crate::chain::be(crate::chain::Role::Chain);
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over;
            impl Drop for Over {
                fn drop(&mut self) {
                    SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            loop {
                let mut r = rounds();
                let mut asked = r.0 != r.1;
                let idle = crate::trace::wait("heap sync idle: no round asked", &[], 0, 0, 0);
                while !asked {
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 != r.1;
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.0 != r.1;
                    if over.timed_out() {
                        break;
                    }
                }
                // (If it was asked for, the round about to run: one more
                // than those done, which only this thread counts up.)
                let number = r.1 + 1;
                drop(r);
                drop(idle);
                // `VICTORY_SYNC_WAITS`: a round nobody asked for runs from
                // here to its end.
                EARLY_RUNS.store(!asked, std::sync::atomic::Ordering::Relaxed);
                let _over = asked.then(|| {
                    last = std::time::Instant::now();
                    Over
                });
                crate::chain::be(crate::chain::Role::Chain);
                lean_priority(heap_lean());
                let _timed = crate::chain::timer(crate::chain::Pool::HeapSync);
                let _round =
                    crate::timeline::span(if asked { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                // (Its numbers: records changed, host slots made or copied,
                // changed and left alone.)
                let mut counted = crate::trace::span("heap sync: a round's records", &["changed", "made", "skipped"], 0, 0, 0);
                let began = std::time::Instant::now();
                if let Ok(round) = std::panic::catch_unwind(sync_heaps_counted) {
                    counted.args(round.changed, round.made + round.copied, round.skipped);
                    round.add(asked, began.elapsed());
                    // (Before the round is counted as done, at this turn's
                    // end: who waited for it finds it kept.)
                    if asked && sync_waits() {
                        keep_round(number, &round, began.elapsed());
                    }
                }
                EARLY_RUNS.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    crate::trace::instant("heap sync: a round asked", &["round"], mine, 0, 0);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// Renderer port #7 (`crate::port_journal`, from renderer patch #4): [`begin_sync_heaps`] for a
/// submission that needs round `mark` (one that began after what it waits
/// for was written, `crate::port_journal::round_after`): asked for if it has not
/// been. 0: as [`begin_sync_heaps`].
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    drop(rounds);
    if asked {
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        crate::port_journal::STATS[crate::port_journal::EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// Renderer port #7: the number of a round of the heaps' records that
/// begins after this call, asked for if none is waiting to begin (at the
/// title's submit: the round runs while the submission waits in the line).
/// 0 if the records are not synced by a thread of their own (or it has not
/// started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::port_journal::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// Renderer port #7: the number of the first round that begins after this
/// call, not asked for ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, at as u64 + len as u64);
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        // `VICTORY_SYNC_WAITS`: the rounds still to finish for it as it
        // comes (0: none, no wait), and whether a round nobody asked for
        // runs at that moment.
        let behind = mine.saturating_sub(rounds.1);
        let early = behind > 0 && EARLY_RUNS.load(std::sync::atomic::Ordering::Relaxed);
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        let us = began.elapsed().as_micros() as u64;
        SYNCED[6].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
        if behind > 0 && sync_waits() {
            waited(mine, behind, early, us);
        }
    }
}

/// Whether the waits for the heaps' rounds are told apart
/// (`VICTORY_SYNC_WAITS=1`, off by default: counters and a line a second,
/// [`waits_line`]; nothing else changes).
///
/// Why: the thread that sends waits 5 to 7 ms a frame at the end of its
/// preparing for the round of the heaps' records its submission needs
/// (x312, x313; [`SyncedHeaps`]' drop), about half a millisecond a
/// preparing, while a round takes 0.85 ms on average and 51 ms at the
/// longest (x313: 54 rounds a frame, 23 of them asked for, 116,000 records
/// changed). Whether that is many short waits for a round just asked for,
/// a few long ones for a round whose making stalled, or waits behind a
/// round nobody asked for says what could be done about it; the title has
/// its views in one heap, so "its own heaps' round" is every round.
#[cfg(windows)]
fn sync_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_WAITS").is_some_and(|v| v == "1"))
}

/// A round nobody asked for is running ([`sync_early`]), for [`sync_waits`].
#[cfg(windows)]
static EARLY_RUNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many of the last rounds asked for are kept for [`sync_waits`].
#[cfg(windows)]
const ROUNDS_KEPT_MOST: usize = 64;

/// The last rounds asked for, by their number modulo [`ROUNDS_KEPT_MOST`]:
/// the number, records changed, host descriptors made or copied, and the
/// microseconds the round took.
#[cfg(windows)]
static ROUNDS_KEPT: std::sync::Mutex<[(u64, u64, u64, u64); ROUNDS_KEPT_MOST]> = std::sync::Mutex::new([(0, 0, 0, 0); ROUNDS_KEPT_MOST]);

/// The heap sync thread's round `number` is over (not yet counted as done).
#[cfg(windows)]
fn keep_round(number: u64, round: &Round, took: std::time::Duration) {
    let mut kept = ROUNDS_KEPT.lock().unwrap_or_else(|e| e.into_inner());
    kept[number as usize % ROUNDS_KEPT_MOST] = (number, round.changed, round.made + round.copied, took.as_micros() as u64);
}

/// The waits of [`sync_waits`] by length: under 0.1 ms, to 1 ms, to 4 ms,
/// to 16 ms, longer.
#[cfg(any(windows, test))]
fn wait_length(us: u64) -> usize {
    match us {
        0..100 => 0,
        100..1_000 => 1,
        1_000..4_000 => 2,
        4_000..16_000 => 3,
        _ => 4,
    }
}

/// Since the last line, the waits by [`wait_length`]: how many, and their
/// microseconds.
#[cfg(windows)]
static WAITS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Since the last line, microseconds waited: with more than its own round
/// still to finish; begun while a round nobody asked for ran; for a round
/// that found no record changed; for a round that made no host descriptor;
/// and the microseconds the rounds waited for took themselves.
#[cfg(windows)]
static WAITS_WHY: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// A submission waited `us` for round `mine`, with `behind` rounds still to
/// finish as it came, `early`: a round nobody asked for running then.
#[cfg(windows)]
fn waited(mine: u64, behind: u64, early: bool, us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let length = wait_length(us);
    WAITS[2 * length].fetch_add(1, Relaxed);
    WAITS[2 * length + 1].fetch_add(us, Relaxed);
    if behind > 1 {
        WAITS_WHY[0].fetch_add(us, Relaxed);
    }
    if early {
        WAITS_WHY[1].fetch_add(us, Relaxed);
    }
    let kept = ROUNDS_KEPT.lock().unwrap_or_else(|e| e.into_inner())[mine as usize % ROUNDS_KEPT_MOST];
    if kept.0 == mine {
        if kept.1 == 0 {
            WAITS_WHY[2].fetch_add(us, Relaxed);
        }
        if kept.2 == 0 {
            WAITS_WHY[3].fetch_add(us, Relaxed);
        }
        WAITS_WHY[4].fetch_add(kept.3, Relaxed);
    }
}

/// With the frame line ([`rounds_line`]): [`sync_waits`]' counts per frame.
#[cfg(windows)]
fn waits_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_waits() {
        return;
    }
    let w = WAITS.each_ref().map(|c| c.swap(0, Relaxed));
    let why = WAITS_WHY.each_ref().map(|c| c.swap(0, Relaxed));
    let waits: u64 = (0..5).map(|i| w[2 * i]).sum();
    if waits == 0 {
        return;
    }
    let all: u64 = (0..5).map(|i| w[2 * i + 1]).sum();
    let per = |n: u64| n as f64 / frames;
    let ms = |us: u64| us as f64 / 1000.0 / frames;
    tracing::info!(
        "waits for the heaps' rounds per frame (VICTORY_SYNC_WAITS=1): {:.1} waits {:.2} ms; under 0.1 ms {:.1}, to 1 ms {:.1} \
         ({:.2} ms), to 4 ms {:.1} ({:.2} ms), to 16 ms {:.1} ({:.2} ms), longer {:.1} ({:.2} ms); of the time {:.2} ms with more \
         than its own round still to finish, {:.2} ms begun while a round nobody asked for ran, {:.2} ms for rounds that found \
         no record changed, {:.2} ms for rounds that made no host descriptor; the rounds waited for took {:.2} ms themselves",
        per(waits),
        ms(all),
        per(w[0]),
        per(w[2]),
        ms(w[3]),
        per(w[4]),
        ms(w[5]),
        per(w[6]),
        ms(w[7]),
        per(w[8]),
        ms(w[9]),
        ms(why[0]),
        ms(why[1]),
        ms(why[2]),
        ms(why[3]),
        ms(why[4]),
    );
}

#[cfg(test)]
mod sync_waits_tests {
    use super::wait_length;

    /// The waits are sorted by their length at 0.1, 1, 4 and 16 ms.
    #[test]
    fn waits_for_a_round_are_sorted_by_their_length() {
        assert_eq!([0, 99, 100, 999, 1_000, 3_999, 4_000, 15_999, 16_000, 250_000].map(wait_length), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]);
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    sync_heaps_counted().add(false, std::time::Duration::ZERO);
}

/// Whether the heaps' records are made lean (`VICTORY_HEAP_LEAN=1`, off by
/// default; A/B-able with `VICTORY_AB`): the heap sync thread and the
/// threads that help it run above normal priority, as the lane that waits
/// for them does (`queue::behind`), and the records to make go out
/// [`SYNC_AT_A_TIME_FINE`] a job rather than [`SYNC_AT_A_TIME`].
///
/// A trace of the Ally (x220, 3 s) had the rounds' making 886 ms of the
/// thread's 1,570, and 61 % of its helpers' making in the 12 % of their
/// jobs that took over 2 ms (of 256 records: 0.4 ms at the median, 31.6 ms
/// at the longest, a quantum of Windows), while 17 to 18 threads of ours
/// were busy on the 16 the processor has, all at the priority the lane
/// outranks. Making descriptors is not what it waits for: of the 17,800
/// records mirrored a frame 2,400 are texture views made, and copying those
/// from a cache (`VICTORY_HEAP_SYNC_CACHE`) changed nothing.
#[cfg(windows)]
pub(crate) fn heap_lean() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_HEAP_LEAN") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_LEAN").is_some_and(|v| v != "0"))
}

/// This thread at above normal priority (`on`) or its own, if it is the
/// heap sync thread or one of its helpers ([`heap_lean`]); any other thread
/// that comes by (the submitting one, when the records are synced in front
/// of a submission) is left as it is. The priority itself is set by
/// `crate::chain`, with the thread's place on the frame's chain.
#[cfg(windows)]
fn lean_priority(on: bool) {
    thread_local! {
        static OURS: bool = std::thread::current()
            .name()
            .is_some_and(|n| n == "victory-heap-sync" || n.starts_with("victory-records-"));
    }
    if OURS.try_with(|ours| *ours).unwrap_or(false) {
        crate::chain::lean(on);
    }
}

/// What a round of [`sync_heaps`] did, for its trace span and the frame line
/// ([`ROUNDS`]).
#[cfg(windows)]
#[derive(Default)]
struct Round {
    /// Records not the ones last seen in their slot.
    changed: u64,
    /// Of those and of those that waited: host slots mirrored; descriptors
    /// made for them, and copied from one made before
    /// ([`host::heap_sync_cache`]).
    mirrored: u64,
    made: u64,
    copied: u64,
    /// Changed and not mirrored: left to the draws that read them through a
    /// table, no view in a slot that shows none, or waiting for a draw.
    skipped: u64,
    /// Jobs of the making, and the longest of them (µs).
    jobs: u64,
    longest: u64,
}

#[cfg(windows)]
impl Round {
    /// Counted for the frame line; `asked`: for a submission, `took` long
    /// (zero: not a round of the heap sync thread).
    fn add(&self, asked: bool, took: std::time::Duration) {
        use std::sync::atomic::Ordering::Relaxed;
        let micros = took.as_micros() as u64;
        let ours = u64::from(!took.is_zero());
        let counts =
            [ours, u64::from(asked), self.changed, self.mirrored, self.made, self.copied, self.skipped, self.jobs, micros];
        for (count, n) in ROUNDS.iter().zip(counts) {
            count.fetch_add(n, Relaxed);
        }
        ROUNDS_MOST[0].fetch_max(micros, Relaxed);
        ROUNDS_MOST[1].fetch_max(self.longest, Relaxed);
    }
}

/// Since the last frame line, of the rounds of [`sync_heaps`]: rounds of the
/// heap sync thread, those of them for a submission; of all rounds records
/// changed, mirrored, made, copied, skipped, jobs of the making; µs the heap
/// sync thread's rounds took.
#[cfg(windows)]
static ROUNDS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// The longest round of the heap sync thread and the longest job of a
/// round's making since the last frame line (µs).
#[cfg(windows)]
static ROUNDS_MOST: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`sync_heaps`], and what the round did.
#[cfg(windows)]
fn sync_heaps_counted() -> Round {
    use std::sync::atomic::Ordering::Relaxed;
    let mut round = Round::default();
    if !sync_on() {
        return round;
    }
    let lean = heap_lean();
    let made_before = [0, 1].map(|i| host::ROUND_MADE[i].load(Relaxed));
    let longest = std::sync::atomic::AtomicU64::new(0);
    let jobs = std::sync::atomic::AtomicU64::new(0);
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut job_ns = [0u64; 3];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index.
        let before = host.copied_before(frame);
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        let (pages_a_job, records_a_job) = sync_jobs();
        // Lean: a job that stalls holds a quarter of what it held.
        let records_a_job = if lean { records_a_job.min(SYNC_AT_A_TIME_FINE) } else { records_a_job };
        let phase = crate::timeline::span("the heaps' records: those that waited");
        crate::land::each_view(true, before.len().div_ceil(records_a_job), &|n| {
            lean_priority(lean);
            host::in_round(|| {
                for &index in before.chunks(records_a_job).nth(n).unwrap_or_default() {
                    if host.copied_tabled(index, frame) {
                        of_tables.fetch_add(1, Relaxed);
                    } else {
                        host.mirror(index, start + u64::from(index) * step, false);
                    }
                }
            });
        });
        phase.end();
        let of_tables = of_tables.into_inner();
        tabled += of_tables;
        mirrored += before.len() as u64 - of_tables;
        kinds[4] += before.len() as u64 - of_tables;
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        // Ranges of the heap to look at, and whether a range is one the
        // fallback of renderer port #2 looks at whole.
        let mut parts: Vec<(usize, usize, bool)> = Vec::new();
        let port = crate::port_descriptors::adopted(start);
        if port {
            // Renderer port #2: the slots the title's patched stores and our
            // calls marked, in place of the changed pages; and a few of the
            // pages the watch says were written, looked at whole.
            let phase = crate::timeline::span("the heaps' records: the marks taken (renderer port 2)");
            for (first, n) in crate::port_descriptors::take(start).unwrap_or_default() {
                let from = start as usize + first as usize * step as usize;
                parts.push((from, from + n as usize * step as usize, false));
            }
            phase.end();
            if crate::port_descriptors::ask_due(frame) {
                let began = std::time::Instant::now();
                let phase = crate::timeline::span("the heaps' records: asking (renderer port 2's fallback)");
                let taken = written.take(start as usize, end as usize);
                phase.end();
                spent[0] += since(began);
                crate::port_descriptors::asked(&taken);
            }
            for page in crate::port_descriptors::to_check(frame) {
                parts.push((page.max(start as usize), (page + crate::watch::PAGE).min(end as usize), true));
            }
        } else {
            let began = std::time::Instant::now();
            let phase = crate::timeline::span("the heaps' records: asking");
            let taken = written.take(start as usize, end as usize);
            phase.end();
            spent[0] += since(began);
            for (range_from, range_end) in taken {
                let mut page = range_from & !(crate::watch::PAGE - 1);
                while page < range_end {
                    parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end), false));
                    page += crate::watch::PAGE;
                }
            }
        }
        // The marks' runs are short: more of them a job.
        let pages_a_job = if port { pages_a_job.max(parts.len() / 48) } else { pages_a_job };
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
        let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(pages_a_job).map(|_| Default::default()).collect();
        let phase = crate::timeline::span("the heaps' records: pages read and compared");
        crate::land::each_view(true, found.len(), &|n| {
            lean_priority(lean);
            let mut out = SyncPart::default();
            let mut page_bytes: Vec<u8> = Vec::new();
            let mut changed: Vec<u32> = Vec::new();
            let mut bits: Vec<u64> = Vec::new();
            for &(from, to, check) in parts.chunks(pages_a_job).nth(n).unwrap_or_default() {
                let checking = check.then(std::time::Instant::now);
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                // A record that straddles the range's ends is left
                // to the range that holds its first byte.
                let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                let lead = (start + first * step) as usize;
                let records: &[u8] = if in_place {
                    // Read where they are, each record once, and compared
                    // as it is read (`host::Copied::changes_in_place`).
                    let at = std::time::Instant::now();
                    let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                    changed.clear();
                    // SAFETY: as below; title memory is read by a copy that
                    // fails where a page is not there.
                    let whole = unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, &mut bits, &mut changed) };
                    out.ns[1] += since(at);
                    // (A run of marked slots is no page; nor does it ask the guards.)
                    if !port || check {
                        out.pages += 1;
                        out.views += u64::from(crate::watch::guarded(from, to));
                    }
                    out.bytes += (to - from) as u64;
                    out.looked += count;
                    out.short += u64::from(!whole);
                    // What was read of the changed records is in the records
                    // last seen now.
                    // SAFETY: this part's records alone, which nothing else
                    // writes meanwhile.
                    unsafe { copied.seen(first as u32, count as usize) }
                } else {
                    // The page's records are read through the kernel, into a
                    // copy: a page the title unmaps meanwhile fails the read
                    // where 2,048 reads in place would fault.
                    let at = std::time::Instant::now();
                    page_bytes.resize(to - from, 0);
                    if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                        continue;
                    }
                    out.ns[0] += since(at);
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                        continue;
                    };
                    let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                    out.looked += count;
                    // Only the records that are not the ones last seen
                    // there (`host::Copied::changes`).
                    changed.clear();
                    let at = std::time::Instant::now();
                    // SAFETY: the parts are ranges of the heap apart from one
                    // another, and only records that lie whole in one are its.
                    unsafe { copied.changes(first as u32, &records[..(count * step) as usize], &mut changed) };
                    out.ns[1] += since(at);
                    records
                };
                out.changed += changed.len() as u64;
                let at = std::time::Instant::now();
                for &index in &changed {
                    let at = (u64::from(index) - first) as usize * step as usize;
                    let word = |n: usize| {
                        records
                            .get(at + 4 * n..at + 4 * n + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    if check {
                        // Renderer port #2's fallback: what no mark told of.
                        crate::port_descriptors::missed(index, start + u64::from(index) * step, !samplers && word(0) == VIEW_TAG, host.copied_tabled(index, frame));
                    }
                    if !samplers && word(0) == VIEW_TAG {
                        // A draw's own table: the draw makes what it
                        // reads of it (`draw.rs` `tables`).
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Buffer views and placed textures get no host
                        // slot from this anyway, they wait for a draw
                        // or a pass: noted some frames on, unless a
                        // draw's table turns out to hold them.
                        if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED | PLAIN) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    // No view, in a slot that shows none: nothing to make or
                    // unmake (32,000 of 41,000 a frame on the water, run
                    // b2-water).
                    if word(0) != VIEW_TAG && host.shows_none(index) {
                        out.nothing += 1;
                        continue;
                    }
                    out.make.push(index);
                    out.kinds[if samplers {
                        3
                    } else if word(0) != VIEW_TAG {
                        0
                    } else if word(2) >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
                out.ns[2] += since(at);
                if let Some(began) = checking {
                    crate::port_descriptors::CHECKED[4].fetch_add(since(began), Relaxed);
                }
            }
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        phase.end();
        drop(copied);
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            round.changed += part.changed;
            round.skipped += part.changed - part.make.len() as u64;
            short += part.short;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
            for (ns, n) in job_ns.iter_mut().zip(part.ns) {
                *ns += n;
            }
        }
        spent[1] += since(began);
        let began = std::time::Instant::now();
        let phase = crate::timeline::span("the heaps' records: made");
        let mut counted = crate::trace::span("heap sync: records made", &["records", "jobs", "a job"], 0, 0, 0);
        let made_jobs = make.len().div_ceil(records_a_job);
        crate::land::each_view(true, made_jobs, &|n| {
            lean_priority(lean);
            let began = std::time::Instant::now();
            host::in_round(|| {
                for &index in make.chunks(records_a_job).nth(n).unwrap_or_default() {
                    host.mirror(index, start + u64::from(index) * step, false);
                }
            });
            longest.fetch_max(began.elapsed().as_micros() as u64, Relaxed);
        });
        jobs.fetch_add(made_jobs as u64, Relaxed);
        counted.args(make.len() as u64, made_jobs as u64, records_a_job as u64);
        drop(counted);
        phase.end();
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNC_JOBS_NS.iter().zip(job_ns) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
    let [made, copied] = [0, 1].map(|i| host::ROUND_MADE[i].load(Relaxed).wrapping_sub(made_before[i]));
    round.mirrored = mirrored;
    round.made = made;
    round.copied = copied;
    round.jobs = jobs.into_inner();
    round.longest = longest.into_inner();
    round
}

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`VICTORY_SYNC_IN_PLACE=0`: into a copy of the page first, then
/// compared, as before).
///
/// The copy and the compare were each a pass over all of the page: 7.4 and
/// 5.3 ms a frame of the six threads for 35 MB (run heapsync-ab1, in the
/// street). A page the title unmaps meanwhile fails where the copy failed;
/// the records before the place are taken as they were read.
///
/// On by default since run heapsync-ab2 (A/B in the street: the pass 12.7 ms
/// a frame against 15.7-16.2, the copy and compare 7.4 ms of its threads
/// against 13.3, the submitting thread's wait for it 2.0 ms against 2.2-2.6;
/// the picture the same).
#[cfg(windows)]
fn sync_in_place() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SYNC_IN_PLACE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_IN_PLACE").is_none_or(|v| v != "0"))
}

/// Of [`sync_heaps`]'s page jobs since the last frame line, on all threads:
/// nanoseconds reading pages, comparing them with what was last seen, and
/// sorting out the records that changed.
#[cfg(windows)]
static SYNC_JOBS_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`VICTORY_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// otherwise [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// A round for a submission finds a dozen pages or so: by eight a job that
/// was two jobs, on two of the six threads, while the submission waited
/// for the round (2 to 3.4 ms at a time, run city4).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let default_fine = || *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_FINE").is_some_and(|v| v != "0"));
    #[cfg(feature = "diagnostics")]
    let fine = crate::ab::pick("VICTORY_SYNC_FINE").unwrap_or_else(default_fine);
    #[cfg(not(feature = "diagnostics"))]
    let fine = default_fine();
    if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) }
}

#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;

#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    /// Records not the ones last seen ([`Round::changed`]).
    changed: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Nanoseconds reading, comparing, sorting out ([`SYNC_JOBS_NS`]).
    ns: [u64; 3],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: the rounds of [`sync_heaps`] per frame over
/// `frames` ([`ROUNDS`]), nothing if none changed a record.
#[cfg(windows)]
fn rounds_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    waits_line(frames);
    let [rounds, asked, changed, mirrored, made, copied, skipped, jobs, micros] = ROUNDS.each_ref().map(|c| c.swap(0, Relaxed));
    let [most, job] = ROUNDS_MOST.each_ref().map(|c| c.swap(0, Relaxed));
    if changed == 0 && mirrored == 0 {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    tracing::info!(
        "the heaps' rounds per frame (VICTORY_HEAP_LEAN={}): {:.1} rounds ({:.1} for a submission), {:.0} records changed, \
         {:.0} mirrored ({:.0} made, {:.0} copied, {:.0} with no host descriptor yet), {:.0} skipped; {:.2} ms in rounds, \
         the longest {:.2} ms; {:.1} jobs making, the longest {:.2} ms",
        u8::from(heap_lean()),
        per(rounds),
        per(asked),
        per(changed),
        per(mirrored),
        per(made),
        per(copied),
        per(mirrored.saturating_sub(made + copied)),
        per(skipped),
        micros as f64 / 1000.0 / frames,
        most as f64 / 1000.0,
        per(jobs),
        job as f64 / 1000.0
    );
}

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    crate::port_descriptors::line(frames);
    if let Some(line) = host::listed_line(frames) {
        tracing::info!("{line}");
    }
    rounds_line(frames);
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let jobs = [0, 1, 2].map(|i| SYNC_JOBS_NS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / frames);
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    let cached = [0, 1, 2, 3, 4].map(|i| host::SYNC_CACHE_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let kept = host::sync_cache_tidy();
    if pages == 0 {
        return;
    }
    if host::heap_sync_cache() || kept > 0 || cached.iter().any(|&n| n > 0.0) {
        tracing::info!(
            "the heaps' records and the view cache per frame (VICTORY_HEAP_SYNC_CACHE={}): {:.0} records seen, {:.0} skipped \
             (unchanged, left to draws or waiting), {:.0} mirrored; of all texture views made, {:.0} created, {:.0} copied from the cache; \
             {:.0} null views copied, {:.1} let go after a change, {:.1} not kept for room; {} kept; {:.2} ms making ({:.2} ms in all)",
            u8::from(host::heap_sync_cache()),
            looked as f64 / frames,
            looked.saturating_sub(mirrored) as f64 / frames,
            mirrored as f64 / frames,
            cached[1],
            cached[0],
            cached[3],
            cached[2],
            cached[4],
            kept,
            split[4] / 1e6 / frames,
            micros as f64 / 1000.0 / frames
        );
    }
    tracing::info!(
        "the heaps' records' jobs per frame (VICTORY_SYNC_FINE={}, VICTORY_SYNC_IN_PLACE={}): on all threads {:.2} ms reading pages, \
         {:.2} comparing (in place: reading too), {:.2} sorting out; writes of slots {:.0} leaving the spans alone (VICTORY_SPANS_QUICK), \
         {:.0} under their lock; {} pages read in place not all there",
        u8::from(sync_jobs().0 == SYNC_PAGES_FINE),
        u8::from(sync_in_place()),
        jobs[0],
        jobs[1],
        jobs[2],
        quick[0],
        quick[1],
        short
    );
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// The safety valve's (`crate::shadow::valve`): in the host heap of every
/// title heap there is, the slots of buffer views that show one of
/// `buffers` (by address) are made null (`host::HostHeap::drop_buffer_slots`);
/// how many.
#[cfg(windows)]
pub(crate) fn drop_buffer_slots(buffers: &std::collections::HashSet<usize>) -> u64 {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut n = 0;
    for &(_, _, h) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(h as *const Heap) };
        if let Some(Some(host)) = heap.host.get() {
            n += host.drop_buffer_slots(buffers);
        }
    }
    n
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        crate::port_descriptors::let_go(self.start);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
    /// The classes of plain views of placed buffers ([`PLAIN`]), and where
    /// each is: at most [`PLAIN_CLASSES`].
    plain: Vec<Shape>,
    plain_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
    plain: Vec::new(),
    plain_index: std::collections::BTreeMap::new(),
});
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);
/// A plain view of a placed buffer, whole in its record
/// (`VICTORY_VIEW_CANON=1`, [`plain_of`]): the number of its class, its
/// element count and its address.
const PLAIN: u32 = 3;
/// Bits of a plain buffer view's address in its record (title memory lay
/// below 48 GiB in the runs looked at) and, above them, of its element
/// count; the 8 bits above those number its class. What does not fit is a
/// shape, as before.
const PLAIN_ADDRESS_BITS: u32 = 37;
const PLAIN_COUNT_BITS: u32 = 17;
const PLAIN_CLASSES: usize = 1 << (62 - PLAIN_ADDRESS_BITS - PLAIN_COUNT_BITS);
/// A buffer, as the dimension of a resource description (its first word)
/// and of a view's (its second).
const BUFFER_DIMENSION: u32 = 1;

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

/// Whether views of placed memory are recorded without the words that say
/// nothing ([`without_filler`]), and plain views of placed buffers whole in
/// their records ([`plain_of`]): `VICTORY_VIEW_CANON=1`; off by default.
///
/// Why: a shape was every word of a view but its address, and the title
/// leaves what its stack held in the words its descriptions do not use, and
/// gives every buffer its own size and element count. In x309 (the owner's
/// play, 50 minutes) the shapes grew by 3,000 a second, 300 a frame, with
/// the title standing in one place; they were full (4,194,304) after 25
/// minutes, and from there every view of placed memory was a table entry
/// kept for the run: 7,260,329 entries and 3.7 GB by minute 50, each
/// written under the lock every thread that records reads the views by.
/// In 25 saved frames of that run 163,692 of 181,250 views of placed
/// memory were of buffers, 98.9% of those plain, in 50 classes; the same
/// frames had 4,966 shapes as keyed then and 2,074 without the filler.
fn canon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_CANON").is_some_and(|v| v == "1"))
}

/// Clears the words of a view of placed memory that say nothing, so that
/// two descriptions of one view are one view:
/// - the two filler words of the resource description (1, after the
///   dimension, and 13, at the end), which `crate::resource::texture_at`
///   leaves out of its key too;
/// - of a buffer view, the filler of the plain view description: the word
///   between a shader resource view's first three and its union (3; an
///   unordered access view has its first element there), and the last word
///   (9), which neither kind's buffer part reaches.
///
/// Texture views keep every word of their own (there are few of them, and
/// their kinds differ in which words they use).
fn without_filler(unordered: bool, resource: &mut [u32; 14], desc: &mut [u32; 16]) {
    resource[1] = 0;
    resource[13] = 0;
    if resource[0] == BUFFER_DIMENSION && desc[1] == BUFFER_DIMENSION {
        if !unordered {
            desc[3] = 0;
        }
        desc[9] = 0;
    }
}

/// A view of placed memory (its filler cleared) as a plain buffer view, if
/// it is one: it begins at the buffer's first element and covers the buffer
/// (the buffer's size is the count times the stride, or times 4 bytes for a
/// raw view), with a count and an address that fit a record. Returns its
/// class (the view without its address, the buffer's size and the count),
/// the count and the address.
///
/// A shader resource view of a buffer has its first element in words 4 and
/// 5, its count in 6 and its stride in 7; an unordered access view in 2 and
/// 3, 4 and 5, and a counter's offset in 6 and 7. Both have flags in 8,
/// whose first bit says a raw view.
fn plain_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> Option<(Shape, u32, u64)> {
    if resource[0] != BUFFER_DIMENSION || desc[1] != BUFFER_DIMENSION {
        return None;
    }
    let (first, at_count, stride, counter) = if unordered {
        (desc[2] | desc[3], 4, desc[5], desc[6] | desc[7])
    } else {
        (desc[4] | desc[5], 6, desc[7], 0)
    };
    let count = desc[at_count];
    let unit = match stride {
        0 if desc[8] & 1 != 0 => 4,
        0 => return None,
        stride => stride,
    };
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    if first != 0
        || counter != 0
        || resource[5] != 0
        || count.checked_mul(unit) != Some(resource[4])
        || count >> PLAIN_COUNT_BITS != 0
        || address >> PLAIN_ADDRESS_BITS != 0
    {
        return None;
    }
    let (mut class_resource, mut class_desc) = (*resource, *desc);
    class_resource[4] = 0;
    class_desc[at_count] = 0;
    Some((shape_of(unordered, &class_resource, &class_desc).0, count, address))
}

/// The record words that name the plain buffer view of class number
/// `class` with `count` elements at `address`.
fn plain_words(class: u32, count: u32, address: u64) -> [u32; 2] {
    let class = u64::from(class) << (PLAIN_ADDRESS_BITS + PLAIN_COUNT_BITS);
    kind_words(PLAIN, class | u64::from(count) << PLAIN_ADDRESS_BITS | address)
}

/// The number of a class of plain buffer views that was not there when
/// looked for under the shared lock; `None` when the classes are full. A
/// new class is said (there are tens of them), and so is that they are
/// full, once.
fn new_plain_class(class: Shape) -> Option<u32> {
    let (at, added, count) = {
        let mut views = views_write();
        let before = views.plain.len();
        let at = views.plain_class(class);
        (at, views.plain.len() > before, views.plain.len())
    };
    if at.is_none() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                classes = count,
                "the classes of plain views of placed buffers are full: the views of further classes are shapes, as before"
            );
        });
    } else if added {
        tracing::info!(
            classes = count,
            unordered = class.0,
            resource = ?class.1,
            view = ?class.2,
            "a class of plain views of placed buffers, named whole in their records from here on (VICTORY_VIEW_CANON=1)"
        );
    }
    at
}

/// The number of a shape that was not there when looked for under the
/// shared lock; `None` when the shapes are full, which is said once: from
/// there every further view of placed memory is a table entry kept for the
/// run. Their number is said as it doubles, from 32,768 on, with the shape
/// that made it so.
fn new_shape(shape: Shape) -> Option<u32> {
    let (at, added, count) = {
        let mut views = views_write();
        let before = views.shapes.len();
        let at = views.shape(shape);
        (at, views.shapes.len() > before, views.shapes.len())
    };
    if at.is_none() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                shapes = count,
                "the shapes of views of placed memory are full: every further view of placed memory is a table entry kept for the run (VICTORY_VIEW_CANON=1 keeps the shapes few)"
            );
        });
    } else if added && count >= 1 << 15 && count.is_power_of_two() {
        tracing::info!(
            shapes = count,
            unordered = shape.0,
            resource = ?shape.1,
            view = ?shape.2,
            "shapes of views of placed memory kept so far (none is ever let go), and the newest"
        );
    }
    at
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The number of the class `class` of plain buffer views, a new one if
    /// it is not there yet; `None` when the classes are full.
    fn plain_class(&mut self, class: Shape) -> Option<u32> {
        if let Some(&at) = self.plain_index.get(&class) {
            return Some(at);
        }
        if self.plain.len() >= PLAIN_CLASSES {
            return None;
        }
        let at = self.plain.len() as u32;
        self.plain.push(class);
        self.plain_index.insert(class, at);
        Some(at)
    }

    /// The plain buffer view [`plain_words`] named.
    fn plain_view(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLAIN_ADDRESS_BITS) - 1);
        let count = (payload >> PLAIN_ADDRESS_BITS) as u32 & ((1 << PLAIN_COUNT_BITS) - 1);
        let class = (payload >> (PLAIN_ADDRESS_BITS + PLAIN_COUNT_BITS)) as usize;
        let &(unordered, mut resource, rest) = self.plain.get(class)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        // (As `plain_of` took them out.)
        let (at_count, stride) = if unordered { (4, desc[5]) } else { (6, desc[7]) };
        desc[at_count] = count;
        resource[4] = count.wrapping_mul(if stride == 0 { 4 } else { stride });
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    words_with(view, canon())
}

/// [`words_for`]; `canon`: a view of placed memory is named without its
/// filler ([`without_filler`]), and a plain view of a placed buffer whole
/// ([`plain_of`]).
fn words_with(mut view: View, canon: bool) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if canon && let View::Placed(unordered, resource, desc) = &mut view {
        without_filler(*unordered, resource, desc);
    }
    if inline() {
        if canon
            && let View::Placed(unordered, resource, desc) = &view
            && let Some((class, count, address)) = plain_of(*unordered, resource, desc)
        {
            // Nearly every plain view is of a class seen before.
            let known = views_read().plain_index.get(&class).copied();
            if let Some(class) = known.or_else(|| new_plain_class(class)) {
                NAMED_WHOLE[1].fetch_add(1, Relaxed);
                return plain_words(class, count, address);
            }
        }
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| new_shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    // Looked for under the shared lock first: most resources have no view
    // kept as a table entry (a placed texture's never do), and the lock for
    // writing holds up every thread that reads views
    // (`crate::resource::forget_placed` lets hundreds go a second).
    if !views_read().by_resource.contains_key(&resource) {
        return;
    }
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        PLAIN => views_read().plain_view(i, generation),
        _ => None,
    }
}

/// The constant buffer view (address, bytes) that the record `words` names
/// whole ([`constant_words`]); `None` for any other record.
#[cfg(windows)]
pub(crate) fn constant_named([tag, i, generation]: [u32; 3]) -> Option<(u64, u32)> {
    if tag != VIEW_TAG || generation >> KIND_SHIFT != CONSTANT {
        return None;
    }
    match constant_of(i, generation) {
        View::Constant(address, size) => Some((address, size)),
        _ => None,
    }
}

/// The record that names the constant buffer view of `size` bytes at
/// `address` whole, if one can.
#[cfg(all(test, windows))]
pub(crate) fn constant_record(address: u64, size: u32) -> Option<[u32; 3]> {
    constant_words(address, size).map(|[i, generation]| [VIEW_TAG, i, generation])
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    // Renderer port #2: the title's own stores tell this heap's slots.
    #[cfg(windows)]
    if placed && visible && desc.kind == VIEWS_KIND {
        crate::port_descriptors::adopt(start, desc.count);
    }
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A buffer's resource description (no other test's: the flags word
    /// marks it), `width` bytes, with `filler` where the title's stack shows.
    fn placed_buffer(width: u32, filler: u32) -> [u32; 14] {
        [1, filler, 0, 0, width, 0, 1, 0x1_0001, 0, 1, 0, 1, 0x7e57_b0f0, filler.wrapping_mul(3)]
    }

    /// A shader resource view of a placed buffer: `count` elements of
    /// `stride` bytes (a raw view with `flags` 1 and no stride) from element
    /// `first` at `address`, with `filler` in the words that say nothing.
    fn buffer_srv(format: u32, first: u32, count: u32, stride: u32, flags: u32, address: u64, filler: u32) -> [u32; 16] {
        let (lo, hi) = (address as u32, (address >> 32) as u32);
        [format, 1, 5768, filler, first, 0, count, stride, flags, filler.wrapping_mul(5), lo, hi, 0, 0, 0, 0]
    }

    /// The same, unordered access (its first element is in words 2 and 3).
    fn buffer_uav(count: u32, stride: u32, address: u64, filler: u32) -> [u32; 16] {
        let (lo, hi) = (address as u32, (address >> 32) as u32);
        [0, 1, 0, 0, count, stride, 0, 0, 0, filler, lo, hi, 0, 0, 0, 0]
    }

    /// `VICTORY_VIEW_CANON=1`: the words a description does not use are no
    /// part of a view, for a buffer; a texture view keeps its own.
    #[test]
    fn the_filler_of_a_placed_view_is_no_part_of_it() {
        let (mut resource, mut desc) = (placed_buffer(560, 0xdead), buffer_srv(0, 0, 7, 80, 0, 0x9_7000_0100, 0xbeef));
        without_filler(false, &mut resource, &mut desc);
        assert_eq!((resource, desc), (placed_buffer(560, 0), buffer_srv(0, 0, 7, 80, 0, 0x9_7000_0100, 0)));
        assert_eq!((resource[1], resource[13], desc[3], desc[9]), (0, 0, 0, 0));
        // Unordered access: word 3 is half of the first element, and stays.
        let mut uav = buffer_uav(7, 80, 0x9_7000_0100, 0xbeef);
        uav[3] = 5;
        let mut resource = placed_buffer(560, 3);
        without_filler(true, &mut resource, &mut uav);
        assert_eq!((uav[3], uav[9], resource[1], resource[13]), (5, 0, 0, 0));
        // A texture (dimension 3) with a texture view (dimension 4): the
        // resource's filler alone.
        let mut texture = placed_buffer(256, 9);
        texture[0] = 3;
        let mut view = buffer_srv(71, 0, 9, 0, 0, 0x9_7000_0000, 0x1234);
        view[1] = 4;
        let kept = view;
        without_filler(false, &mut texture, &mut view);
        assert_eq!((texture[1], texture[13]), (0, 0));
        assert_eq!(view, kept);
    }

    /// `VICTORY_VIEW_CANON=1`: a plain view of a placed buffer is whole in
    /// its record, whatever its size, count and address; twenty thousand of
    /// them are one class and no shape, and the title's filler changes
    /// nothing.
    #[test]
    fn plain_buffer_views_fit_their_records() {
        if !inline() {
            return;
        }
        let mine = |shape: &Shape| shape.1[12] == 0x7e57_b0f0;
        let classes = || VIEWS.read().unwrap().plain.iter().filter(|c| mine(c)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| mine(s)).count();
        let named = |unordered: bool, resource: [u32; 14], desc: [u32; 16]| {
            let [i, generation] = words_with(View::Placed(unordered, resource, desc), true);
            (generation >> KIND_SHIFT, view_at(i, generation), [i, generation])
        };
        for n in 0..20_000u32 {
            let address = 0x9_7000_0000 + u64::from(n) * 0x100;
            let (kind, view, _) = named(false, placed_buffer(n * 80, n), buffer_srv(0, 0, n, 80, 0, address, n * 7));
            assert_eq!(kind, PLAIN, "{n}");
            // Read back without the filler, and otherwise as written.
            assert_eq!(view, Some(View::Placed(false, placed_buffer(n * 80, 0), buffer_srv(0, 0, n, 80, 0, address, 0))));
        }
        assert_eq!((classes(), shapes()), (1, 0), "one class, no shape");
        // One view, described twice with other filler: one record.
        let at = 0x9_7123_4500;
        let a = named(false, placed_buffer(560, 1), buffer_srv(0, 0, 7, 80, 0, at, 2));
        let b = named(false, placed_buffer(560, 0xffff_ffff), buffer_srv(0, 0, 7, 80, 0, at, 0x7ffe));
        assert_eq!(a.2, b.2);
        // Another count, another address: other records.
        assert_ne!(a.2, named(false, placed_buffer(640, 1), buffer_srv(0, 0, 8, 80, 0, at, 2)).2);
        assert_ne!(a.2, named(false, placed_buffer(560, 1), buffer_srv(0, 0, 7, 80, 0, at + 16, 2)).2);
        // A raw view (4 bytes an element) and an unordered one: classes of
        // their own, read back as written.
        let (kind, view, _) = named(false, placed_buffer(48, 6), buffer_srv(39, 0, 12, 0, 1, at, 6));
        assert_eq!(kind, PLAIN);
        assert_eq!(view, Some(View::Placed(false, placed_buffer(48, 0), buffer_srv(39, 0, 12, 0, 1, at, 0))));
        let (kind, view, _) = named(true, placed_buffer(560, 6), buffer_uav(7, 80, at, 6));
        assert_eq!(kind, PLAIN);
        assert_eq!(view, Some(View::Placed(true, placed_buffer(560, 0), buffer_uav(7, 80, at, 0))));
        assert_eq!(classes(), 3);
        // The largest count and address that fit.
        let (top, far) = ((1u32 << PLAIN_COUNT_BITS) - 1, (1u64 << PLAIN_ADDRESS_BITS) - 16);
        let (kind, view, _) = named(false, placed_buffer(top * 80, 0), buffer_srv(0, 0, top, 80, 0, far, 0));
        assert_eq!(kind, PLAIN);
        assert_eq!(view, Some(View::Placed(false, placed_buffer(top * 80, 0), buffer_srv(0, 0, top, 80, 0, far, 0))));
        assert_eq!((classes(), shapes()), (3, 0));
        // What is not plain is a shape, as before, without its filler: a
        // view from the second element on, one of less than the buffer, a
        // typed one (no stride, not raw), a count or an address too large.
        let others = [
            (placed_buffer(560, 4), buffer_srv(0, 1, 6, 80, 0, at, 4)),
            (placed_buffer(4096, 4), buffer_srv(0, 0, 7, 80, 0, at, 4)),
            (placed_buffer(64, 4), buffer_srv(57, 0, 16, 0, 0, at, 4)),
            (placed_buffer((top + 1) * 4, 4), buffer_srv(39, 0, top + 1, 0, 1, at, 4)),
            (placed_buffer(560, 4), buffer_srv(0, 0, 7, 80, 0, far + 16, 4)),
        ];
        for (n, (resource, desc)) in others.into_iter().enumerate() {
            let (kind, view, _) = named(false, resource, desc);
            assert_eq!(kind, PLACED, "{n}");
            let (mut plain_resource, mut plain_desc) = (resource, desc);
            without_filler(false, &mut plain_resource, &mut plain_desc);
            assert_eq!(view, Some(View::Placed(false, plain_resource, plain_desc)), "{n}");
        }
        assert_eq!((classes(), shapes()), (3, 5));
        // Without the switch: every word is part of the view, as before.
        let raw = (placed_buffer(560, 0x1111), buffer_srv(0, 0, 7, 80, 0, at, 0x2222));
        let [i, generation] = words_with(View::Placed(false, raw.0, raw.1), false);
        assert_eq!(generation >> KIND_SHIFT, PLACED);
        assert_eq!(view_at(i, generation), Some(View::Placed(false, raw.0, raw.1)));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }
}
