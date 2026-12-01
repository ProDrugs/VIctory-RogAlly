//! Textures known current without asking (`VICTORY_TEX_DIRTY=1`), and
//! brought up to date before the thread that sends submissions gets to them
//! (`VICTORY_TEX_EARLY=1`). Both off by default, A/B-able with
//! `VICTORY_AB=<s>,VICTORY_TEX_DIRTY` (or `VICTORY_TEX_EARLY`).
//!
//! `VICTORY_TEX_DIRTY`: the processor is the limit (some 11.5 of 16 logical
//! processors busy), so moving work to other threads buys little; the asking
//! itself goes. A texture's refresh notes, with its lock held, the
//! generation right after it asked ([`Mark`]). Every detector of a write to
//! title memory moves the numbers of the 256 KiB pieces it touches (the
//! buckets of `crate::watch`'s `MOVED_AT`, by address: no table from pages to
//! textures is needed): a guard's fault (the bit is cleared before the write
//! goes in), the journal's notes (anyone's asking, our own writes, landings
//! beside a guard), mappings, and with this switch what landed flights
//! declared they write ([`landed`]). A texture in view memory whose blocks
//! are still clean by their bits and whose pieces did not move since is
//! taken as it is: a few atomic loads, no lock, no kernel call
//! ([`Mark::clean`]). Not on its turn to be hashed (every eighth frame), nor
//! while hot: a write the guard cannot see is found then, as before. Memory
//! only the kernel's write watch sees is asked as before.
//!
//! With submissions sent by a thread of ours (`crate::queue`'s line) that
//! thread bounds the frame on the Ally (runs x196-x201: busy 72-78 ms of a
//! 74-77 ms frame), and its refreshes, some 20 ms a frame, are mostly
//! textures: asking the write watch and the guards whether their memory
//! changed (23.4 of 25.5 ms on all threads), the guards' shared lock waited
//! for 26-33 ms. The answer is the same whoever asks, once the title has
//! made its submit call: here threads of ours ask, and read and detile what
//! changed, as soon as a submission is in the line and its lists are
//! translated. When the line's thread gets to the submission it looks at
//! numbers only ([`Mark::current`]): a refresh that began after the moment
//! the submission's title memory is to be read from, and nothing told of a
//! change to the texture's memory since. Else it refreshes as before.
//!
//! The moment a submission's memory is read from ([`since`]): its submit
//! call; behind a fence wait or memory value not met when it was put in the
//! line, the moment the line's thread went past that (what the title wrote
//! before meeting it is the submission's to see). A refresh before then
//! does not count.
//!
//! What tells of a change since a refresh ([`crate::watch::unmoved_since`],
//! the numbers `VICTORY_REFRESH_GEN` keeps, kept for this switch too): the
//! guards' faults (a write of the title's to view memory), every note of
//! the journal (the kernel's answers to anyone's asking, our own writes of
//! title memory: copies, copies at their place, landings beside a guard),
//! mappings changed and memory freed, and, with this switch, what landed
//! flights declared their shaders write, noted once their bytes are in
//! ([`landed`]). A texture in view memory is current only while its blocks
//! are still known clean by their bits. What it does not see: a write of
//! the title's to write-watched memory after the submit call, which only
//! asking finds: the next submission's refresh, which asks after its own
//! submit call, does.
//!
//! The order of reads behind flights stays as it was: a submission that
//! reads a texture flights in the air may write waits for their landing
//! (`crate::host`'s `late_blocked`), and the landing moves the texture's
//! numbers, so it is refreshed again there.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::Staging;

/// Whether `switch` (`=1`) is wanted at all, or named in `VICTORY_AB`.
fn asked(switch: &str) -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit(switch).is_some() {
        return true;
    }
    std::env::var(switch).is_ok_and(|v| v.trim() == "1")
}

/// Whether `switch` is on now (A/B-able).
fn now(switch: &str, wanted: bool) -> bool {
    if !wanted {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick(switch) {
        return on;
    }
    let _ = switch;
    true
}

/// `VICTORY_TEX_EARLY=1` wanted ([`asked`]).
fn early_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| asked("VICTORY_TEX_EARLY"))
}

/// `VICTORY_TEX_DIRTY=1` wanted ([`asked`]).
fn dirty_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| asked("VICTORY_TEX_DIRTY"))
}

/// Whether either switch is wanted at all: then the marks and the numbers
/// they are read against are kept all the run (also while an A/B has the
/// switch off), and only the use of them changes.
pub(crate) fn wanted() -> bool {
    early_wanted() || dirty_wanted()
}

/// Whether textures are refreshed early, and known current by their marks
/// from the submission's call on, now (`VICTORY_TEX_EARLY`; A/B-able with
/// `VICTORY_AB=<s>,VICTORY_TEX_EARLY`).
pub(crate) fn on() -> bool {
    now("VICTORY_TEX_EARLY", early_wanted())
}

/// Whether a texture in view memory that nothing told of a write since its
/// last refresh is taken as it is, with no lock and no asking, now
/// (`VICTORY_TEX_DIRTY`; A/B-able with `VICTORY_AB=<s>,VICTORY_TEX_DIRTY`).
/// See [`Mark::clean`].
pub(crate) fn dirty_on() -> bool {
    now("VICTORY_TEX_DIRTY", dirty_wanted())
}

/// Nanoseconds since the first look, never 0: the moments of
/// [`Mark`] and [`since`].
pub(crate) fn clock() -> u64 {
    static BEGAN: OnceLock<std::time::Instant> = OnceLock::new();
    BEGAN.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64 + 1
}

/// When a texture's last refresh began and the generation right after its
/// asking ([`crate::watch::generation`]); written with the texture's lock
/// held, read without.
#[derive(Default)]
pub(crate) struct Mark {
    /// The moment (`clock() << 1`, with 1 if the guards were asked: view
    /// memory); 0: not known current.
    at: AtomicU64,
    generation: AtomicU64,
}

impl Mark {
    pub(crate) fn set(&self, began: u64, generation: u64, guarded: bool) {
        // (In this order, read in the other: a reader that finds the same
        // moment before and after the generation has the generation of it.)
        self.at.store(0, SeqCst);
        self.generation.store(generation, SeqCst);
        self.at.store(began << 1 | u64::from(guarded), SeqCst);
    }

    pub(crate) fn clear(&self) {
        self.at.store(0, SeqCst);
    }

    /// Whether `[start, end)` read by a refresh that began at or after
    /// `since` is what it is now, as far as anything tells.
    pub(crate) fn current(&self, since: u64, start: usize, end: usize) -> bool {
        if since == 0 {
            return false;
        }
        let at = self.at.load(SeqCst);
        if at == 0 || at >> 1 < since {
            return false;
        }
        let generation = self.generation.load(SeqCst);
        if self.at.load(SeqCst) != at {
            return false;
        }
        crate::watch::unmoved_since(start, end, generation) && (at & 1 == 0 || crate::watch::known_by_bits(start, end))
    }

    /// `VICTORY_TEX_DIRTY`: whether `[start, end)`, view memory whose last
    /// refresh asked the guards, is what that refresh left, whenever it
    /// was: its blocks are still known clean by their bits (a write of the
    /// title's faults, and the fault clears the bit before the write goes
    /// in), and no piece of it moved since ([`crate::watch::unmoved_since`]:
    /// the journal's notes, our own writes and landings, mappings, the
    /// guards' bits, each moving the numbers of the 256 KiB pieces it
    /// touches). Memory the kernel watches is never clean here: a write
    /// there is seen only by asking.
    pub(crate) fn clean(&self, start: usize, end: usize) -> bool {
        let at = self.at.load(SeqCst);
        if at & 1 == 0 {
            return false;
        }
        let generation = self.generation.load(SeqCst);
        if self.at.load(SeqCst) != at {
            return false;
        }
        crate::watch::known_by_bits(start, end) && crate::watch::unmoved_since(start, end, generation)
    }
}

thread_local! {
    /// On the thread that sends submissions, while one is prepared: the
    /// moment its title memory is to be read from ([`since`]); 0 elsewhere.
    static SINCE: Cell<u64> = const { Cell::new(0) };
}

/// The submission prepared on this thread from now on reads title memory
/// from moment `at` on (0: none is).
pub(crate) fn set_since(at: u64) {
    SINCE.set(if on() { at } else { 0 });
}

/// The moment the submission prepared on this thread reads title memory
/// from (0: not known; no texture is then taken as current).
pub(crate) fn since() -> u64 {
    SINCE.get()
}

/// Since the last frame-rate line: textures refreshed early, found current
/// there already, nanoseconds of those refreshes (all threads); textures the
/// line's thread found current, and refreshed itself; given up for a full
/// queue.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const EARLY: usize = 0;
const EARLY_KNOWN: usize = 1;
const EARLY_NS: usize = 2;
pub(crate) const LANE_KNOWN: usize = 3;
pub(crate) const LANE_REFRESHED: usize = 4;
const DROPPED: usize = 5;

pub(crate) fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// What is to be refreshed early: the moment it was put here, the texture.
static QUEUE: Mutex<VecDeque<(u64, Arc<Staging>)>> = Mutex::new(VecDeque::new());
static MORE: Condvar = Condvar::new();
/// More than this waiting: the oldest go (the line's thread does them).
const MOST: usize = 16384;

/// The textures of a submission now in the line (or of a list of one,
/// translated after its submit call), to be refreshed by threads of ours.
pub(crate) fn queue(textures: impl IntoIterator<Item = Arc<Staging>>) {
    if !on() {
        return;
    }
    let at = clock();
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let before = queue.len();
    queue.extend(textures.into_iter().map(|t| (at, t)));
    if queue.len() == before {
        return;
    }
    let over = queue.len().saturating_sub(MOST);
    queue.drain(..over);
    drop(queue);
    COUNTS[DROPPED].fetch_add(over as u64, Relaxed);
    started();
    MORE.notify_all();
}

/// The threads that refresh early (`VICTORY_TEX_EARLY_THREADS`, 2), started once.
fn started() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let threads = std::env::var("VICTORY_TEX_EARLY_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2usize).clamp(1, 8);
        for i in 0..threads {
            let worker = || {
                crate::cores::keep_many_on_fast_cores("victory-tex-early");
                crate::queue::no_drain_here();
                loop {
                    let (at, staging) = {
                        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            match queue.pop_front() {
                                Some(next) => break next,
                                None => queue = MORE.wait(queue).unwrap_or_else(|e| e.into_inner()),
                            }
                        }
                    };
                    // (A texture of several lists of the submission, or
                    // refreshed by an earlier one after this one's call.)
                    if staging.current(at) {
                        COUNTS[EARLY_KNOWN].fetch_add(1, Relaxed);
                        continue;
                    }
                    let began = std::time::Instant::now();
                    let refreshed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| staging.refresh_early()));
                    if refreshed.is_err() {
                        crate::host::fail(format_args!("a thread that refreshes textures early panicked"));
                    }
                    COUNTS[EARLY].fetch_add(1, Relaxed);
                    COUNTS[EARLY_NS].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
                }
            };
            if let Err(e) = std::thread::Builder::new().name(format!("victory-tex-early-{i}")).spawn(worker) {
                tracing::warn!(error = %e, "a thread less to refresh textures early");
            }
        }
        tracing::info!(threads, "textures are refreshed by threads of ours once their submission is in the line (VICTORY_TEX_EARLY=1)");
    });
}

/// With this switch: what landed flights declared their shaders write,
/// `[from, to)` each, now that their bytes are in title memory: a texture
/// there is not current any more.
pub(crate) fn landed(ranges: impl IntoIterator<Item = (usize, usize)>) {
    if !wanted() {
        return;
    }
    for (from, to) in ranges {
        crate::watch::moved_range(from, to);
    }
}

/// For the frame-rate line.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    if !wanted() {
        return;
    }
    let c: Vec<f64> = COUNTS.iter().map(|n| n.swap(0, Relaxed) as f64 / frames).collect();
    let waiting = QUEUE.lock().unwrap_or_else(|e| e.into_inner()).len();
    tracing::info!(
        "textures known current per frame (VICTORY_TEX_DIRTY is {}, VICTORY_TEX_EARLY is {}): {:.0} refreshed early by threads of \
         ours in {:.1} ms, {:.0} found current there already; where submissions are prepared {:.0} found current with no lock \
         and no asking, {:.0} refreshed as before; {:.1} early ones given up for a full queue, {waiting} waiting now",
        if dirty_on() { "on" } else { "off" },
        if on() { "on" } else { "off" },
        c[EARLY],
        c[EARLY_NS] / 1e6,
        c[EARLY_KNOWN],
        c[LANE_KNOWN],
        c[LANE_REFRESHED],
        c[DROPPED],
    );
}

#[cfg(test)]
mod tests {
    use super::Mark;

    #[test]
    fn a_mark_counts_only_for_refreshes_begun_after_the_moment_asked() {
        let mark = Mark::default();
        assert!(!mark.current(5, 0, 0), "never set");
        mark.set(10, crate::watch::generation(), false);
        assert!(!mark.current(0, 0, 0), "no moment: never current");
        assert!(mark.current(10, 0, 0));
        assert!(mark.current(3, 0, 0));
        assert!(!mark.current(11, 0, 0), "a refresh before the submit call does not count");
        mark.clear();
        assert!(!mark.current(3, 0, 0));
    }

    #[test]
    fn memory_the_kernel_watches_is_never_clean_without_asking() {
        let mark = Mark::default();
        assert!(!mark.clean(0, 0), "never set");
        mark.set(10, crate::watch::generation(), false);
        assert!(!mark.clean(0, 0), "the kernel's write watch: asked as before");
        mark.clear();
        assert!(!mark.clean(0, 0));
    }
}
