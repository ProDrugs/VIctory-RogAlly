//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.words.clear();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            {
                let mut ready = held(&READY);
                if recording.submitted.load(Acquire) && submitted_first() {
                    ready.first.push_back(recording.clone());
                } else {
                    ready.rest.push_back(recording.clone());
                }
            }
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate: those submitted that were moved
/// ahead ([`submitted_first`]), then the others, each in the order they came.
/// A recording is in it at most once, and only while no thread translates it
/// ([`Inner::scheduled`]): its pieces are translated one after the other, by
/// one thread at a time, whichever list it is in.
static READY: Mutex<Ready> = Mutex::new(Ready { first: VecDeque::new(), rest: VecDeque::new() });

struct Ready {
    first: VecDeque<Arc<Recording>>,
    rest: VecDeque<Arc<Recording>>,
}

impl Ready {
    fn pop(&mut self) -> Option<Arc<Recording>> {
        self.first.pop_front().or_else(|| self.rest.pop_front())
    }

    /// Takes `recording` out, if it is waiting here: whether it was among
    /// [`Ready::first`].
    fn take(&mut self, recording: &Arc<Recording>) -> Option<bool> {
        if let Some(at) = self.first.iter().position(|r| Arc::ptr_eq(r, recording)) {
            self.first.remove(at);
            return Some(true);
        }
        let at = self.rest.iter().position(|r| Arc::ptr_eq(r, recording))?;
        self.rest.remove(at);
        Some(false)
    }

    /// The oldest submitted recording waiting here, taken out, and whether
    /// it was among [`Ready::first`].
    fn take_submitted(&mut self) -> Option<(Arc<Recording>, bool)> {
        if let Some(r) = self.first.pop_front() {
            return Some((r, true));
        }
        let at = self.rest.iter().position(|r| r.submitted.load(Acquire))?;
        Some((self.rest.remove(at)?, false))
    }

    /// Diagnostics: whether `recording` waits here for a thread.
    #[cfg(feature = "diagnostics")]
    fn holds(&self, recording: &Arc<Recording>) -> bool {
        self.first.iter().chain(&self.rest).any(|r| Arc::ptr_eq(r, recording))
    }
}
static WORK: Condvar = Condvar::new();
/// Lists of ours nobody uses, closed.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Since the last line of the log: pieces of submitted recordings moved ahead
/// of those still being recorded ([`submitted_first`]); pieces translated by
/// the thread that sends submissions ([`help`]) and the microseconds that
/// took.
static AHEAD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const MOVED: usize = 0;
const HELPED: usize = 1;
const HELPED_US: usize = 2;
/// When the last line of the log was made (for its per-second numbers).
static LAST_LINE: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// Whether a submitted recording's pieces go ahead of those of recordings
/// the title is still writing (`VICTORY_THIN_SUBMITTED_FIRST=1`): the thread
/// that sends submissions waits for the former, not the latter.
fn submitted_first() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_THIN_SUBMITTED_FIRST") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_SUBMITTED_FIRST").is_some_and(|v| v == "1"))
}

/// Whether the thread that sends submissions translates pieces of submitted
/// recordings itself while it would stand idle for them
/// (`VICTORY_LANE_HELPS=1`; [`help`]).
pub(crate) fn lane_helps() -> bool {
    if !STARTED.load(Acquire) {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LANE_HELPS") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LANE_HELPS").is_some_and(|v| v == "1"))
}

/// The translating threads were started ([`on`]).
static STARTED: AtomicBool = AtomicBool::new(false);

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    /// It was submitted ([`submitted`]): nothing more is written to it.
    submitted: AtomicBool,
    /// `VICTORY_TEX_EARLY` (`crate::texture::early`): submitted
    /// ([`EARLY_SUBMITTED`]) and translated ([`EARLY_DONE`]); whichever comes
    /// second has its textures, noted when it was translated, refreshed
    /// early.
    early: std::sync::atomic::AtomicU8,
    textures: Mutex<Vec<Arc<crate::texture::Staging>>>,
    /// The trace (`crate::trace`): its submission's number in the line (0:
    /// not known yet).
    traced: AtomicU64,
}

const EARLY_SUBMITTED: u8 = 1;
const EARLY_DONE: u8 = 2;

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The title needs the open back list for a synchronous host API call.
    waiting_for_back: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            submitted: AtomicBool::new(false),
            early: std::sync::atomic::AtomicU8::new(0),
            textures: Mutex::new(Vec::new()),
            traced: AtomicU64::new(0),
        }
    }

    /// `VICTORY_TEX_EARLY`: it was submitted (`EARLY_SUBMITTED`) or its
    /// translation ended (`EARLY_DONE`); with both, its textures go to be
    /// refreshed early. (Submitted again after it was translated: again.)
    fn early(&self, what: u8) {
        let before = self.early.fetch_or(what, AcqRel);
        if before & (EARLY_SUBMITTED | EARLY_DONE) & !what != 0 {
            crate::texture::early::queue(held(&self.textures).iter().cloned().collect::<Vec<_>>());
        }
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates what there is.
    fn run(&self) {
        while self.run_piece() {}
    }

    /// Translates the next piece there is; whether there was one (if not, it
    /// is no longer scheduled). Only the thread that took it out of
    /// [`READY`] calls this.
    fn run_piece(&self) -> bool {
        {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    inner.scheduled = false;
                    if inner.waiting_for_back {
                        self.moved.notify_all();
                    }
                    return false;
                };
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                }
                (chunk, inner.back as This)
            };
            let began = std::time::Instant::now();
            let traced = crate::trace::now();
            let (calls, closed) = translate(back, &chunk, || self.abandoned.load(Acquire));
            if traced != 0 {
                crate::trace::since(
                    traced,
                    crate::trace::Cat::Work,
                    if closed { "translate a piece (the last)" } else { "translate a piece" },
                    &["&recording", "submission", "calls"],
                    std::ptr::from_ref(self) as u64,
                    self.traced.load(Relaxed),
                    calls,
                );
            }
            STATS[0].fetch_add(calls, Relaxed);
            STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            if closed {
                inner.closed = true;
                let kept = std::mem::take(&mut inner.kept);
                // `VICTORY_TEX_EARLY`: its textures, while the list is ours
                // alone (once done, the line takes its host side).
                let early = crate::texture::early::on();
                if early {
                    *held(&self.textures) = crate::list::host_list(back).map(crate::host::list_textures).unwrap_or_default();
                }
                self.done.store(true, Release);
                self.moved.notify_all();
                drop(inner);
                give_back(kept);
                STATS[2].fetch_add(1, Relaxed);
                crate::queue::line_moved();
                if early {
                    self.early(EARLY_DONE);
                }
            }
        }
        true
    }

    /// After [`Self::run_piece`] by the thread that sends submissions: if
    /// pieces are left, back to the front of the list of [`READY`] it was
    /// taken from (`first`), for whoever comes first; else it is no longer
    /// scheduled.
    fn put_back(self: &Arc<Self>, first: bool) {
        {
            let mut inner = held(&self.inner);
            if inner.chunks.is_empty() {
                inner.scheduled = false;
                if inner.waiting_for_back {
                    self.moved.notify_all();
                }
                return;
            }
        }
        {
            let mut ready = held(&READY);
            if first {
                ready.first.push_front(self.clone());
            } else {
                ready.rest.push_front(self.clone());
            }
        }
        WORK.notify_one();
    }
}

/// `VICTORY_LANE_HELPS`: by the thread that sends submissions, while it would
/// stand idle for lists being translated: translates one piece, of the first
/// of `wanted` that waits for a thread (in that order), or else of the oldest
/// submitted recording that does. Whether there was one. A recording taken
/// out of [`READY`] is translated by this thread alone, as by any other; no
/// lock is held while it is, and what is left of it goes back to the front.
pub(crate) fn help(wanted: &[Arc<Recording>]) -> bool {
    let taken = {
        let mut ready = held(&READY);
        if ready.first.is_empty() && ready.rest.is_empty() {
            return false;
        }
        wanted
            .iter()
            .filter(|r| !r.done())
            .find_map(|r| ready.take(r).map(|first| (r.clone(), first)))
            .or_else(|| ready.take_submitted())
    };
    let Some((recording, first)) = taken else {
        return false;
    };
    let began = std::time::Instant::now();
    // Whose piece it is and whether a translating thread waits for work
    // now, for [`Stood::helped`].
    #[cfg(feature = "diagnostics")]
    let kind = 2 * usize::from(!wanted.iter().any(|r| Arc::ptr_eq(r, &recording))) + usize::from(NOW[NOW_IDLE].load(Relaxed) > 0);
    let ran = recording.run_piece();
    if ran {
        AHEAD[HELPED].fetch_add(1, Relaxed);
        AHEAD[HELPED_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            held(&STOOD).helped[kind] += began.elapsed().as_micros() as u64;
        }
        recording.put_back(first);
    }
    ran
}

/// Diagnostics, for the count below: translating threads that wait for work
/// now, and recordings a translating thread has in hand now.
#[cfg(feature = "diagnostics")]
static NOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
#[cfg(feature = "diagnostics")]
const NOW_IDLE: usize = 0;
#[cfg(feature = "diagnostics")]
const NOW_BUSY: usize = 1;

/// Diagnostics: one more in [`NOW`] for as long as it lives.
#[cfg(feature = "diagnostics")]
struct Counted(usize);

#[cfg(feature = "diagnostics")]
impl Counted {
    fn one(what: usize) -> Self {
        NOW[what].fetch_add(1, Relaxed);
        Counted(what)
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Counted {
    fn drop(&mut self) {
        NOW[self.0].fetch_sub(1, Relaxed);
    }
}

// Diagnostics: what the lists the thread that sends submissions stands for
// are at, each time it stands idle for them. About 24 ms of its frame of 79
// were bound to lists not yet translated (run x327: about 12 standing idle
// and 12 translating pieces itself), while each translating thread waited for
// work a quarter of the time. Which it is decides what would help: lists that
// wait for a thread are helped by more threads; lists that are all in a
// thread's hand, one thread each as a recording must be, only by translating
// faster or by cutting a recording.
//
// The thread that sends submissions takes a piece itself whenever one of the
// lists it stands for (or any submitted one) waits for a thread ([`help`]),
// so it stands idle only when none does: the two halves of the question are
// its two times. Of the time it translates itself: whether a translating
// thread waited for work then (it only got there first) or none did (more
// threads would have taken the piece). Of the time it stands idle: how many
// of its lists are open and how many pieces of them are still to translate,
// and how many translating threads wait for work beside them.

/// What [`standing`] notes: the recordings stood for that are not translated
/// to their end; of those, the ones in a thread's hand, the ones that wait
/// for a thread, and the ones that are neither (nothing of them is handed
/// over that is not translated); the pieces of them still to translate; all
/// the recordings that wait for a thread; the translating threads that wait
/// for work; the recordings in a translating thread's hand.
#[cfg(feature = "diagnostics")]
pub(crate) type Noted = [u32; 8];
#[cfg(feature = "diagnostics")]
const N_OPEN: usize = 0;
#[cfg(feature = "diagnostics")]
const N_IN_HAND: usize = 1;
#[cfg(feature = "diagnostics")]
const N_WAITING: usize = 2;
#[cfg(feature = "diagnostics")]
const N_NEITHER: usize = 3;
#[cfg(feature = "diagnostics")]
const N_PIECES: usize = 4;
#[cfg(feature = "diagnostics")]
const N_READY: usize = 5;
#[cfg(feature = "diagnostics")]
const N_IDLE: usize = 6;
#[cfg(feature = "diagnostics")]
const N_BUSY: usize = 7;

/// Diagnostics: the thread that sends submissions is about to stand idle for
/// `wanted`, the recordings of the submissions it stands for: what they are
/// at now ([`Noted`]). No lock of the line is held; [`READY`]'s is taken
/// first and alone, then each open recording's.
#[cfg(feature = "diagnostics")]
pub(crate) fn standing(wanted: &[Arc<Recording>]) -> Noted {
    let open: Vec<&Arc<Recording>> = wanted.iter().filter(|r| !r.done()).collect();
    let (waiting, ready) = {
        let ready = held(&READY);
        (waiting_among(&open, &ready), ready.first.len() + ready.rest.len())
    };
    noted(&open, &waiting, ready, NOW[NOW_IDLE].load(Relaxed), NOW[NOW_BUSY].load(Relaxed))
}

/// Which of `open` wait in `ready` for a thread.
#[cfg(feature = "diagnostics")]
fn waiting_among(open: &[&Arc<Recording>], ready: &Ready) -> Vec<bool> {
    open.iter().map(|r| ready.holds(r)).collect()
}

/// [`Noted`] of `open`, of which `waiting` says the ones that wait for a
/// thread; `ready`, `idle` and `busy` as counted. (Takes each recording's
/// lock: not to be called under [`READY`]'s.)
#[cfg(feature = "diagnostics")]
fn noted(open: &[&Arc<Recording>], waiting: &[bool], ready: usize, idle: u64, busy: u64) -> Noted {
    let mut n: Noted = [0; 8];
    n[N_OPEN] = open.len() as u32;
    for (r, &waits) in open.iter().zip(waiting) {
        let (scheduled, pieces) = {
            let inner = held(&r.inner);
            (inner.scheduled, inner.chunks.len())
        };
        n[if waits { N_WAITING } else if scheduled { N_IN_HAND } else { N_NEITHER }] += 1;
        n[N_PIECES] += pieces as u32;
    }
    n[N_READY] = ready as u32;
    n[N_IDLE] = idle as u32;
    n[N_BUSY] = busy as u32;
    n
}

/// Diagnostics: the thread that sends submissions stood idle for `us`
/// microseconds with the lists it stood for as `noted`; `at`: what the line
/// stood at (`crate::queue::behind`'s `Work::stood_idle`).
#[cfg(feature = "diagnostics")]
pub(crate) fn stood(noted: Noted, us: u64, at: usize) {
    held(&STOOD).add(&noted, us, at);
}

/// Every open list stood for is in a thread's hand.
#[cfg(feature = "diagnostics")]
const CASE_IN_HAND: usize = 0;
/// One waits for a thread and no translating thread waits for work.
#[cfg(feature = "diagnostics")]
const CASE_SHORT: usize = 1;
/// One waits for a thread while a translating thread waits for work (it is
/// being woken).
#[cfg(feature = "diagnostics")]
const CASE_WOKEN: usize = 2;
/// None waits for a thread, and one is in no thread's hand either.
#[cfg(feature = "diagnostics")]
const CASE_NEITHER: usize = 3;
/// None is open any more (translated since the line looked).
#[cfg(feature = "diagnostics")]
const CASE_NONE: usize = 4;

/// Diagnostics: which of the cases `n` is.
#[cfg(feature = "diagnostics")]
fn case_of(n: &Noted) -> usize {
    if n[N_OPEN] == 0 {
        CASE_NONE
    } else if n[N_WAITING] > 0 {
        if n[N_IDLE] == 0 { CASE_SHORT } else { CASE_WOKEN }
    } else if n[N_NEITHER] > 0 {
        CASE_NEITHER
    } else {
        CASE_IN_HAND
    }
}

/// Diagnostics, since the last line of the log: what [`stood`] and [`help`]
/// were told.
#[cfg(feature = "diagnostics")]
struct Stood {
    /// Microseconds stood idle, by case ([`case_of`]).
    cases: [u64; 5],
    /// The same microseconds by what the line stood at.
    at: [u64; 4],
    /// Each number of [`Noted`] times the microseconds stood with it.
    sums: [u64; 8],
    /// Of the time with every list in a thread's hand: the microseconds with
    /// one list open, with two, with three or more.
    lists: [u64; 3],
    /// Microseconds the thread translated pieces itself: of a list it stood
    /// for with no translating thread waiting for work, and with one; of
    /// another submitted list, likewise.
    helped: [u64; 4],
}

#[cfg(feature = "diagnostics")]
static STOOD: Mutex<Stood> = Mutex::new(Stood::new());

#[cfg(feature = "diagnostics")]
impl Stood {
    const fn new() -> Self {
        Stood { cases: [0; 5], at: [0; 4], sums: [0; 8], lists: [0; 3], helped: [0; 4] }
    }

    fn add(&mut self, n: &Noted, us: u64, at: usize) {
        let case = case_of(n);
        self.cases[case] += us;
        self.at[at.min(3)] += us;
        for (sum, &x) in self.sums.iter_mut().zip(n) {
            *sum += u64::from(x) * us;
        }
        if case == CASE_IN_HAND {
            self.lists[(n[N_OPEN] as usize).clamp(1, 3) - 1] += us;
        }
    }

    /// The line of the log for `frames` frames (`None`: it neither stood nor
    /// translated), and all begins anew.
    fn line(&mut self, frames: f64) -> Option<String> {
        let s = std::mem::replace(self, Stood::new());
        let stood: u64 = s.cases.iter().sum();
        let helped: u64 = s.helped.iter().sum();
        if stood == 0 && helped == 0 {
            return None;
        }
        let ms = |us: u64| us as f64 / 1000.0 / frames.max(1.0);
        let mean = |i: usize| s.sums[i] as f64 / stood.max(1) as f64;
        Some(format!(
            "the thread that sends submissions and the lists it stands for, per frame: it stood idle for them {:.1} ms ({:.1} at a \
             submission at the head of the line, {:.1} at a memory value a submission being translated writes, {:.1} at one \
             nothing known writes, {:.1} at another wait): {:.1} ms with every open list of them in a thread's hand ({:.1} with \
             one open, {:.1} with two, {:.1} with more), {:.1} with one waiting for a thread and no translating thread waiting \
             for work, {:.1} with one waiting while a translating thread waited for work, {:.1} with one in no thread's hand, \
             {:.1} with none left open; while it stood, on average {:.1} of its lists open ({:.1} in a thread's hand, {:.1} \
             waiting, {:.1} pieces of them still to translate), {:.1} translating threads waiting for work, {:.1} recordings \
             in their hands, {:.1} waiting for a thread in all; it translated pieces itself {:.1} ms: of its lists {:.1} with \
             no translating thread waiting for work and {:.1} with one, of other submitted lists {:.1} and {:.1}",
            ms(stood),
            ms(s.at[0]),
            ms(s.at[1]),
            ms(s.at[2]),
            ms(s.at[3]),
            ms(s.cases[CASE_IN_HAND]),
            ms(s.lists[0]),
            ms(s.lists[1]),
            ms(s.lists[2]),
            ms(s.cases[CASE_SHORT]),
            ms(s.cases[CASE_WOKEN]),
            ms(s.cases[CASE_NEITHER]),
            ms(s.cases[CASE_NONE]),
            mean(N_OPEN),
            mean(N_IN_HAND),
            mean(N_WAITING),
            mean(N_PIECES),
            mean(N_IDLE),
            mean(N_BUSY),
            mean(N_READY),
            ms(helped),
            ms(s.helped[0]),
            ms(s.helped[1]),
            ms(s.helped[2]),
            ms(s.helped[3]),
        ))
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            held(&BACKS).push(inner.back);
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// A list of ours, closed.
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

/// `VICTORY_THIN_MORE=<n>`: n more translating threads than
/// `VICTORY_THIN_THREADS` (0 unless set, at most 16). Named in `VICTORY_AB`
/// (diagnostics builds) they translate only while the switch is on, and
/// sleep apart otherwise (not waiting for work, so that no notice of work is
/// taken by one that would leave it): one run says what they give. In the
/// heavy streets translation took 470 to 490 ms of thread time a frame on
/// six threads (x281, minutes 15 to 45), about 11 frames a second.
fn more_threads() -> usize {
    std::env::var("VICTORY_THIN_MORE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0usize).min(16)
}

/// Whether the threads of [`more_threads`] translate now.
fn more_now() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_THIN_MORE") {
        return on;
    }
    true
}

fn start() {
    let threads = std::env::var("VICTORY_THIN_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8usize).clamp(1, 32);
    for i in 0..threads + more_threads() {
        let extra = i >= threads;
        let worker = move || {
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::queue::no_drain_here();
            crate::chain::translator_here();
            loop {
                // One of the more threads while the switch is off: apart.
                if extra && !more_now() {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    continue;
                }
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        // (The switch went off while this one waited.)
                        if extra && !more_now() {
                            break None;
                        }
                        match ready.pop() {
                            Some(r) => break Some(r),
                            None => {
                                let _idle = crate::trace::wait("translator idle: nothing to translate", &[], 0, 0, 0);
                                #[cfg(feature = "diagnostics")]
                                let _counted = Counted::one(NOW_IDLE);
                                ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner());
                            }
                        }
                    }
                };
                let Some(recording) = recording else {
                    // A notice of work this one may have taken goes on.
                    WORK.notify_one();
                    continue;
                };
                let busy = crate::chain::translating();
                let timed = crate::chain::timer(crate::chain::Pool::Translate);
                #[cfg(feature = "diagnostics")]
                let counted = Counted::one(NOW_BUSY);
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run()));
                #[cfg(feature = "diagnostics")]
                drop(counted);
                drop((timed, busy));
                if ran.is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    STARTED.store(true, Release);
    tracing::info!(threads, more = more_threads(), "list calls are written down and translated by threads of ours (VICTORY_THIN=1; VICTORY_THIN_MORE)");
}

/// The trace (`crate::trace`): `recordings` were submitted as number
/// `number` of the line.
pub(crate) fn traced_submission(recordings: &[Arc<Recording>], number: u64) {
    recordings.iter().for_each(|r| r.traced.store(number, Relaxed));
}

/// `VICTORY_TEX_EARLY`: `recordings` are in the line of submissions now
/// ([`Recording::early`]).
pub(crate) fn submitted_early(recordings: &[Arc<Recording>]) {
    recordings.iter().for_each(|r| r.early(EARLY_SUBMITTED));
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out).
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    let recordings: Arc<[Arc<Recording>]> = lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            // SAFETY: the title passes its lists, which nobody records into now.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            if let Some(r) = &front.recording {
                // (Before its last piece is handed over: that goes ahead too.)
                r.submitted.store(true, Release);
            }
            front.close();
            front.submitted = true;
            front.recording.clone()
        })
        .collect();
    if submitted_first() {
        move_ahead(&recordings);
    }
    recordings
}

/// `VICTORY_THIN_SUBMITTED_FIRST`: `recordings`, just submitted, go from
/// among those still being recorded to behind the submitted ones already
/// ahead, in the order of the submission. A recording waits there as a whole,
/// its pieces in their order, and is translated by one thread at a time as
/// before; one being translated now is not in [`READY`], and if pieces are
/// handed over after it is it goes ahead then ([`Front::hand_over`]).
fn move_ahead(recordings: &[Arc<Recording>]) {
    let moved: Vec<Arc<Recording>> = {
        let mut ready = held(&READY);
        let mut moved = Vec::new();
        for r in recordings {
            if let Some(at) = ready.rest.iter().position(|w| Arc::ptr_eq(w, r))
                && let Some(r) = ready.rest.remove(at)
            {
                ready.first.push_back(r.clone());
                moved.push(r);
            }
        }
        moved
    };
    if !moved.is_empty() {
        // (Counted after: a recording's lock is not taken under READY's.)
        let pieces: usize = moved.iter().map(|r| held(&r.inner).chunks.len()).sum();
        AHEAD[MOVED].fetch_add(pieces as u64, Relaxed);
    }
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces; left in the middle {:.2}",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3]
    );
    let now = std::time::Instant::now();
    let Some(since) = held(&LAST_LINE).replace(now) else {
        return;
    };
    let seconds = (now - since).as_secs_f64().max(1e-3);
    let ahead: Vec<f64> = AHEAD.iter().map(|a| a.swap(0, Relaxed) as f64 / seconds).collect();
    tracing::info!(
        "pieces of submitted lists per second: {:.0} moved ahead of lists still being recorded \
         (VICTORY_THIN_SUBMITTED_FIRST={}); {:.0} translated by the thread that sends submissions, in {:.1} ms \
         (VICTORY_LANE_HELPS={})",
        ahead[MOVED],
        u8::from(submitted_first()),
        ahead[HELPED],
        ahead[HELPED_US] / 1000.0,
        u8::from(lane_helps()),
    );
    #[cfg(feature = "diagnostics")]
    {
        // (Its lock let go before the line is written.)
        let line = held(&STOOD).line(frames);
        if let Some(line) = line {
            tracing::info!("{line}");
        }
    }
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// Lets a host API record at the current position of the title's open list.
/// The caller is the sole writer of this list until its API call returns.
/// Only preceding chunks of this recording have to finish translation.
pub(crate) fn for_external(this: This) -> Option<This> {
    if this.is_null() {
        return None;
    }
    if super::host_list(this).is_some() {
        return Some(this);
    }
    let front = front(this);
    if front.closed {
        return None;
    }
    front.hand_over();
    let recording = front.recording.as_ref()?;
    let mut inner = held(&recording.inner);
    if inner.scheduled {
        inner.waiting_for_back = true;
        inner = recording.moved.wait_while(inner, |i| i.scheduled).unwrap_or_else(|e| e.into_inner());
        inner.waiting_for_back = false;
    }
    (inner.back != 0).then_some(inner.back as This)
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    front(this).put(BARRIER_GROUPS, &[u64::from(count)]);
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let block = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            // SAFETY: a list of ours.
            let uploads = unsafe { &(*list.cast::<List>()).uploads };
            held(uploads).push(block);
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => super::barrier_groups(list, n as u32, std::ptr::null()),
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => {
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// Submitted recordings moved ahead come first, in their order; the
    /// thread that sends submissions takes the one it wants, or the oldest
    /// submitted, never one still being recorded.
    #[test]
    fn submitted_recordings_go_first_and_are_taken_whole() {
        let [a, b, c] = [0, 1, 2].map(|_| Arc::new(Recording::new(0)));
        let mut ready = Ready { first: VecDeque::new(), rest: VecDeque::from([a.clone(), b.clone(), c.clone()]) };
        assert!(ready.take_submitted().is_none());
        c.submitted.store(true, Release);
        let at = ready.rest.iter().position(|r| Arc::ptr_eq(r, &c)).unwrap();
        let moved = ready.rest.remove(at).unwrap();
        ready.first.push_back(moved);
        assert!(Arc::ptr_eq(&ready.pop().unwrap(), &c));
        assert!(Arc::ptr_eq(&ready.pop().unwrap(), &a));
        b.submitted.store(true, Release);
        ready.rest.push_back(a.clone());
        assert_eq!(ready.take(&a), Some(false));
        assert_eq!(ready.take(&a), None);
        let (r, first) = ready.take_submitted().unwrap();
        assert!(Arc::ptr_eq(&r, &b) && !first);
        assert!(ready.pop().is_none());
    }

    /// Diagnostics: what the lists stood for are at. Of four recordings one
    /// is translated, one waits for a thread, one is in a thread's hand with
    /// two pieces still to translate, and of one nothing is handed over.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn the_lists_stood_for_are_told_apart() {
        let [done, waits, in_hand, neither] = [0, 1, 2, 3].map(|_| Arc::new(Recording::new(0)));
        done.done.store(true, Release);
        for r in [&waits, &in_hand] {
            held(&r.inner).scheduled = true;
        }
        held(&waits.inner).chunks.push_back(vec![0]);
        held(&in_hand.inner).chunks.extend([vec![0], vec![0]]);
        let other = Arc::new(Recording::new(0));
        let ready = Ready { first: VecDeque::from([waits.clone()]), rest: VecDeque::from([other]) };
        let wanted = [done.clone(), waits.clone(), in_hand.clone(), neither.clone()];
        let open: Vec<&Arc<Recording>> = wanted.iter().filter(|r| !r.done()).collect();
        assert_eq!(open.len(), 3);
        let waiting = waiting_among(&open, &ready);
        assert_eq!(waiting, [true, false, false]);
        // No translating thread waits for work: short of threads.
        let n = noted(&open, &waiting, 2, 0, 8);
        assert_eq!(n, [3, 1, 1, 1, 3, 2, 0, 8]);
        assert_eq!(case_of(&n), CASE_SHORT);
        // One does: it is being woken.
        assert_eq!(case_of(&noted(&open, &waiting, 2, 1, 7)), CASE_WOKEN);
        // None waits, and one is in no thread's hand.
        let open = [&in_hand, &neither];
        let n = noted(&open, &[false, false], 0, 5, 3);
        assert_eq!(n, [2, 1, 0, 1, 2, 0, 5, 3]);
        assert_eq!(case_of(&n), CASE_NEITHER);
        // Every open one in a thread's hand; and none open.
        assert_eq!(case_of(&noted(&[&in_hand], &[false], 0, 5, 3)), CASE_IN_HAND);
        assert_eq!(case_of(&noted(&[], &[], 4, 2, 6)), CASE_NONE);
    }

    /// Diagnostics: the line of the log weighs what was noted by the time
    /// stood with it, and says the times a frame.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn what_was_stood_for_is_summed_by_the_time_stood() {
        let mut stood = Stood::new();
        assert!(stood.line(10.0).is_none());
        // 30 ms with one list in a thread's hand and six translating threads
        // waiting for work; 10 ms with two lists and none waiting for work.
        stood.add(&[1, 1, 0, 0, 4, 0, 6, 2], 30_000, 1);
        stood.add(&[2, 2, 0, 0, 8, 3, 0, 8], 10_000, 0);
        // 5 ms with one waiting for a thread and no translating thread free.
        stood.add(&[1, 0, 1, 0, 1, 1, 0, 8], 5_000, 0);
        // It translated pieces itself: 20 ms of its lists with no thread
        // waiting for work, 4 ms of another list with one waiting.
        stood.helped[0] += 20_000;
        stood.helped[3] += 4_000;
        let line = stood.line(10.0).unwrap();
        assert!(line.contains("it stood idle for them 4.5 ms (1.5 at a submission at the head of the line, 3.0 at a memory value a submission being translated writes, 0.0 at one nothing known writes, 0.0 at another wait)"), "{line}");
        assert!(line.contains(": 4.0 ms with every open list of them in a thread's hand (3.0 with one open, 1.0 with two, 0.0 with more), 0.5 with one waiting for a thread and no translating thread waiting for work, 0.0 with one waiting while"), "{line}");
        // Means over the 45 ms: (1x30 + 2x10 + 1x5) / 45 lists open, and so on.
        assert!(line.contains("on average 1.2 of its lists open (1.1 in a thread's hand, 0.1 waiting, 4.6 pieces of them still to translate), 4.0 translating threads waiting for work, 4.0 recordings in their hands, 0.8 waiting for a thread in all"), "{line}");
        assert!(line.ends_with("it translated pieces itself 2.4 ms: of its lists 2.0 with no translating thread waiting for work and 0.0 with one, of other submitted lists 0.0 and 0.4"), "{line}");
        // And all began anew.
        assert!(stood.line(10.0).is_none());
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(slot[1], 99);
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }
}
