//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless/victory-fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Whether a folded entry at the head of its queue may let its front go
    /// while the rest of it is not known yet ([`Work::split_front`],
    /// `VICTORY_LANE_SPLIT`).
    fn splits() -> bool {
        false
    }
    /// The parts of a folded entry's front that are known already, and the
    /// folded rest that stays behind them; or the entry back as it was, if no
    /// front is known or it may not be cut.
    fn split_front(self) -> Result<(Vec<Self>, Self), Self>
    where
        Self: Sized,
    {
        Err(self)
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// Renderer port #7 (`crate::port_journal`, from renderer patch #4): a mark taken when an entry is
    /// put in the line (by the thread that puts it, before the line's lock):
    /// the round of the heaps' records begun after that. 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written
    /// only just before the wait was met (by the CPU, which writes, then
    /// meets the wait): it was met in memory. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with is the
    /// card's order, not the CPU's.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
    /// `VICTORY_TEX_EARLY` (`crate::texture::early`): this moment, taken
    /// when an entry is put in the line (by the thread that puts it).
    fn clock() -> u64 {
        0
    }
    /// Whether it is a wait not met now (when it is put in the line): what
    /// its queue has behind it may be written by the CPU until it is met.
    fn unmet(&self) -> bool {
        false
    }
    /// Told just before [`Work::go`] of a submission: the moment from which
    /// what it reads of title memory is to be read (the latest of its parts'
    /// [`Work::clock`], and of the moments the waits its queue went past that
    /// were not met when put went).
    fn since(&mut self, _at: u64) {}
    /// For the frame-rate line: what a wait not met stands at (one of the
    /// `STALL_` places), as far as `line`, everything in the line, tells
    /// (under the line's lock); `None`: it does not.
    fn stall_in_line(_ask: &Self::Ask, _line: &[&Self]) -> Option<usize> {
        None
    }
    /// Else: what it stands at (without the line's lock).
    fn stall_out(_ask: &Self::Ask) -> usize {
        STALL_OTHER
    }
    /// If [`Work::stall_out`] found nothing known that writes it: whether
    /// work in `line` whose parts are not known yet may (under the line's
    /// lock).
    fn stall_maybe_in_line(_ask: &Self::Ask, _line: &[&Self]) -> bool {
        false
    }
    /// Whether our thread may do some of the work that folded entries stand
    /// for while it would stand idle for them ([`Work::help`]).
    fn helps() -> bool {
        false
    }
    /// Does a little of the work that `folded`, the asks of folded entries
    /// at the heads of their queues (oldest first), stand for: whether it
    /// did any. Called without the line's lock.
    fn help(_folded: &[Self::Ask]) -> bool {
        false
    }
    /// Diagnostics: our thread could do none of the work `folded` (as for
    /// [`Work::help`]) stand for and is about to stand idle: what that work
    /// is at now, as numbers of the implementor's, handed to
    /// [`Work::stood_idle`] with the time it then stood. Called without the
    /// line's lock.
    #[cfg(feature = "diagnostics")]
    fn standing_for(_folded: &[Self::Ask]) -> [u32; 8] {
        [0; 8]
    }
    /// Diagnostics: it stood idle for `us` microseconds with `noted` (of
    /// [`Work::standing_for`]) as it was; `at`: what the line stood at (0 a
    /// folded entry at its head, 1 a memory value that work not known yet
    /// writes, 2 one nothing known writes while such work is in the line, 3
    /// another wait).
    #[cfg(feature = "diagnostics")]
    fn stood_idle(_noted: [u32; 8], _us: u64, _at: usize) {}
    /// Diagnostics (`VICTORY_VALUE_WAITS`): the line stands at `ask`, its
    /// oldest wait; `folded`: work whose parts are not known is in it.
    fn stood(_ask: &Self::Ask, _folded: bool) {}
    /// For the trace (`crate::trace`): what it is ([`Traced`]).
    fn traced(&self) -> Traced {
        Traced::default()
    }
}

/// What an entry is, for the trace: its kind, and two numbers (named by the
/// first two `keys`; the third is the entry's number in the line).
#[derive(Clone, Copy, Default)]
pub(super) struct Traced {
    kind: TracedKind,
    keys: &'static [&'static str],
    a: u64,
    b: u64,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum TracedKind {
    #[default]
    Other,
    Lists,
    Run,
    Joined,
    Signal,
    Wait,
    Value,
    Present,
}

impl Traced {
    /// The name of its step.
    fn step(&self) -> &'static str {
        match self.kind {
            TracedKind::Other => "lane: a step",
            TracedKind::Lists => "lane: Lists",
            TracedKind::Run => "lane: Run",
            TracedKind::Joined => "lane: Joined",
            TracedKind::Signal => "lane: Signal",
            TracedKind::Wait => "lane: Wait",
            TracedKind::Value => "lane: Value",
            TracedKind::Present => "lane: Present",
        }
    }

    /// The name of the line standing idle with this first in it.
    fn idle(&self) -> &'static str {
        match self.kind {
            TracedKind::Lists => "lane idle: lists being translated",
            TracedKind::Wait => "lane idle: a fence wait",
            TracedKind::Value => "lane idle: a memory value",
            _ => "lane idle: behind something else",
        }
    }
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
    /// [`Work::clock`] when it was put in the line, and whether it was a
    /// wait not met then ([`Work::unmet`]).
    put: u64,
    unmet: bool,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
    /// Per queue, the latest moment ([`Work::clock`]) it went past a wait
    /// that was not met when put in the line ([`Work::since`]).
    clocks: Vec<(usize, u64)>,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
    }

    fn clock_floor(&self, queue: usize) -> u64 {
        self.clocks.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise_clock(&mut self, queue: usize, at: u64) {
        match self.clocks.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(at),
            None => self.clocks.push((queue, at)),
        }
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                floors: Vec::new(),
                clocks: Vec::new(),
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64, put: u64) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        let unmet = what.unmet();
        state.items.push_back(Entry { number, queue, what, mark, put, unmet });
    }

    /// Adds to the end of the line, and has it looked at. The number the
    /// first of them got.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) -> u64 {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let put = W::clock();
        let mut state = self.lock();
        let first = state.next;
        for what in what {
            Self::put(&mut state, queue, what, mark, put);
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
        first
    }

    /// For the trace: the line stands idle with `state`; why.
    fn idle_traced(state: &State<W>) -> crate::trace::Span {
        match state.items.front() {
            None => crate::trace::wait("lane idle: line empty", &[], 0, 0, 0),
            Some(e) => {
                let t = e.what.traced();
                crate::trace::wait(t.idle(), t.keys, t.a, t.b, e.number)
            }
        }
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what, 0, 0);
        } else {
            now();
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() {
            return;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        loop {
            // Microseconds just spent on work folded entries stand for.
            let mut helped = 0;
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    // What it stands idle for, for the frame-rate line.
                    let (why, idle) = (Self::idle_why(&state), Instant::now());
                    if state.items.is_empty() {
                        let _traced = crate::trace::on().then(|| Self::idle_traced(&state));
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                        IDLE[why].fetch_add(idle.elapsed().as_micros() as u64, Relaxed);
                    } else {
                        // Lists it stands for being translated: some of
                        // them here, rather than standing idle
                        // (`VICTORY_LANE_HELPS`), then a look at once.
                        #[cfg(feature = "diagnostics")]
                        let mut noted = None;
                        if W::helps() {
                            let folded = Self::folded_heads(&state);
                            if !folded.is_empty() {
                                drop(state);
                                let did = W::help(&folded);
                                // Nothing it could do itself: what the work
                                // it stands for is at, while no lock is held.
                                #[cfg(feature = "diagnostics")]
                                if !did {
                                    noted = Some(W::standing_for(&folded));
                                }
                                state = self.lock();
                                if did {
                                    helped = idle.elapsed().as_micros() as u64;
                                    HELP[HELP_US].fetch_add(helped, Relaxed);
                                    break;
                                }
                            }
                        }
                        // It stands at something the CPU may write without
                        // a call of ours.
                        let traced = crate::trace::on().then(|| Self::idle_traced(&state));
                        let (back, out) =
                            self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        drop(traced);
                        state = back;
                        let us = idle.elapsed().as_micros() as u64;
                        IDLE[why].fetch_add(us, Relaxed);
                        #[cfg(feature = "diagnostics")]
                        if let Some(noted) = noted {
                            let at = match why {
                                IDLE_TRANSLATING => 0,
                                IDLE_WAIT => match STALL.load(Relaxed) {
                                    STALL_VALUE_TRANSLATING => 1,
                                    STALL_VALUE_UNTRANSLATED => 2,
                                    _ => 3,
                                },
                                _ => 3,
                            };
                            W::stood_idle(noted, us, at);
                        }
                        if why == IDLE_WAIT {
                            STALLED[STALL.load(Relaxed).min(STALLED.len() - 1)].fetch_add(us, Relaxed);
                            #[cfg(feature = "diagnostics")]
                            super::value_waits::idle(us);
                        }
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                (state.asked, state.next)
            };
            let moved = self.look(limit);
            if moved && helped > 0 {
                HELP[HELP_MOVED_US].fetch_add(helped, Relaxed);
            }
            let mut state = self.lock();
            state.served = state.served.max(asked);
            drop(state);
            self.moved.notify_all();
        }
    }

    /// Why the line stands idle with `state` ([`IDLE`]'s places): nothing in
    /// it (the title has given nothing), its oldest entry a submission whose
    /// lists are being translated, a fence wait or a memory value not met,
    /// or something else (a present behind them).
    fn idle_why(state: &State<W>) -> usize {
        match state.items.front() {
            None => IDLE_EMPTY,
            Some(e) if e.what.folded() => IDLE_TRANSLATING,
            Some(e) if e.what.ask().is_some() => IDLE_WAIT,
            Some(_) => IDLE_OTHER,
        }
    }

    /// Does what is free to run of the entries before number `limit`:
    /// whether there was anything.
    pub(super) fn look(&self, limit: u64) -> bool {
        let mut any = false;
        while self.step(limit) {
            any = true;
        }
        any
    }

    /// The asks of the folded entries first in their queues, oldest first
    /// (what [`Lane::step`] does not go past while they are there).
    fn folded_heads(state: &State<W>) -> Vec<W::Ask> {
        let mut queues: Vec<usize> = Vec::new();
        let mut asks = Vec::new();
        for e in state.items.iter() {
            if queues.contains(&e.queue) {
                continue;
            }
            queues.push(e.queue);
            if e.what.folded()
                && let Some(ask) = e.what.ask()
            {
                asks.push(ask);
            }
        }
        asks
    }

    /// The parts of `entry`, which stands for them, in place `at`.
    fn unfold(state: &mut State<W>, at: usize, entry: Entry<W>) {
        let (number, queue, runs, mark, put) = (entry.number, entry.queue, usize::from(entry.what.runs()), entry.mark, entry.put);
        let parts = entry.what.unfold();
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        for (i, what) in parts.into_iter().enumerate() {
            // A wait among the parts: when it was met is not known (it may
            // have been after the submit call), so it counts as not met.
            let unmet = what.ask().is_some();
            state.items.insert(at + i, Entry { number, queue, what, mark, put, unmet });
        }
    }

    /// `VICTORY_LANE_SPLIT` ([`Work::splits`]): nothing is free to run and a
    /// queue's first entry stands for lists being translated. Its lists at the
    /// front that are translated already go ahead ([`Work::split_front`]); the
    /// rest stays behind them, still folded, with the same number, mark and
    /// moment, and may be cut again when the line would stand again. The
    /// oldest such entry only. Whether one was cut. Our thread only, as
    /// [`Lane::step`].
    ///
    /// Why: x312 and x313 (standing in a street) had the sending thread stand
    /// 13 to 25 ms a frame at a memory value "written by a submission whose
    /// lists are being translated": the writer was translated, and its
    /// submission was held for its other lists.
    fn split_oldest(&self, limit: u64) -> bool {
        if !W::splits() {
            return false;
        }
        let mut state = self.lock();
        let mut queues: Vec<usize> = Vec::new();
        // The queues' first entries that are folded, oldest first.
        let mut folded_at: Vec<usize> = Vec::new();
        for (i, e) in state.items.iter().enumerate() {
            if e.number >= limit {
                break;
            }
            if queues.contains(&e.queue) {
                continue;
            }
            queues.push(e.queue);
            if e.what.folded() {
                folded_at.push(i);
            }
        }
        // The oldest that can be cut; one that cannot is put back where it
        // was (so the places of the others stand).
        for at in folded_at {
            let Some(Entry { number, queue, what, mark, put, unmet }) = state.items.remove(at) else {
                continue;
            };
            match what.split_front() {
                Ok((front, rest)) => {
                    // The rest still stands for one, as the whole did.
                    state.runs += front.iter().filter(|p| p.runs()).count();
                    let parts = front.len();
                    for (i, what) in front.into_iter().enumerate() {
                        // As in `unfold`: a wait among the parts counts as not met.
                        let unmet = what.ask().is_some();
                        state.items.insert(at + i, Entry { number, queue, what, mark, put, unmet });
                    }
                    state.items.insert(at + parts, Entry { number, queue, what: rest, mark, put, unmet });
                    drop(state);
                    crate::trace::instant("lane: Lists split", &["submission", "parts"], number, parts as u64, 0);
                    self.moved.notify_all();
                    return true;
                }
                Err(what) => state.items.insert(at, Entry { number, queue, what, mark, put, unmet }),
            }
        }
        false
    }

    /// Nothing among `heads` was free to run: what the oldest wait among them
    /// stands at, for [`STALLED`].
    fn note_stall(&self, heads: &[(u64, usize, Option<W::Ask>, bool)], folded: bool) {
        let Some(ask) = heads.iter().find_map(|h| h.2.as_ref()) else {
            return;
        };
        W::stood(ask, folded);
        let (known, maybe) = {
            let state = self.lock();
            let line: Vec<&W> = state.items.iter().map(|e| &e.what).collect();
            let known = W::stall_in_line(ask, &line);
            (known, known.is_none() && W::stall_maybe_in_line(ask, &line))
        };
        let stall = known.unwrap_or_else(|| match W::stall_out(ask) {
            STALL_VALUE_NONE if maybe => STALL_VALUE_UNTRANSLATED,
            out => out,
        });
        STALL.store(stall, Relaxed);
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64) -> bool {
        // Each queue's first entry, oldest first.
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool)> = Vec::new();
        // Whether one of them stands for others not known yet.
        let mut folded = false;
        {
            let state = self.lock();
            for e in state.items.iter().take_while(|e| e.number < limit) {
                if !heads.iter().any(|h| h.1 == e.queue) {
                    heads.push((e.number, e.queue, e.what.ask(), e.what.shows()));
                    folded |= e.what.folded();
                }
            }
        }
        let Some(&(first, ..)) = heads.first() else {
            return false;
        };
        let ready = heads.iter().find(|(number, _, ask, shows)| match ask {
            Some(ask) => W::met(ask),
            // A present comes behind everything given before it.
            None => !shows || *number == first || !super::forces(),
        });
        let (number, forced) = match ready {
            Some(head) => (head.0, false),
            None => {
                // Nothing is free to run. With a present in the line the
                // oldest goes on regardless: a wait is not kept across
                // frames (`super::present`). (Not while there is work whose
                // parts are not known: it may be what is waited for.)
                if folded {
                    if self.split_oldest(limit) {
                        return true;
                    }
                    Self::note_stall(self, &heads, folded);
                    return false;
                }
                let state = self.lock();
                if !super::forces() || !state.items.iter().any(|e| e.number < limit && e.what.shows()) {
                    drop(state);
                    Self::note_stall(self, &heads, folded);
                    return false;
                }
                (first, true)
            }
        };
        let mut entry = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            state.running = Some(entry.queue);
            entry
        };
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        // The highest mark of what it is made of (renderer port #7).
        let mut mark = entry.mark;
        // And the latest moment of them (`crate::texture::early`).
        let mut put = entry.put;
        if entry.what.ask().is_some() && !entry.what.folded() && entry.what.raises() {
            // A wait that goes: what its queue has behind it was written
            // before it was met, which is now at the latest.
            let later = W::mark_later();
            self.lock().raise(entry.queue, later);
        }
        if entry.unmet && !entry.what.folded() {
            let now = W::clock();
            self.lock().raise_clock(entry.queue, now);
        }
        if entry.what.folded() {
            // Its parts take its place: behind everything before it, before
            // everything after it (they share its number; the first of them
            // is found first).
            let mut state = self.lock();
            state.running = None;
            let at = state.items.iter().position(|e| e.number > entry.number).unwrap_or(state.items.len());
            let (number, before) = (entry.number, state.items.len());
            Self::unfold(&mut state, at, entry);
            let parts = (state.items.len() - before) as u64;
            drop(state);
            crate::trace::instant("lane: Lists unfolded", &["submission", "parts"], number, parts, 0);
            self.moved.notify_all();
            return true;
        }
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.)
        while runs > 0 && !forced {
            let next = {
                let mut state = self.lock();
                let at = state.items.iter().position(|e| e.queue == entry.queue && e.number < limit);
                at.and_then(|at| Some((at, state.items.remove(at)?)))
            };
            let Some((at, next)) = next else {
                break;
            };
            // (Back where it was: parts of one submission share a number.)
            if next.what.folded() {
                let free = next.what.ask().is_none_or(|ask| W::met(&ask));
                let mut state = self.lock();
                if free {
                    Self::unfold(&mut state, at, next);
                    continue;
                }
                state.items.insert(at, next);
                break;
            }
            let Entry { number, queue, what, mark: theirs, put: their_put, unmet } = next;
            let waits = what.ask().is_some() && what.raises();
            let unmet_wait = unmet && what.ask().is_some();
            let taken = if crate::trace::on() { what.traced() } else { Traced::default() };
            match entry.what.take_along(what) {
                Ok(run) => {
                    crate::trace::instant("lane: taken along", &["submission", "into", "kind"], number, entry.number, taken.kind as u64);
                    runs += usize::from(run);
                    mark = mark.max(theirs);
                    put = put.max(their_put);
                    if waits {
                        let later = W::mark_later();
                        self.lock().raise(queue, later);
                    }
                    if unmet_wait {
                        let now = W::clock();
                        self.lock().raise_clock(queue, now);
                    }
                }
                Err(what) => {
                    self.lock().items.insert(at, Entry { number, queue, what, mark: theirs, put: their_put, unmet });
                    break;
                }
            }
        }
        if runs > 0 {
            let (floor, clock) = {
                let state = self.lock();
                (state.floor(entry.queue), state.clock_floor(entry.queue))
            };
            entry.what.marked(mark.max(floor));
            entry.what.since(put.max(clock));
        }
        let _traced = crate::trace::on().then(|| {
            let t = entry.what.traced();
            if forced {
                crate::trace::instant("lane: forced at a present", &["submission"], entry.number, 0, 0);
            }
            crate::trace::span(t.step(), t.keys, t.a, t.b, entry.number)
        });
        entry.what.go(forced);
        {
            let mut state = self.lock();
            state.running = None;
            state.presents -= usize::from(shows);
            state.runs -= runs;
        }
        self.moved.notify_all();
        true
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A part of a submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(usize, Recordings),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(usize, Vec<crate::list::Detached>, Vec<usize>, Vec<usize>, Vec<(usize, u64)>),
    /// A signal of the queue's.
    Signal(usize, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::Shown,
    ),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(usize, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            &Job::Wait(fence, value) => Some(Ask::Wait(fence, value)),
            Job::Value(wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        let jobs = jobs_of(queue as This, &lists);
        #[cfg(feature = "diagnostics")]
        writer_among(&jobs, true);
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn splits() -> bool {
        lane_split()
    }

    fn split_front(self) -> Result<(Vec<Self>, Self), Self> {
        let (queue, recordings) = match self {
            Job::Lists(queue, recordings) => (queue, recordings),
            other => return Err(other),
        };
        // The recordings translated already, from the front.
        let k = recordings.iter().take_while(|r| r.done()).count();
        let (front, rest) = recordings.split_at(k);
        // A list named on both sides of the cut: `detach` takes its host side
        // once however often the submission names it, so the second side
        // would run it empty. Such a submission goes whole, as before.
        let twice = front.iter().any(|f| rest.iter().any(|r| std::sync::Arc::ptr_eq(f, r)));
        // Each part costs what a submission costs on our thread (its flush
        // of refreshes, prelude, send and landing): a front of a list or two
        // could cost more than the stand it saves (Fable's review).
        if k < split_floor() || k >= recordings.len() || twice {
            return Err(Job::Lists(queue, recordings));
        }
        let lists: Vec<This> = front.iter().map(|r| r.back()).collect();
        let rest: Recordings = rest.iter().cloned().collect();
        let jobs = jobs_of(queue as This, &lists);
        #[cfg(feature = "diagnostics")]
        writer_among(&jobs, true);
        // The rest still stands for the one submission it stood for.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        SPLITS[SPLIT_CUTS].fetch_add(1, Relaxed);
        SPLITS[SPLIT_LISTS].fetch_add(k as u64, Relaxed);
        Ok((jobs, Job::Lists(queue, rest)))
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn mark_later() -> u64 {
        // (Asked for now: the round runs while the lane does what is before
        // the part behind the wait.)
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn raises(&self) -> bool {
        // (Without the switch no mark is taken: the memory is not read.)
        if !crate::port_journal::on() {
            return true;
        }
        match self {
            Job::Value(wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::port_journal::set_mark(mark);
    }

    fn clock() -> u64 {
        if crate::texture::early::on() { crate::texture::early::clock() } else { 0 }
    }

    fn unmet(&self) -> bool {
        match self {
            &Job::Wait(fence, value) => crate::fence::completed(fence as This) < value,
            Job::Value(wait) => !super::value_met(wait),
            _ => false,
        }
    }

    fn since(&mut self, at: u64) {
        crate::texture::early::set_since(at);
    }

    fn stall_in_line(ask: &Ask, line: &[&Job]) -> Option<usize> {
        match ask {
            // A signal of it still in the line: not sent to the host.
            &Ask::Wait(fence, value) => line
                .iter()
                .any(|job| match job {
                    &&Job::Signal(f, v) => f == fence && v >= value,
                    Job::Joined(.., signals) => signals.iter().any(|&(f, v)| f == fence && v >= value),
                    _ => false,
                })
                .then_some(STALL_FENCE_LINE),
            // A bottom-of-pipe write there, or a signal of a fence whose value
            // it is, of a submission in the line.
            Ask::Value(wait) => line
                .iter()
                .any(|job| match job {
                    Job::Run(_, lists, order) => order.iter().any(|&i| crate::host::writes_at(lists[i].host(), wait)),
                    // (And the signals given behind the parts taken along.)
                    Job::Joined(_, lists, order, _, signals) => {
                        order.iter().any(|&i| crate::host::writes_at(lists[i].host(), wait))
                            || signals.iter().any(|&(f, _)| crate::fence::value_address(f as This) == wait.place().0)
                    }
                    &&Job::Signal(f, _) => crate::fence::value_address(f as This) == wait.place().0,
                    _ => false,
                })
                .then_some(STALL_VALUE_LINE)
                .or_else(|| {
                    // A list of a submission whose lists are being
                    // translated, one translated already.
                    line.iter()
                        .any(|job| match job {
                            Job::Lists(_, recordings) => recordings.iter().any(|r| {
                                r.done() && crate::list::host_list(r.back()).is_some_and(|h| crate::host::writes_at(h, wait))
                            }),
                            _ => false,
                        })
                        .then_some(STALL_VALUE_TRANSLATING)
                }),
            Ask::Lists(_) => Some(STALL_OTHER),
        }
    }

    fn stall_maybe_in_line(ask: &Ask, line: &[&Job]) -> bool {
        matches!(ask, Ask::Value(_))
            && line.iter().any(|job| matches!(job, Job::Lists(_, recordings) if recordings.iter().any(|r| !r.done())))
    }

    fn helps() -> bool {
        crate::list::thin::lane_helps()
    }

    fn help(folded: &[Ask]) -> bool {
        let wanted: Vec<std::sync::Arc<crate::list::thin::Recording>> = folded
            .iter()
            .filter_map(|ask| match ask {
                Ask::Lists(recordings) => Some(recordings.iter().cloned()),
                _ => None,
            })
            .flatten()
            .collect();
        crate::list::thin::help(&wanted)
    }

    #[cfg(feature = "diagnostics")]
    fn standing_for(folded: &[Ask]) -> [u32; 8] {
        let wanted: Vec<std::sync::Arc<crate::list::thin::Recording>> = folded
            .iter()
            .filter_map(|ask| match ask {
                Ask::Lists(recordings) => Some(recordings.iter().cloned()),
                _ => None,
            })
            .flatten()
            .collect();
        crate::list::thin::standing(&wanted)
    }

    #[cfg(feature = "diagnostics")]
    fn stood_idle(noted: [u32; 8], us: u64, at: usize) {
        crate::list::thin::stood(noted, us, at);
    }

    fn traced(&self) -> Traced {
        let (kind, keys, a, b): (TracedKind, &'static [&'static str], u64, u64) = match self {
            &Job::Wait(fence, value) => (TracedKind::Wait, &["&fence", "value", "submission"], fence as u64, value),
            Job::Value(wait) => (TracedKind::Value, &["&address", "value", "submission"], wait.place().0 as u64, wait.reference()),
            Job::Run(queue, _, order) => (TracedKind::Run, &["&queue", "lists", "submission"], *queue as u64, order.len() as u64),
            Job::Lists(queue, recordings) => {
                (TracedKind::Lists, &["&queue", "recordings", "submission"], *queue as u64, recordings.len() as u64)
            }
            Job::Joined(_, _, order, parts, _) => {
                (TracedKind::Joined, &["lists", "parts", "submission"], order.len() as u64, 1 + parts.len() as u64)
            }
            &Job::Signal(fence, value) => (TracedKind::Signal, &["&fence", "value", "submission"], fence as u64, value),
            Job::Present(texture, overlay, _) => {
                (TracedKind::Present, &["base", "overlay", "submission"], u64::from(texture.is_some()), u64::from(overlay.is_some()))
            }
        };
        Traced { kind, keys, a, b }
    }

    #[cfg(feature = "diagnostics")]
    fn stood(ask: &Ask, folded: bool) {
        match ask {
            Ask::Value(wait) => super::value_waits::standing(wait, folded),
            _ => super::value_waits::standing_other(),
        }
    }

    fn stall_out(ask: &Ask) -> usize {
        match ask {
            &Ask::Wait(fence, value) => {
                if crate::host::late_signal_sent(fence, value) {
                    STALL_FENCE_SENT
                } else {
                    STALL_FENCE_NONE
                }
            }
            Ask::Value(wait) => {
                if crate::host::late_signal_meets(wait) {
                    STALL_VALUE_SENT
                } else if crate::host::late_met_known(wait).is_none() {
                    STALL_VALUE_FLIGHTS
                } else {
                    STALL_VALUE_NONE
                }
            }
            Ask::Lists(_) => STALL_OTHER,
        }
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            // (Queues that do not wait hold nothing: as on the path without
            // the line.)
            &Ask::Wait(fence, value) => !super::waits() || fence_met(fence, value),
            Ask::Value(wait) => !super::waits() || super::value_met(wait),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
        }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            return Err(next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (count, lists, signals) = match self {
            Job::Run(_, lists, order) => (1, (&*lists, &*order), &[][..]),
            Job::Joined(_, lists, order, parts, signals) => (1 + parts.len(), (&*lists, &*order), &signals[..]),
            _ => return Err(next),
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(wait) => {
                let met = wait.met()
                    || crate::host::late_met_known(wait) == Some(true)
                    || hosts().any(|list| crate::host::will_meet(list, wait));
                if !met {
                    return Err(next);
                }
                #[cfg(feature = "diagnostics")]
                super::value_waits::went(wait, || {
                    if wait.met() {
                        super::value_waits::MEMORY
                    } else if crate::host::late_met_known(wait) == Some(true) {
                        "a bottom-of-pipe write of a flight in the air (ours, the card's order)"
                    } else {
                        "a bottom-of-pipe write of the submission it went with (ours, the card's order)"
                    }
                });
                passed_on_card(&next);
            }
            &Job::Wait(fence, value) => {
                if crate::fence::completed(fence as This) < value && !signals.iter().any(|&(f, v)| f == fence && v >= value) {
                    if !fence_met(fence, value) {
                        return Err(next);
                    }
                    // (Its signal is behind flights on the host's queue,
                    // which this submission goes behind.)
                    passed_on_card(&next);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order) => {
                let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| more[i].host()).collect();
                if count >= most || lists.1.len() + runs.len() > most_lists || !crate::host::joinable(hosts(), &runs) {
                    return Err(next);
                }
            }
            Job::Joined(..) | Job::Present(..) | Job::Lists(..) => return Err(next),
        }
        let taken = std::mem::replace(self, Job::Wait(0, 0));
        let (queue, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, lists, order) => (queue, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, lists, order, parts, signals) => (queue, lists, order, parts, signals),
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals);
        Ok(run)
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        if !forced {
            passed_on_card(&self);
        }
        #[cfg(feature = "diagnostics")]
        if let Job::Value(wait) = &self {
            super::value_waits::went(wait, || {
                if forced {
                    "forced at a present"
                } else if wait.met() {
                    super::value_waits::MEMORY
                } else if crate::host::late_signal_meets(wait) {
                    "a fence's value signalled behind flights (ours)"
                } else if crate::host::late_met_known(wait) == Some(true) {
                    "a bottom-of-pipe write of a flight in the air (ours, the card's order)"
                } else {
                    "in memory, read back after the flights landed (ours, or their shaders)"
                }
            });
        }
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::Value(..) | Job::Lists(..) => {}
            Job::Run(queue, lists, order) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || format!("RUN submission of {} lists (its thread's)", order.len()));
                match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts),
                    None => drop(lists),
                }
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
                for (fence, value) in signals {
                    if !crate::host::late_signal(fence, value) {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
            Job::Signal(fence, value) => {
                if !crate::host::late_signal(fence, value) {
                    crate::fence::set(fence as This, value);
                }
            }
            Job::Present(texture, overlay, shown) => {
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    let over = overlay.as_ref().map(|(ov, ov_state)| {
                        let st = if *ov_state == u32::MAX { ov.state.load(Relaxed) } else { *ov_state };
                        (&ov.texture, st)
                    });
                    super::show_planes(&texture.texture, state, over, shown);
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        // (The mark was this submission's alone, and the moment.)
        crate::port_journal::set_mark(0);
        crate::texture::early::set_since(0);
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

static LANE: Lane<Job> = Lane::new();

/// Whether a queue may go past a wait for `fence` to reach `value`: it has,
/// or ([`crate::host::fence_gpu`]) the signal that gets it there was given
/// behind flights already on the host's queue, which what is sent from now
/// on runs behind.
fn fence_met(fence: usize, value: u64) -> bool {
    crate::fence::completed(fence as This) >= value
        || (crate::host::fence_gpu() && crate::host::late_signal_sent(fence, value))
}

/// Counts `job`, a wait that goes or is taken along, if it went because of
/// [`crate::host::fence_gpu`] alone.
fn passed_on_card(job: &Job) {
    if !super::waits() || !crate::host::fence_gpu() {
        return;
    }
    match job {
        &Job::Wait(fence, value) => {
            if crate::fence::completed(fence as This) < value && crate::host::late_signal_sent(fence, value) {
                STATS[ON_CARD].fetch_add(1, Relaxed);
            }
        }
        Job::Value(wait) => {
            if !wait.met() && crate::host::late_signal_meets(wait) {
                STATS[ON_CARD_VALUE].fetch_add(1, Relaxed);
            }
        }
        _ => {}
    }
}

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present.
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;
/// Waits passed because their fence's signal was behind flights already on
/// the host's queue ([`crate::host::fence_gpu`]), and memory values at a
/// fence's value passed so.
const ON_CARD: usize = 11;
const ON_CARD_VALUE: usize = 12;

/// Since the last frame-rate line: microseconds our thread stood idle, by
/// why ([`Lane::idle_why`]).
static IDLE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const IDLE_EMPTY: usize = 0;
const IDLE_TRANSLATING: usize = 1;
const IDLE_WAIT: usize = 2;
const IDLE_OTHER: usize = 3;

/// Since the last frame-rate line: microseconds of [`IDLE_WAIT`], by what
/// the oldest wait not met stood at ([`Lane::note_stall`]; [`STALL`] the
/// last found).
static STALLED: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static STALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(STALL_OTHER);
/// A fence wait whose signal was given behind flights already sent to the
/// host: it is set when they have landed.
const STALL_FENCE_SENT: usize = 0;
/// A fence wait whose signal is still in the line (not sent).
const STALL_FENCE_LINE: usize = 1;
/// A fence wait whose signal is in neither (not given yet, or the CPU's).
const STALL_FENCE_NONE: usize = 2;
/// A memory value at a fence's value whose signal was given behind flights.
const STALL_VALUE_SENT: usize = 3;
/// A memory value that flights in the air may write in a way not known
/// (their shaders): they land first.
const STALL_VALUE_FLIGHTS: usize = 4;
/// A memory value that a submission still in the line writes (a
/// bottom-of-pipe write, or a signal of a fence it is the value of).
const STALL_VALUE_LINE: usize = 5;
/// A memory value nothing known writes.
const STALL_VALUE_NONE: usize = 6;
/// Something else (lists being translated).
const STALL_OTHER: usize = 7;
/// A memory value that a list of a submission still being translated writes
/// (one of its lists translated already).
const STALL_VALUE_TRANSLATING: usize = 8;
/// A memory value nothing known writes, with submissions in the line whose
/// lists are not all translated yet: one of them may.
const STALL_VALUE_UNTRANSLATED: usize = 9;

/// Since the last frame-rate line: microseconds our thread did work that
/// folded entries stand for instead of standing idle ([`Work::help`]), and
/// of that those after which the line moved at once.
static HELP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
const HELP_US: usize = 0;
const HELP_MOVED_US: usize = 1;
/// Since the last frame-rate line ([`Work::split_front`]): submissions whose
/// translated front went ahead while the rest was translated, and the lists
/// that went ahead so.
static SPLITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
const SPLIT_CUTS: usize = 0;
const SPLIT_LISTS: usize = 1;
/// When the last frame-rate line was made (for its per-second numbers).
static LAST_LINE: Mutex<Option<Instant>> = Mutex::new(None);

/// `VICTORY_LANE_SPLIT=<n>` (off by default; `VICTORY_AB` can switch it):
/// when the thread that sends would stand idle and a queue's first entry is a
/// submission whose lists are being translated, the lists at its front that
/// are translated already are sent ahead of the rest ([`Lane::split_oldest`]),
/// when there are at least `n` of them ([`split_floor`]).
fn lane_split() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LANE_SPLIT") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LANE_SPLIT").ok().and_then(|v| v.trim().parse::<usize>().ok()).is_some_and(|n| n >= 1))
}

/// The fewest translated lists a front must have to be sent ahead: the value
/// of `VICTORY_LANE_SPLIT`, 4 if it gives none (as when only `VICTORY_AB`
/// switches it).
fn split_floor() -> usize {
    static FLOOR: OnceLock<usize> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("VICTORY_LANE_SPLIT").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n >= 1).unwrap_or(4)
    })
}

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(1))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(feature = "diagnostics")]
pub(super) fn leave() {
    LANE.wait_presents(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // Lists cut at their waits, or no waits at all (an integrated GPU's
        // default, `super::waits`): then nothing in the line is held for a
        // value, and fence waits never reach it. Without this the line, and
        // `VICTORY_THIN` with it, was off on the Ally, and the title's five
        // recording threads translated every call themselves (~100 ms a
        // frame each, x34).
        if !crate::host::late_free_present() || !(super::cuts() || !super::waits()) {
            tracing::warn!("VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_on_fast_cores("victory-submit");
            OURS.set(true);
            crate::host::lane_here();
            crate::chain::lane_here();
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Diagnostics (`VICTORY_VALUE_WAITS`): whether `jobs`, come into the line
/// (`translated`: unfolded once their lists were translated), write the
/// memory value the line stands at, at the bottom of the pipe.
#[cfg(feature = "diagnostics")]
fn writer_among(jobs: &[Job], translated: bool) {
    let Some(wait) = super::value_waits::stood_at() else {
        return;
    };
    let writes = jobs.iter().any(|job| match job {
        Job::Run(_, lists, order) => order.iter().any(|&i| crate::host::writes_at(lists[i].host(), &wait)),
        _ => false,
    });
    if writes {
        super::value_waits::writer_came(translated);
    }
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    #[cfg(feature = "diagnostics")]
    let _inside = super::value_waits::in_submit();
    let queue = this as usize;
    if crate::list::thin::on() {
        let recordings = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, Relaxed);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        let early = crate::texture::early::on().then(|| recordings.clone());
        let traced = crate::trace::on().then(|| recordings.clone());
        let number = LANE.push(queue, [Job::Lists(queue, recordings)]);
        if let Some(recordings) = traced {
            crate::list::thin::traced_submission(&recordings, number);
            crate::trace::instant("title Submit", &["&queue", "submission", "lists"], queue as u64, number, lists.len() as u64);
        }
        // `VICTORY_TEX_EARLY`: the textures of those translated already go to
        // be refreshed now; the others' once they are.
        if let Some(recordings) = early {
            crate::list::thin::submitted_early(&recordings);
        }
        room(before + 1);
        return;
    }
    let jobs = jobs_of(this, lists);
    #[cfg(feature = "diagnostics")]
    writer_among(&jobs, false);
    let early: Vec<_> = if crate::texture::early::on() {
        jobs.iter()
            .filter_map(|job| match job {
                Job::Run(_, lists, order) => Some(order.iter().map(|&i| lists[i].host())),
                _ => None,
            })
            .flatten()
            .flat_map(crate::host::list_textures)
            .collect()
    } else {
        Vec::new()
    };
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    let number = LANE.push(queue, jobs);
    crate::trace::instant("title Submit", &["&queue", "submission", "lists"], queue as u64, number, lists.len() as u64);
    crate::texture::early::queue(early);
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        #[cfg(feature = "diagnostics")]
        let _inside = super::value_waits::in_room();
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// What a submission of `lists` is in the line.
fn jobs_of(this: This, lists: &[This]) -> Vec<Job> {
    let queue = this as usize;
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, taken, order));
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(Job::Value));
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let fence = fence as usize;
    crate::trace::instant("title queue Signal", &["&queue", "&fence", "value"], this as u64, fence as u64, value);
    LANE.push_behind(this as usize, false, Job::Signal(fence, value), || {
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence as This, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    crate::trace::instant("title queue Wait", &["&queue", "&fence", "value"], this as u64, fence as u64, value);
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(this as usize, always, Job::Wait(fence as usize, value), || {});
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(
    this: This,
    texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    overlay: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    shown: super::Shown,
) {
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    LANE.push(this as usize, [Job::Present(texture, overlay, shown)]);
    #[cfg(feature = "diagnostics")]
    let _inside = super::value_waits::in_present();
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    LANE.wait_presents(frames_most());
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    super::value_waits::line(frames);
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms; threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (VICTORY_JOIN_PARTS)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames
    );
    let idle: Vec<f64> = IDLE.iter().map(|n| n.swap(0, Relaxed) as f64 / 1000.0 / frames).collect();
    tracing::info!(
        "the thread that sends submissions stood idle per frame: {:.1} ms with the line empty (waiting for the title), \
         {:.1} ms with a submission at its head whose lists were being translated, {:.1} ms at a fence wait or memory value \
         not met, {:.1} ms for something else",
        idle[IDLE_EMPTY],
        idle[IDLE_TRANSLATING],
        idle[IDLE_WAIT],
        idle[IDLE_OTHER],
    );
    let stalled: Vec<f64> = STALLED.iter().map(|n| n.swap(0, Relaxed) as f64 / 1000.0 / frames).collect();
    tracing::info!(
        "of that at waits, per frame: fence waits {:.1} ms for a signal behind flights sent to the host (not landed yet), \
         {:.1} ms for a signal still in the line, {:.1} ms for one not given yet; memory values {:.1} ms at a fence's value \
         signalled behind flights sent, {:.1} ms under flights' shader writes, {:.1} ms written by a submission still in the \
         line, {:.1} ms written by a submission whose lists are being translated, {:.1} ms written by nothing known \
         while submissions' lists are being translated (one may), {:.1} ms written by nothing known; {:.1} ms other; \
         waits passed on the card (VICTORY_FENCE_GPU={}) {:.1} fence, {:.1} memory value",
        stalled[STALL_FENCE_SENT],
        stalled[STALL_FENCE_LINE],
        stalled[STALL_FENCE_NONE],
        stalled[STALL_VALUE_SENT],
        stalled[STALL_VALUE_FLIGHTS],
        stalled[STALL_VALUE_LINE],
        stalled[STALL_VALUE_TRANSLATING],
        stalled[STALL_VALUE_UNTRANSLATED],
        stalled[STALL_VALUE_NONE],
        stalled[STALL_OTHER],
        u8::from(crate::host::fence_gpu()),
        s[ON_CARD] / frames,
        s[ON_CARD_VALUE] / frames,
    );
    let now = Instant::now();
    let since = LAST_LINE.lock().unwrap_or_else(|e| e.into_inner()).replace(now);
    let help: Vec<f64> = HELP.iter().map(|n| n.swap(0, Relaxed) as f64 / 1000.0).collect();
    if let Some(since) = since {
        let seconds = (now - since).as_secs_f64().max(1e-3);
        tracing::info!(
            "the thread that sends submissions translated lists it stood for, per second (VICTORY_LANE_HELPS={}): \
             {:.1} ms instead of standing idle, {:.1} ms of it followed at once by the line moving",
            u8::from(Job::helps()),
            help[HELP_US] / seconds,
            help[HELP_MOVED_US] / seconds,
        );
        let split: Vec<f64> = SPLITS.iter().map(|n| n.swap(0, Relaxed) as f64).collect();
        tracing::info!(
            "submissions sent in parts as their lists were translated, per second (VICTORY_LANE_SPLIT={}, at least {} \
             lists a front): {:.1} cut, {:.1} lists sent ahead of the rest of theirs ({:.1} a cut)",
            u8::from(Job::splits()),
            split_floor(),
            split[SPLIT_CUTS] / seconds,
            split[SPLIT_LISTS] / seconds,
            split[SPLIT_LISTS] / split[SPLIT_CUTS].max(1.0),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
        /// A submission whose lists are being translated: each is done when
        /// its flag is set; the whole is free to go when the fence has 1.
        Folded(Vec<(&'static str, Arc<std::sync::atomic::AtomicBool>)>, Log, usize),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Some((fence, value)),
                &T::Folded(_, _, fence) => Some((fence, 1)),
                _ => None,
            }
        }
        fn folded(&self) -> bool {
            matches!(self, T::Folded(..))
        }
        fn unfold(self) -> Vec<T> {
            match self {
                T::Folded(lists, log, _) => lists.into_iter().map(|(name, _)| T::Run(name, log.clone())).collect(),
                other => vec![other],
            }
        }
        fn splits() -> bool {
            SPLITS_HERE.get()
        }
        fn split_front(self) -> Result<(Vec<T>, T), T> {
            let (mut lists, log, fence) = match self {
                T::Folded(lists, log, fence) => (lists, log, fence),
                other => return Err(other),
            };
            let k = lists.iter().take_while(|(_, done)| done.load(Relaxed)).count();
            if k == 0 || k >= lists.len() {
                return Err(T::Folded(lists, log, fence));
            }
            let rest = lists.split_off(k);
            let front = lists.into_iter().map(|(name, _)| T::Run(name, log.clone())).collect();
            Ok((front, T::Folded(rest, log, fence)))
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..) | T::Folded(..))
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
                // (Unfolded before it goes.)
                T::Folded(..) => {}
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// What [`Work::mark_now`] and [`Work::mark_later`] give in a test.
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The marks submissions were done with, by name.
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
        /// What [`Work::splits`] gives in a test.
        static SPLITS_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// `VICTORY_LANE_SPLIT`: with nothing free to run, the translated front of
    /// a submission whose lists are being translated goes ahead, in its order,
    /// and the rest waits folded behind it; without the switch the whole waits.
    /// A list named on both sides is the real code's case (`Job`), not this.
    #[test]
    fn the_translated_front_of_a_submission_goes_ahead_when_the_line_would_stand() {
        use std::sync::atomic::AtomicBool;
        for split in [false, true] {
            SPLITS_HERE.set(split);
            let lane = Lane::new();
            let log: Log = Default::default();
            let f = fence();
            let flag = |done: bool| Arc::new(AtomicBool::new(done));
            let (a, b, c, d) = (flag(true), flag(true), flag(false), flag(true));
            let lists = vec![("a", a), ("b", b), ("c", c.clone()), ("d", d)];
            lane.push(1, [T::Folded(lists, log.clone(), f)]);
            lane.push(1, [T::Run("after", log.clone())]);
            look(&lane);
            if split {
                assert_eq!(*log.lock().unwrap(), ["a", "b"], "the translated front went ahead, the rest waits at c");
                // Nothing more is known: it stands again, uncut.
                look(&lane);
                assert_eq!(*log.lock().unwrap(), ["a", "b"]);
            } else {
                assert!(log.lock().unwrap().is_empty(), "the whole submission waits");
            }
            c.store(true, Relaxed);
            crate::fence::set(f as This, 1);
            look(&lane);
            assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "after"], "split {split}");
            assert_eq!(lane.lock().runs, 0, "the line's count of submissions came back to nothing (split {split})");
        }
        SPLITS_HERE.set(false);
    }

    /// Renderer port #7: a submission is done with the mark taken when it
    /// was put in the line, or, behind a wait of its queue, at least the one
    /// taken when that wait went (what is behind a wait may be written only
    /// before it is met); one taken along with others, the highest of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        // The wait is met later; what b reads may have been written just
        // before that.
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        // Another queue went past no wait; this one did, for good.
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        // Taken along: a met wait between two parts raises them both.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        // A present is no submission: it is told no mark.
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }
}
