//! Diagnostics: when each submission began and ended on the card, for the
//! trace (`crate::trace`). A ring of lists made ahead, each a timestamp and
//! its way into memory the PC reads; a place is read back when it comes
//! round again (some hundreds of submissions later: long run), and the rest
//! when the window closes.

use std::sync::{Mutex, OnceLock};

use windows::core::Interface;

use super::*;

/// Submissions in the ring.
const RING: usize = 512;

struct Ring {
    /// The first half the lists that go ahead, then those that go behind.
    lists: Vec<ID3D12CommandList>,
    /// The mapping of what they write, a tick count each.
    back: usize,
    _kept: (ID3D12CommandAllocator, ID3D12QueryHeap, ID3D12Resource),
    next: usize,
    /// Per place: the host fence value signalled behind its submission, and
    /// its lists (0: not used).
    sent: Vec<(u64, u64)>,
}

// SAFETY: free-threaded objects, and a mapping only read behind the lock.
unsafe impl Send for Ring {}

static RING_MADE: OnceLock<Option<Mutex<Ring>>> = OnceLock::new();

fn ring() -> Option<std::sync::MutexGuard<'static, Ring>> {
    Some(RING_MADE.get()?.as_ref()?.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Makes the lists, before the window opens.
pub(crate) fn trace_card_ready() {
    let Some(host) = host() else {
        return;
    };
    RING_MADE.get_or_init(|| match host.make_trace_ring() {
        Ok(ring) => Some(Mutex::new(ring)),
        Err(e) => {
            tracing::warn!(error = %e, "the trace is without the card's times");
            None
        }
    });
}

/// The card's clock and the PC's at one moment, and the card's ticks a second.
pub(crate) fn trace_calibration() -> Option<crate::trace::Calibration> {
    let host = host()?;
    let (mut card, mut pc) = (0, 0);
    // SAFETY: plain queries.
    unsafe {
        host.queue.GetClockCalibration(&mut card, &mut pc).ok()?;
        Some((card, pc, host.queue.GetTimestampFrequency().ok()?))
    }
}

/// Reads place `at` if a submission used it and the card wrote both stamps.
fn harvest(ring: &mut Ring, at: usize) {
    let (fence, lists) = std::mem::take(&mut ring.sent[at]);
    // SAFETY: the mapping holds two tick counts a place.
    let (from, to) = unsafe {
        let p = ring.back as *mut u64;
        let read = (p.add(at).read_volatile(), p.add(RING + at).read_volatile());
        p.add(at).write_volatile(0);
        p.add(RING + at).write_volatile(0);
        read
    };
    if fence != 0 && from != 0 && to >= from {
        crate::trace::card(from, to, fence, lists);
    }
}

/// The place of the next submission's stamps and the lists that go ahead of
/// and behind it, if the trace records.
pub(super) fn take() -> Option<(usize, ID3D12CommandList, ID3D12CommandList)> {
    if !crate::trace::on() {
        return None;
    }
    let mut ring = ring()?;
    let at = ring.next;
    ring.next = (at + 1) % RING;
    harvest(&mut ring, at);
    Some((at, ring.lists[at].clone(), ring.lists[RING + at].clone()))
}

/// The submission at `at` was sent, signalled with `fence`.
pub(super) fn sent(at: usize, fence: u64, lists: usize) {
    if let Some(mut ring) = ring() {
        ring.sent[at] = (fence, lists as u64);
    }
}

/// The window closed: what is left is read.
pub(crate) fn trace_card_flush() {
    if let Some(mut ring) = ring() {
        for at in 0..RING {
            harvest(&mut ring, at);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What goes ahead of and behind a submission says when it ran, placed
    /// on the PC's clock inside the time from its sending to the wake-up
    /// behind it, whatever the driver's calibration says.
    #[test]
    fn a_submission_is_placed_between_its_sending_and_its_end() {
        let Some(host) = host() else {
            return;
        };
        trace_card_ready();
        let Some(mut ring) = ring() else {
            return;
        };
        let (ahead, behind) = (ring.lists[3].clone(), ring.lists[RING + 3].clone());
        let before = trace_calibration();
        let sent = crate::trace::ticks();
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            *submitted += 1;
            unsafe {
                host.queue.ExecuteCommandLists(&[Some(ahead), Some(behind)]);
                host.queue.Signal(&host.fence, *submitted).unwrap();
                host.fence.SetEventOnCompletion(*submitted, host.event).unwrap();
                WaitForSingleObject(host.event, INFINITE);
            }
        }
        let done = crate::trace::ticks();
        std::thread::sleep(std::time::Duration::from_millis(150));
        let after = trace_calibration();
        let p = ring.back as *mut u64;
        // SAFETY: inside the mapping; the card has run the lists.
        let (from, to) = unsafe {
            let read = (p.add(3).read_volatile(), p.add(RING + 3).read_volatile());
            p.add(3).write_volatile(0);
            p.add(RING + 3).write_volatile(0);
            read
        };
        ring.sent[3] = (0, 0);
        assert!(from != 0 && to >= from, "not run: {from} {to}");
        let placing = crate::trace::card_placing(&[(from, to, 1)], &[(1, sent)], &[(1, done)], before, after).unwrap();
        let (a, b) = (placing.place(from), placing.place(to));
        // (A tenth of a millisecond for the calls' own times.)
        let near = crate::trace::ticks_per_second() / 10_000;
        assert!(a + near >= sent && b <= done + near && a <= b, "{sent} {a} {b} {done} {placing:?}");
    }
}

impl Host {
    fn make_trace_ring(&self) -> windows::core::Result<Ring> {
        let back = self.read_back_buffer(16 * RING as u64).ok_or_else(windows::core::Error::empty)?;
        // SAFETY: plain object creation; lists of one allocator recorded one
        // after the other; a fresh mapping of that size.
        unsafe {
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data))?;
            std::ptr::write_bytes(data.cast::<u8>(), 0, 16 * RING);
            let mut heap: Option<ID3D12QueryHeap> = None;
            self.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: 2 * RING as u32,
                    NodeMask: 0,
                },
                &mut heap,
            )?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let mut lists = Vec::with_capacity(2 * RING);
            for at in 0..2 * RING as u32 {
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
                list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at, 1, &back, u64::from(at) * 8);
                list.Close()?;
                lists.push(list.cast()?);
            }
            Ok(Ring {
                lists,
                back: data as usize,
                _kept: (allocator, heap, back),
                next: 0,
                sent: vec![(0, 0); RING],
            })
        }
    }
}
