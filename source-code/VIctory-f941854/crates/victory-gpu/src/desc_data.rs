//! Descriptors as data, stage 1 (`VICTORY_DESC_DATA=1`, off by default):
//! the constant buffers of a draw's tables are found by the shader itself,
//! out of the title's own records, and the host does nothing for them at the
//! draw. The design, the later stages and what a run should show are in
//! `notes/desc-data.md`.
//!
//! What the layer did: a table that holds a constant buffer was made afresh
//! for the draw in dynamic slots of the host's heap ([`crate::draw`]'s
//! tables): every record of it looked up and its view made or copied (some
//! 85,000 slots a heavy frame on the Ally, run x234), and each constant
//! buffer copied out of title memory into upload memory on 256 bytes with a
//! view of the copy (15,400 a frame), since the host wants constant buffers on
//! 256 bytes and the console gives them on 16.
//!
//! What is done here instead, where it can be: the record the layer wrote for
//! a constant buffer view names it whole (address and size,
//! `descriptor::constant_words`); the title copies records into its tables as
//! bytes; and with renderer port 1 (`VICTORY_PORT_CONSTANTS=1`) the title's
//! graphics memory below 4 GiB, where its constants and its tables lie, is
//! the card's to read in place. So every view heap keeps two raw views in the
//! slots below its null slot (`victory_shader::emit::data_slots`): one of
//! that memory in place, whole, and one of the heap's own records. A shader
//! translated with the switch reads the record at the table's offset and the
//! constants at the address in it. The table keeps the title's own offset
//! (with `victory_shader::emit::DATA_TABLE` set in its word), its other
//! entries are brought up to date in the title's own slots like those of a
//! table without constants, and nothing is made, copied or searched for.
//!
//! Per table and draw, [`State::tables`](crate::draw) asks [`ready`] and
//! looks at the records of the table's constant buffers: a table is left to
//! the shader only if every one of them is such a record of bytes inside the
//! memory in place (and the shader said it reads them no other way). Any
//! other table is made afresh as before, and such a shader reads its constant
//! buffers through the raw twins of the fresh slots, which
//! `HostHeap::constant_at` makes raw views of the same bytes (the copy's, or
//! with renderer port 5 the title's in place).
//!
//! What it assumes, beyond renderer port 1's own assumptions: a table's
//! records are in the title's heap, unchanged, when the card runs the draw,
//! as its constants must be already (the title waits on its fences before it
//! writes either again; on the console the shader reads both then). A table
//! made afresh was a copy taken while the list was recorded.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::descriptor::host::HostHeap;

/// Whether the switch is on: the shaders' side
/// (`victory_shader::emit::desc_data`) and the host's follow the same one.
pub(crate) fn on() -> bool {
    victory_shader::emit::desc_data()
}

/// Title memory in place as one buffer, for the first of the two slots.
struct Memory {
    start: u64,
    end: u64,
    buffer: ID3D12Resource,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// [`MEMORY`]'s start and end (both 0: none), for the look every draw takes.
static BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Numbers the memories there have been (from 1): a heap's two views are of
/// the one they were made for.
static GENERATION: AtomicU64 = AtomicU64::new(1);

/// The host refused the buffer over the memory in place: not asked again.
static REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Why a table with constant buffers was not left to its shader.
#[derive(Clone, Copy)]
pub(crate) enum Not {
    /// The shader reads one of its constant buffers another way.
    Shader = 2,
    /// No memory in place holds the constants (renderer port 1 off, or
    /// constants elsewhere).
    Memory = 3,
    /// The heap's records are not the card's to read, or the heap has no
    /// room for the two views.
    Heap = 4,
    /// A record that names no constant buffer whole.
    Record = 5,
    /// The table's entries are picked by a root constant.
    Indexed = 6,
}

/// Since the last line: tables left to their shaders, their constant
/// buffers; then tables made afresh, by [`Not`].
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// A table was left to its shader, with `constants` constant buffers.
pub(crate) fn left(constants: u64) {
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(constants, Relaxed);
}

/// A table with constant buffers was made afresh.
pub(crate) fn not(why: Not) {
    STATS[why as usize].fetch_add(1, Relaxed);
}

/// The two views of `host`, the host heap of the title heap whose records
/// begin at `records` and take `bytes` bytes, made if they are not; `near`:
/// the address of a constant buffer the draw reads, which says where the
/// memory in place is the first time. Gives the title addresses the first
/// view begins and ends at, or why there is none.
pub(crate) fn ready(host: &HostHeap, records: u64, bytes: u64, near: u64) -> Result<(u64, u64), Not> {
    let generation = GENERATION.load(Relaxed);
    match host.data_views(generation) {
        Some(true) => {
            let bounds = (BOUNDS[0].load(Relaxed), BOUNDS[1].load(Relaxed));
            // (Forgotten between the two looks: not this draw.)
            return if bounds.1 != 0 { Ok(bounds) } else { Err(Not::Memory) };
        }
        Some(false) => return Err(Not::Heap),
        None => {}
    }
    let Some((region, heap)) = victory_shader::emit::data_slots() else {
        return Err(Not::Heap);
    };
    // (Every draw comes here while there is none: no lock for that.)
    if BOUNDS[1].load(Relaxed) == 0 && (REFUSED.load(Relaxed) || crate::port::region_holding(near).is_none()) {
        return Err(Not::Memory);
    }
    let mut memory = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    if memory.is_none() {
        *memory = open(near);
    }
    let Some(m) = memory.as_ref() else {
        return Err(Not::Memory);
    };
    // (Under the lock: `forgotten` takes it before it changes the number.)
    let generation = GENERATION.load(Relaxed);
    let made = views(host, m, (region, heap), records, bytes);
    host.data_views_made(generation, made);
    if made { Ok((m.start, m.end)) } else { Err(Not::Heap) }
}

/// One buffer over the whole stretch of the title's graphics memory in place
/// that holds `near`.
fn open(near: u64) -> Option<Memory> {
    if REFUSED.load(Relaxed) {
        return None;
    }
    let (start, end) = crate::port::region_holding(near)?;
    let host = crate::host::host()?;
    match crate::port::place_in(&host.device, start, end - start) {
        Ok(placed) if placed.bias == 0 => {
            crate::host::name(&placed.buffer, || "title memory in place, whole (descriptors as data)".to_owned());
            tracing::info!(
                start = format_args!("{start:#x}"),
                bytes = end - start,
                "descriptors as data (VICTORY_DESC_DATA=1): one view of the title's graphics memory in place; shaders find the constant buffers of tables in it by the title's records"
            );
            BOUNDS[0].store(start, Relaxed);
            BOUNDS[1].store(end, Relaxed);
            Some(Memory { start, end, buffer: placed.buffer })
        }
        Ok(_) => None,
        Err((_, why)) => {
            REFUSED.store(true, Relaxed);
            tracing::warn!(start = format_args!("{start:#x}"), why, "descriptors as data: no buffer over the memory in place; tables are made afresh as before");
            None
        }
    }
}

/// Makes the two views in `slots` of `host`; false if the heap has no room
/// for them or its records are not the card's to read.
fn views(host: &HostHeap, m: &Memory, slots: (u32, u32), records: u64, bytes: u64) -> bool {
    if !host.data_slots_kept(slots) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("descriptors as data: a view heap without the two slots kept for it; its tables are made afresh as before"));
        return false;
    }
    let inside = m.start <= records && records.checked_add(bytes).is_some_and(|end| end <= m.end);
    // (A raw view begins on 16 bytes of its buffer.)
    if inside && (records - m.start).is_multiple_of(16) {
        host.raw_at(slots.0, &m.buffer, 0, m.end - m.start);
        host.raw_at(slots.1, &m.buffer, records - m.start, bytes);
        host.data_keep(m.buffer.clone(), None);
        tracing::info!(
            records = format_args!("{records:#x}"),
            bytes,
            "descriptors as data: a view heap's records lie in the memory in place; its tables' constant buffers are left to the shaders"
        );
        return true;
    }
    // The heap's memory elsewhere in the title's graphics memory: a buffer
    // of its own over it.
    let placed = crate::port::wanted(records, bytes)
        .then(|| crate::host::host())
        .flatten()
        .and_then(|h| crate::port::place_in(&h.device, records, bytes).ok())
        .filter(|placed| placed.bias.is_multiple_of(16));
    match placed {
        Some(placed) => {
            host.raw_at(slots.0, &m.buffer, 0, m.end - m.start);
            host.raw_at(slots.1, &placed.buffer, placed.bias, bytes);
            host.data_keep(m.buffer.clone(), Some(placed.buffer));
            tracing::info!(
                records = format_args!("{records:#x}"),
                bytes,
                "descriptors as data: a view heap's records in place in a buffer of their own; its tables' constant buffers are left to the shaders"
            );
            true
        }
        None => {
            tracing::warn!(
                records = format_args!("{records:#x}"),
                bytes,
                memory = format_args!("{:#x}..{:#x}", m.start, m.end),
                "descriptors as data: a view heap's records are not in the title's graphics memory in place; its tables are made afresh as before (stage 2: a copy of the records on the card)"
            );
            false
        }
    }
}

/// The title maps other pages at `[at, end)`: a memory in place over them is
/// forgotten, and no table is left to a shader until another is opened. The
/// buffer lives until the submissions that may read it have run.
pub(crate) fn forgotten(at: u64, end: u64) {
    if BOUNDS[1].load(Relaxed) <= at || BOUNDS[0].load(Relaxed) >= end {
        return;
    }
    let mut memory = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    BOUNDS[1].store(0, Relaxed);
    BOUNDS[0].store(0, Relaxed);
    GENERATION.fetch_add(1, Relaxed);
    if let Some(m) = memory.take() {
        tracing::warn!(start = format_args!("{:#x}", m.start), "descriptors as data: the memory in place was mapped anew by the title; tables are made afresh until it is opened again");
        crate::host::retire_resource(m.buffer);
    }
}

/// For the frame-rate line.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "descriptors as data (VICTORY_DESC_DATA=1) per frame: {:.0} tables with {:.0} constant buffers left to their shaders (no fresh table, no view, no copy); \
         {:.0} made afresh as before: {:.0} whose shader reads a constant buffer another way, {:.0} with no memory in place for the constants, {:.0} whose heap's \
         records the card cannot read, {:.0} with a record that names no constant buffer whole there, {:.0} picked by a root constant; memory in place {:#x}..{:#x}",
        s[0],
        s[1],
        s[2..].iter().sum::<f64>(),
        s[2],
        s[3],
        s[4],
        s[5],
        s[6],
        BOUNDS[0].load(Relaxed),
        BOUNDS[1].load(Relaxed),
    );
}

/// Whether `[address, address + size)` is a constant buffer a shader can
/// read out of memory in place `[start, end)`: inside it, and on 4 bytes (a
/// raw view is read in dwords).
pub(crate) fn inside(address: u64, size: u32, (start, end): (u64, u64)) -> bool {
    address.is_multiple_of(4) && start <= address && address.checked_add(u64::from(size)).is_some_and(|last| last <= end)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A constant buffer is left to the shader only whole inside the memory
    /// in place, on a dword.
    #[test]
    fn only_constants_whole_inside_the_memory_are_left_to_the_shader() {
        let memory = (0x18c1_0000, 0x2451_0000);
        assert!(inside(0x18c1_0000, 256, memory));
        assert!(inside(0x2450_ff00, 256, memory));
        assert!(!inside(0x2450_ff10, 256, memory));
        assert!(!inside(0x18c0_fff0, 256, memory));
        assert!(!inside(0x18c1_0002, 16, memory));
        assert!(!inside(u64::MAX - 3, 16, memory));
    }

    /// The records the layer writes are the ones the shaders are translated
    /// to read (`victory_shader::emit::RECORD_*`).
    #[test]
    fn the_shaders_read_the_records_the_layer_writes() {
        use victory_shader::emit::{RECORD_CONSTANT, RECORD_CONSTANT_MASK, RECORD_SIZE_SHIFT, RECORD_TAG};
        assert_eq!(crate::descriptor::VIEW_TAG, RECORD_TAG);
        for (address, size) in [(0x1971_0040u64, 28u32), (0x2450_ff00, 256), (0x1971_0000, 16 << 10), (0x1971_0000, 0x3f_ff00), (0xffff_fff0, 16)] {
            let [tag, low, high] = crate::descriptor::constant_record(address, size).expect("a record names it whole");
            assert_eq!(tag, RECORD_TAG);
            assert_eq!(high & RECORD_CONSTANT_MASK, RECORD_CONSTANT, "{address:#x}");
            assert_eq!(u64::from(low), address);
            // The size as the shader takes it out.
            let code = high >> RECORD_SIZE_SHIFT & 0x7fff;
            let bytes = if code & 1 << 14 != 0 { (code & 0x3fff) << 8 } else { code & 0x3fff };
            assert_eq!(bytes, size, "{address:#x}");
            assert_eq!(crate::descriptor::constant_named([tag, low, high]), Some((address, size)));
        }
        // An address from 4 GiB on is no record a shader takes as data.
        let [_, _, high] = crate::descriptor::constant_record(0x1_0000_0000, 64).expect("a record names it whole");
        assert_ne!(high & RECORD_CONSTANT_MASK, RECORD_CONSTANT);
        // Nor is a table entry's record.
        assert_eq!(crate::descriptor::constant_named([RECORD_TAG, 7, 1]), None);
    }
}
