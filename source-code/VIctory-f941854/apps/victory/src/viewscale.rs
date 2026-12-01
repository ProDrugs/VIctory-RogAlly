//! `fov*0.8` and `far*0.5` among the distance edits (`lodscale.rs`;
//! `VICTORY_FOV_SCALE`, `VICTORY_FAR_SCALE`): the main camera's field of view
//! and far clip, multiplied on their way to the view. Off unless asked for.
//!
//! What the title does (build b99f876b, read in its code on disk): every
//! frame title+0x4A247E0 takes the camera's final frame (its field of view
//! in degrees at +0x50, the near clip at +0x54 and the far clip at +0x58,
//! which title+0x1BCD9B0 works out just before) and calls title+0x874E80
//! with the game's view and that frame. That function copies the frame into
//! the view (the copy's field of view, view+0x790, is what the
//! level-of-detail update reads), builds the camera's matrix and calls the
//! projection (title+0x51D15D0: field of view, aspect, near, far; it takes
//! the tangent of half the field of view), in one of two ways, and keeps this
//! frame's values as the next frame's "before".
//!
//! Here that one call (title+0x4A24896) is pointed at a few instructions of
//! ours ([`stub`]), made beside the title's image: they multiply the frame's
//! field of view and far clip, call the title's function, and put the frame's
//! own values back. So the view, its projection, what is kept for the next
//! frame and what the level-of-detail update reads all get the same
//! multiplied values, and the camera's own frame is as the title left it (no
//! value of ours comes back to the camera).
//!
//! A narrower field of view (a factor under 1) puts less of the world in the
//! picture, which is less work; things look nearer, as through a zoom, and
//! the title's level-of-detail update raises its global scale for fields of
//! view under 45 degrees, as it does for its own zooms (title+0x3298360).
//! Cutscenes and aiming are multiplied too.
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

unsafe extern "system" {
    fn VirtualAlloc(addr: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
    fn VirtualProtect(addr: *mut u8, size: usize, protect: u32, old: *mut u32) -> i32;
    fn FlushInstructionCache(process: isize, addr: *const u8, size: usize) -> i32;
    fn GetCurrentProcess() -> isize;
    fn RtlAddFunctionTable(table: *const u8, count: u32, base: u64) -> u8;
}

const MEM_COMMIT_RESERVE: u32 = 0x3000;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const PAGE: usize = 0x1000;

/// A place in the title's code and the bytes this build has there.
struct Site {
    rva: usize,
    bytes: &'static [u8],
}

/// The call that hands the camera's frame to the view: `mov rcx,rsi`, `mov
/// rdx,rdi`, a store, `call title+0x874E80`.
const FRAME_CALL: Site = Site {
    rva: 0x4A2_4889,
    bytes: &[
        0x48, 0x89, 0xF1, 0x48, 0x89, 0xFA, 0x48, 0x89, 0x86, 0x70, 0x08, 0x00, 0x00, 0xE8, 0xE5,
        0x05, 0xE5, 0xFB,
    ],
};
/// Where that call's four displacement bytes are, and where the call ends.
const CALL_REL: usize = 0x4A2_4897;
const CALL_END: usize = 0x4A2_489B;
/// The function it calls (the frame applied to the view), by its first bytes.
const APPLY_FRAME: Site = Site {
    rva: 0x87_4E80,
    bytes: &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0x90, 0x01, 0x00, 0x00,
    ],
};
/// In it, the frame's far clip, field of view and near clip handed to the
/// projection (`[rdi+58h]`, `[rdi+50h]`, `[rdi+54h]`, then the call): what
/// tells which of the frame's floats is which.
const PROJECTION_CALL: Site = Site {
    rva: 0x87_556C,
    bytes: &[
        0xC5, 0xF9, 0x6E, 0x47, 0x58, 0xC5, 0xFA, 0x10, 0x4F, 0x50, 0xC5, 0xFA, 0x10, 0x5F, 0x54,
        0x48, 0x89, 0xD9, 0xC5, 0xF8, 0x28, 0xD6, 0xC6, 0x44, 0x24, 0x28, 0x00, 0xC5, 0xF9, 0x7E,
        0x44, 0x24, 0x20, 0xE8, 0x3E, 0xC0, 0x95, 0x04,
    ],
};

/// The least and the most the field of view and the far clip are multiplied by.
const FOV_RANGE: (f32, f32) = (0.4, 1.3);
const FAR_RANGE: (f32, f32) = (0.05, 4.0);

/// In our data page: the two factors, the title's function, and what
/// describes [`stub`] to whoever walks the stack.
const AT_FOV: usize = 0x00;
const AT_FAR: usize = 0x04;
const AT_TARGET: usize = 0x08;
const AT_FUNCTION: usize = 0x10;
const AT_UNWIND: usize = 0x20;

/// `push rbx`, `sub rsp,30h`: version 1, a prologue of 5 bytes, two codes
/// (at 5: 0x30 bytes taken; at 1: rbx pushed).
const UNWIND: [u8; 8] = [0x01, 0x05, 0x02, 0x00, 0x05, 0x52, 0x01, 0x30];

/// Our instructions, for a place `code` with the data page at `data`
/// (both addresses; the data within 2 GiB of the code):
///
/// ```text
/// push rbx / sub rsp,30h / mov rbx,rdx                    the frame
/// mov eax,[rbx+50h] / mov [rsp+20h],eax                   its field of view, kept
/// mov eax,[rbx+58h] / mov [rsp+24h],eax                   its far clip, kept
/// vmovss xmm0,[rbx+50h] / vmulss xmm0,xmm0,[fov] / vmovss [rbx+50h],xmm0
/// vmovss xmm0,[rbx+58h] / vmulss xmm0,xmm0,[far] / vmovss [rbx+58h],xmm0
/// call [target]                                           the title's function (rcx, rdx as they came)
/// mov ecx,[rsp+20h] / mov [rbx+50h],ecx                   put back
/// mov ecx,[rsp+24h] / mov [rbx+58h],ecx
/// add rsp,30h / pop rbx / ret
/// ```
fn stub(code: u64, data: u64) -> Vec<u8> {
    let mut s: Vec<u8> = Vec::with_capacity(96);
    // The displacement of an operand at `data + at`, from the end of the
    // instruction it closes (four bytes on from here).
    let rel = |s: &Vec<u8>, at: usize| -> [u8; 4] {
        let from = code + s.len() as u64 + 4;
        ((data + at as u64).wrapping_sub(from) as i64 as i32).to_le_bytes()
    };
    s.extend([0x53]);
    s.extend([0x48, 0x83, 0xEC, 0x30]);
    s.extend([0x48, 0x89, 0xD3]);
    s.extend([0x8B, 0x43, 0x50, 0x89, 0x44, 0x24, 0x20]);
    s.extend([0x8B, 0x43, 0x58, 0x89, 0x44, 0x24, 0x24]);
    for (field, cell) in [(0x50u8, AT_FOV), (0x58u8, AT_FAR)] {
        s.extend([0xC5, 0xFA, 0x10, 0x43, field]);
        s.extend([0xC5, 0xFA, 0x59, 0x05]);
        let d = rel(&s, cell);
        s.extend(d);
        s.extend([0xC5, 0xFA, 0x11, 0x43, field]);
    }
    s.extend([0xFF, 0x15]);
    let d = rel(&s, AT_TARGET);
    s.extend(d);
    s.extend([0x8B, 0x4C, 0x24, 0x20, 0x89, 0x4B, 0x50]);
    s.extend([0x8B, 0x4C, 0x24, 0x24, 0x89, 0x4B, 0x58]);
    s.extend([0x48, 0x83, 0xC4, 0x30]);
    s.extend([0x5B, 0xC3]);
    s
}

/// Our data page once the call is ours (0: it is not).
static DATA: AtomicUsize = AtomicUsize::new(0);

/// The factors for the field of view and the far clip from now on (1: the
/// title's own), kept in their ranges. Nothing before [`install`].
pub(crate) fn set(fov: f32, far: f32) {
    let data = DATA.load(Relaxed);
    if data == 0 {
        return;
    }
    let (fov, far) = (kept(fov, FOV_RANGE), kept(far, FAR_RANGE));
    // SAFETY: two floats of our own page, which lives as long as the process;
    // the title's thread reads each with one instruction.
    unsafe {
        ((data + AT_FOV) as *mut f32).write_volatile(fov);
        ((data + AT_FAR) as *mut f32).write_volatile(far);
    }
    static SAID: std::sync::Mutex<(u32, u32)> = std::sync::Mutex::new((0, 0));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said != (fov.to_bits(), far.to_bits()) {
        *said = (fov.to_bits(), far.to_bits());
        tracing::info!(
            "the main camera's field of view is multiplied by {fov} and its far clip by {far} (fov*, far* in the \
             distance edits)"
        );
    }
}

/// A factor in its range; what is no number of use is 1.
fn kept(factor: f32, (least, most): (f32, f32)) -> f32 {
    if factor.is_finite() && factor > 0.0 {
        factor.clamp(least, most)
    } else {
        1.0
    }
}

/// Two pages beside the title's image (`base`, `size` bytes), the first for
/// instructions, the second for data: within reach of a call's 32-bit
/// displacement from anywhere in the image.
fn pages_near(base: usize, size: usize) -> Option<*mut u8> {
    const STEP: usize = 0x1_0000;
    let mut at = (base + size + STEP - 1) & !(STEP - 1);
    // (The first gigabyte past the image.)
    for _ in 0..0x4000 {
        // SAFETY: a plain request for memory at a place of our choosing; null if it is taken.
        let got =
            unsafe { VirtualAlloc(at as *mut u8, 2 * PAGE, MEM_COMMIT_RESERVE, PAGE_READWRITE) };
        if !got.is_null() {
            return Some(got);
        }
        at += STEP;
    }
    None
}

/// Points the title's call at our instructions, if this is the build the
/// offsets are of. Before the title runs; once. Returns whether it is done.
pub(crate) fn install(base: usize, size: usize) -> bool {
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, Relaxed) {
        return DATA.load(Relaxed) != 0;
    }
    let matches = |site: &Site| {
        site.rva + site.bytes.len() <= size
            // SAFETY: inside the mapped image (checked just before).
            && unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, site.bytes.len()) } == site.bytes
    };
    if ![&FRAME_CALL, &APPLY_FRAME, &PROJECTION_CALL]
        .into_iter()
        .all(matches)
    {
        tracing::warn!(
            "field of view (fov*, far*): not the build these offsets are for; left alone"
        );
        return false;
    }
    let Some(code) = pages_near(base, size) else {
        tracing::warn!(
            "field of view (fov*, far*): no memory beside the title's image; left alone"
        );
        return false;
    };
    let data = code as usize + PAGE;
    let instructions = stub(code as u64, data as u64);
    let displacement = (code as usize as i64) - ((base + CALL_END) as i64);
    let Ok(displacement) = i32::try_from(displacement) else {
        tracing::warn!(
            "field of view (fov*, far*): our instructions are out of the call's reach; left alone"
        );
        return false;
    };
    // SAFETY: our two fresh pages (writable); then four bytes of the title's
    // code, checked above, changed before any of its threads runs and made
    // writable only for that.
    unsafe {
        std::ptr::copy_nonoverlapping(instructions.as_ptr(), code, instructions.len());
        ((data + AT_FOV) as *mut f32).write(1.0);
        ((data + AT_FAR) as *mut f32).write(1.0);
        ((data + AT_TARGET) as *mut u64).write((base + APPLY_FRAME.rva) as u64);
        // Where our instructions begin and end and what describes them, as
        // offsets from the first page.
        let function = [0u32, instructions.len() as u32, (PAGE + AT_UNWIND) as u32];
        std::ptr::copy_nonoverlapping(
            function.as_ptr().cast::<u8>(),
            (data + AT_FUNCTION) as *mut u8,
            12,
        );
        std::ptr::copy_nonoverlapping(UNWIND.as_ptr(), (data + AT_UNWIND) as *mut u8, UNWIND.len());
        let mut old = 0;
        if VirtualProtect(code, PAGE, PAGE_EXECUTE_READ, &mut old) == 0 {
            tracing::warn!(
                "field of view (fov*, far*): our instructions could not be made to run; left alone"
            );
            return false;
        }
        FlushInstructionCache(GetCurrentProcess(), code, PAGE);
        if RtlAddFunctionTable((data + AT_FUNCTION) as *const u8, 1, code as u64) == 0 {
            tracing::warn!(
                "field of view (fov*, far*): our instructions are not known to stack walks"
            );
        }
        let at = (base + CALL_REL) as *mut u8;
        if VirtualProtect(at, 4, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            tracing::warn!(
                "field of view (fov*, far*): the title's call could not be written; left alone"
            );
            return false;
        }
        std::ptr::copy_nonoverlapping(displacement.to_le_bytes().as_ptr(), at, 4);
        VirtualProtect(at, 4, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at, 4);
    }
    DATA.store(data, Relaxed);
    tracing::info!(
        at = format_args!("{:#x}", code as usize),
        "the camera's frame goes to the view through us (fov*, far* in the distance edits; both 1 until asked)"
    );
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The instructions, byte for byte but for the three displacements.
    #[test]
    fn the_instructions_are_as_written() {
        let (code, data) = (0x1_4B07_0000u64, 0x1_4B07_1000u64);
        let s = stub(code, data);
        assert_eq!(s.len(), 84);
        let fixed: [(usize, &[u8]); 7] = [
            (0, &[0x53, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x89, 0xD3]),
            (
                8,
                &[
                    0x8B, 0x43, 0x50, 0x89, 0x44, 0x24, 0x20, 0x8B, 0x43, 0x58, 0x89, 0x44, 0x24,
                    0x24,
                ],
            ),
            (22, &[0xC5, 0xFA, 0x10, 0x43, 0x50, 0xC5, 0xFA, 0x59, 0x05]),
            (
                35,
                &[
                    0xC5, 0xFA, 0x11, 0x43, 0x50, 0xC5, 0xFA, 0x10, 0x43, 0x58, 0xC5, 0xFA, 0x59,
                    0x05,
                ],
            ),
            (53, &[0xC5, 0xFA, 0x11, 0x43, 0x58, 0xFF, 0x15]),
            (
                64,
                &[
                    0x8B, 0x4C, 0x24, 0x20, 0x89, 0x4B, 0x50, 0x8B, 0x4C, 0x24, 0x24, 0x89, 0x4B,
                    0x58,
                ],
            ),
            (78, &[0x48, 0x83, 0xC4, 0x30, 0x5B, 0xC3]),
        ];
        for (at, bytes) in fixed {
            assert_eq!(&s[at..at + bytes.len()], bytes, "at {at}");
        }
        // Each displacement, from the end of its instruction, names its cell.
        let named = |at: usize| {
            let d = i32::from_le_bytes(s[at..at + 4].try_into().unwrap());
            (code + at as u64 + 4).wrapping_add(d as i64 as u64)
        };
        assert_eq!(named(31), data + AT_FOV as u64);
        assert_eq!(named(49), data + AT_FAR as u64);
        assert_eq!(named(60), data + AT_TARGET as u64);
    }

    /// The data page may lie under the instructions as well as over them.
    #[test]
    fn displacements_go_both_ways() {
        let (code, data) = (0x7FF6_0000_2000u64, 0x7FF6_0000_1000u64);
        let s = stub(code, data);
        let d = i32::from_le_bytes(s[31..35].try_into().unwrap());
        assert!(d < 0);
        assert_eq!((code + 35).wrapping_add(d as i64 as u64), data);
    }

    /// The prologue the stack walk is told of is the one the instructions have.
    #[test]
    fn the_prologue_is_described() {
        let s = stub(0x1000, 0x2000);
        // push rbx (1 byte), sub rsp,30h (4 bytes): 5 in all.
        assert_eq!(&s[..5], [0x53, 0x48, 0x83, 0xEC, 0x30]);
        assert_eq!(UNWIND[1], 5);
        // 0x30 bytes = (5 + 1) * 8, taken by the instruction that ends at 5; rbx (3) pushed by the one that ends at 1.
        assert_eq!(UNWIND[4..], [0x05, (5 << 4) | 2, 0x01, 3 << 4]);
        // And what it takes is given back before the return.
        assert_eq!(&s[78..], [0x48, 0x83, 0xC4, 0x30, 0x5B, 0xC3]);
    }

    #[test]
    fn factors_stay_in_their_ranges() {
        assert_eq!(kept(0.8, FOV_RANGE), 0.8);
        assert_eq!(kept(0.1, FOV_RANGE), 0.4);
        assert_eq!(kept(9.0, FOV_RANGE), 1.3);
        assert_eq!(kept(f32::NAN, FOV_RANGE), 1.0);
        assert_eq!(kept(-1.0, FAR_RANGE), 1.0);
        assert_eq!(kept(0.0, FAR_RANGE), 1.0);
        assert_eq!(kept(0.01, FAR_RANGE), 0.05);
    }

    /// Before the call is ours, setting factors does nothing (and does not fault).
    #[test]
    fn nothing_is_written_before_the_call_is_ours() {
        if DATA.load(Relaxed) == 0 {
            set(0.5, 0.5);
        }
    }
}
