//! The card's own memory, counted apart from the PC's
//! (`VICTORY_TEXTURE_DEDICATED_MB=<megabytes left free>`; off by default).
//!
//! On a PC whose graphics chip takes its memory from the PC's RAM (the ROG
//! Xbox Ally X: 8 GB set aside for the chip, 16 GB left to Windows), DXGI
//! counts two kinds of the card's memory as one: what lies in the 8 GB set
//! aside, and what lies in Windows' RAM and is only shared with the card
//! ("the card: 7530 MB in use of a budget of 15247 MB", run x301). They are
//! not alike. What the CPU maps lies in Windows' RAM (the windows of title
//! memory, staging), and that RAM is what runs out; what the CPU never maps
//! lies in the 8 GB (`sparse.rs` `where_memory_lives`), and the host copies of
//! textures the title fills are of that kind.
//!
//! Their limit was one number (`VICTORY_TEXTURE_BUDGET_MB`, 800 on the Ally),
//! set while both kinds were counted together. In x301 it stood full all
//! run: 8,418 copies in 808 MB, 28,034 of the title's textures without one
//! and drawn as the neutral gray (the player's whole skin in a cutscene,
//! frames 4080 and 4560), 4,202 passes turned away, while 4.4 GB of the 8 GB
//! stood unused (3,634 MB in use by every process, read beside x304).
//!
//! With the switch the texture queue goes past its fixed limit while the
//! card's own memory has room ([`room`]): what the system says is in use of
//! it, by every process (the performance counter `GPU Adapter Memory`,
//! `Dedicated Usage`, of the host device's adapter, asked four times a second
//! on a thread of its own), and what the queue has made since that was asked,
//! stay under its size less the switch's megabytes. Those are left for
//! everything else that goes there with no room test: render targets, the
//! card sides of buffers, other programs. The copies past the fixed limit are
//! also left out of what the memory brake takes for the card's memory in use
//! (`crate::brake`, `crate::resource::past_fixed_limit`): its lines stand for
//! the PC's RAM.
//!
//! Without the counter (an older system, the software adapter) or without a
//! fresh answer from it the switch changes nothing: the fixed limit alone
//! holds, as before.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MIB: u64 = 1 << 20;

/// How often the system is asked, in milliseconds.
const SAMPLE_MS: u64 = 250;

/// An answer older than this is not gone by (the counter failed, or its
/// thread was kept from running).
const STALE_MS: u64 = 2_000;

/// The least the switch leaves free, whatever it says: targets and the card
/// sides of buffers are made with no room test (652 MB of targets before the
/// world and 2.3 GB right after its first frame at full size, runs 193-198).
const LEAST_RESERVE: u64 = 512 * MIB;

/// The adapter's own memory in bytes (0: the counter's thread never started).
static TOTAL: AtomicU64 = AtomicU64::new(0);
/// What was in use of it at the last answer, by every process.
static USED: AtomicU64 = AtomicU64::new(0);
/// `crate::resource::filled` just before that answer was asked for.
static FILLED_THEN: AtomicU64 = AtomicU64::new(0);
/// When the last answer came (`crate::host::now_ms`, never 0; 0: none yet).
static SAMPLED_AT: AtomicU64 = AtomicU64::new(0);

/// The bytes of the card's own memory the texture queue leaves free
/// (`VICTORY_TEXTURE_DEDICATED_MB`, at least 512); `None`: the switch is off.
pub(crate) fn reserve() -> Option<u64> {
    static RESERVE: OnceLock<Option<u64>> = OnceLock::new();
    *RESERVE.get_or_init(|| {
        parse_reserve(
            std::env::var("VICTORY_TEXTURE_DEDICATED_MB")
                .ok()
                .as_deref(),
        )
    })
}

/// The switch's value: megabytes; unset, 0 or not a number is off.
fn parse_reserve(value: Option<&str>) -> Option<u64> {
    let mb = value?.trim().parse::<u64>().ok()?;
    (mb > 0).then(|| (mb.saturating_mul(MIB)).max(LEAST_RESERVE))
}

/// Whether the card's own memory has room for more host copies: what was in
/// use at the last answer and what the queue made since, under the size less
/// the reserve.
fn has_room(total: u64, reserve: u64, used: u64, made_since: u64) -> bool {
    used.saturating_add(made_since) < total.saturating_sub(reserve)
}

/// Whether the texture queue may make more host copies by the card's own
/// memory, `filled` being their bytes now (`crate::resource::filled`).
/// `None`: the switch is off, or there is no fresh answer to go by.
pub(crate) fn room(filled: u64) -> Option<bool> {
    let reserve = reserve()?;
    let (used, total) = fresh()?;
    Some(has_room(
        total,
        reserve,
        used,
        filled.saturating_sub(FILLED_THEN.load(Relaxed)),
    ))
}

/// The last answer, if it is fresh: bytes in use of the card's own memory by
/// every process, and its size.
fn fresh() -> Option<(u64, u64)> {
    let total = TOTAL.load(Relaxed);
    let at = SAMPLED_AT.load(Relaxed);
    if total == 0 || at == 0 || crate::host::now_ms().saturating_sub(at) > STALE_MS {
        return None;
    }
    Some((USED.load(Relaxed), total))
}

/// For the memory lines, with the switch on: bytes in use of the card's own
/// memory by every process, its size, and the reserve; `None` without a
/// fresh answer.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn census() -> Option<[u64; 3]> {
    let reserve = reserve()?;
    let (used, total) = fresh()?;
    Some([used, total, reserve])
}

/// The part of a counter instance's name that names the adapter with this
/// id, in lower case (`luid_0x00000000_0x00011509_phys_0`).
fn instance_of(luid_high: i32, luid_low: u32) -> String {
    format!("luid_0x{:08x}_0x{luid_low:08x}_", luid_high as u32)
}

/// Starts asking the system about the adapter with this id, whose own memory
/// is `total` bytes; called once, when the host device is made. Nothing with
/// the switch off.
pub(crate) fn start(luid_high: i32, luid_low: u32, total: u64) {
    let Some(reserve) = reserve() else {
        return;
    };
    if total <= reserve {
        tracing::warn!(
            "VICTORY_TEXTURE_DEDICATED_MB: the adapter's own memory is {} MB and {} MB of it are to stay free: nothing is \
             left for the texture queue by it, the fixed limit alone holds",
            total >> 20,
            reserve >> 20
        );
        return;
    }
    // One thread, whatever makes a host device again (tests do).
    static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if STARTED.swap(true, Relaxed) {
        return;
    }
    let instance = instance_of(luid_high, luid_low);
    let spawned = std::thread::Builder::new()
        .name("victory-dedicated".into())
        .spawn(move || ask_forever(&instance, total, reserve));
    if let Err(e) = spawned {
        tracing::warn!(%e, "VICTORY_TEXTURE_DEDICATED_MB: no thread for the counter; the fixed limit alone holds");
    }
}

/// The counter's thread: asks every [`SAMPLE_MS`] for as long as the process
/// lives.
fn ask_forever(instance: &str, total: u64, reserve: u64) {
    use windows_sys::Win32::System::Performance::{
        PDH_HCOUNTER, PDH_HQUERY, PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData,
        PdhOpenQueryW,
    };
    let mut query: PDH_HQUERY = std::ptr::null_mut();
    // SAFETY: a plain call with an out pointer of ours.
    let opened = unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) };
    if opened != 0 {
        tracing::warn!(
            status = format_args!("{opened:#x}"),
            "VICTORY_TEXTURE_DEDICATED_MB: no performance counters here; the fixed limit alone holds"
        );
        return;
    }
    // (By its English name whatever the system's language.)
    let path: Vec<u16> = "\\GPU Adapter Memory(*)\\Dedicated Usage\0"
        .encode_utf16()
        .collect();
    let mut counter: PDH_HCOUNTER = std::ptr::null_mut();
    // SAFETY: the query made above, a terminated string, an out pointer of ours.
    let added = unsafe { PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter) };
    if added != 0 {
        tracing::warn!(
            status = format_args!("{added:#x}"),
            "VICTORY_TEXTURE_DEDICATED_MB: this system has no counter of the card's own memory in use; the fixed limit \
             alone holds"
        );
        // SAFETY: the query made above, used by nothing else.
        unsafe { PdhCloseQuery(query) };
        return;
    }
    let mut items: Vec<u64> = Vec::new();
    let (mut said, mut missed) = (false, 0u32);
    loop {
        // Before the asking: what is made while the system answers counts
        // as made since.
        let filled = crate::resource::filled();
        // SAFETY: the query made above.
        let collected = unsafe { PdhCollectQueryData(query) };
        let used = if collected == 0 {
            read(counter, instance, &mut items)
        } else {
            None
        };
        match used {
            Some(used) => {
                // In this order: between the two a reader takes the new
                // answer with the older count, which errs to "less room".
                USED.store(used, Relaxed);
                FILLED_THEN.store(filled, Relaxed);
                TOTAL.store(total, Relaxed);
                SAMPLED_AT.store(crate::host::now_ms().max(1), Relaxed);
                if !said {
                    said = true;
                    tracing::info!(
                        "the texture queue goes by the card's own memory (VICTORY_TEXTURE_DEDICATED_MB): {} MB of it in use \
                         by every process now, of {} MB; {} MB stay free of the queue's copies, so they may take about \
                         {} MB more than they have",
                        used >> 20,
                        total >> 20,
                        reserve >> 20,
                        total.saturating_sub(reserve).saturating_sub(used) >> 20
                    );
                }
                missed = 0;
            }
            None => {
                missed += 1;
                // (Two seconds without an answer: `fresh` has stopped going by the last one.)
                if missed == (STALE_MS / SAMPLE_MS) as u32 + 1 {
                    tracing::warn!(
                        status = format_args!("{collected:#x}"),
                        instance,
                        "VICTORY_TEXTURE_DEDICATED_MB: the counter of the card's own memory gives no answer for this \
                         adapter; the fixed limit alone holds until it does"
                    );
                }
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(SAMPLE_MS));
    }
}

/// The bytes in use of the own memory of the adapter whose counter instances
/// have `instance` in their names, from the query's last collection; `None`
/// if the counter has no valid value for it.
fn read(
    counter: windows_sys::Win32::System::Performance::PDH_HCOUNTER,
    instance: &str,
    items: &mut Vec<u64>,
) -> Option<u64> {
    use windows_sys::Win32::System::Performance::{
        PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE, PDH_MORE_DATA, PdhGetFormattedCounterArrayW,
    };
    let (mut size, mut count) = (0u32, 0u32);
    // SAFETY: no buffer and a size of 0: the call answers with the size.
    let first = unsafe {
        PdhGetFormattedCounterArrayW(
            counter,
            PDH_FMT_LARGE,
            &mut size,
            &mut count,
            std::ptr::null_mut(),
        )
    };
    if first != PDH_MORE_DATA || size == 0 {
        return None;
    }
    // (Whole 8-byte words: the items hold pointers and 64-bit values.)
    items.clear();
    items.resize(size as usize / 8 + 1, 0);
    let first_item = items.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
    // SAFETY: `size` bytes of ours, aligned for the items.
    let filled = unsafe {
        PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut size, &mut count, first_item)
    };
    if filled != 0 {
        return None;
    }
    let mut used = None;
    for i in 0..count as usize {
        // SAFETY: `count` items the call wrote; each name is a terminated
        // string in the same buffer.
        let (status, name, value) = unsafe {
            let item = &*first_item.add(i);
            (
                item.FmtValue.CStatus,
                lower(item.szName),
                item.FmtValue.Anonymous.largeValue,
            )
        };
        // (0: valid data; 1: new data.)
        if status <= 1 && name.contains(instance) {
            *used.get_or_insert(0u64) += value.max(0) as u64;
        }
    }
    used
}

/// A terminated UTF-16 string's first 128 units, in lower case.
///
/// # Safety
/// `text` is null or points at a terminated string.
unsafe fn lower(text: *const u16) -> String {
    if text.is_null() {
        return String::new();
    }
    let mut units = Vec::with_capacity(48);
    for i in 0..128 {
        // SAFETY: inside the string: no unit before this one was its end.
        let unit = unsafe { text.add(i).read_unaligned() };
        if unit == 0 {
            break;
        }
        units.push(unit);
    }
    String::from_utf16_lossy(&units).to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_megabytes_and_off_at_zero() {
        assert_eq!(parse_reserve(None), None);
        assert_eq!(parse_reserve(Some("0")), None);
        assert_eq!(parse_reserve(Some("yes")), None);
        assert_eq!(parse_reserve(Some(" 1536 ")), Some(1536 * MIB));
        // Never less than the least reserve.
        assert_eq!(parse_reserve(Some("1")), Some(LEAST_RESERVE));
    }

    /// The Ally's numbers beside x304: 8,017 MB, 3,634 in use.
    #[test]
    fn room_is_what_is_in_use_and_made_since_under_the_size_less_the_reserve() {
        let (total, reserve) = (8017 * MIB, 1536 * MIB);
        assert!(has_room(total, reserve, 3634 * MIB, 0));
        // 2,846 MB more fit; the 2,847th does not.
        assert!(has_room(total, reserve, 3634 * MIB, 2846 * MIB));
        assert!(!has_room(total, reserve, 3634 * MIB, 2847 * MIB));
        // Others took it meanwhile.
        assert!(!has_room(total, reserve, 6481 * MIB, 0));
        // A reserve over the size: never room, and no wrap.
        assert!(!has_room(total, 9000 * MIB, 0, 0));
        assert!(!has_room(total, reserve, u64::MAX, 1));
    }

    #[test]
    fn an_adapter_is_found_by_its_id_in_lower_case() {
        assert_eq!(instance_of(0, 0x11509), "luid_0x00000000_0x00011509_");
        assert!("luid_0x00000000_0x00011509_phys_0".contains(&instance_of(0, 0x11509)));
        assert!(!"luid_0x00000000_0x00011510_phys_0".contains(&instance_of(0, 0x11509)));
        // The high part is printed as it is stored, unsigned.
        assert_eq!(instance_of(-1, 1), "luid_0xffffffff_0x00000001_");
    }

    #[test]
    fn names_are_read_to_their_end_in_lower_case() {
        let name: Vec<u16> = "LUID_0x00000000_0x0001150A_phys_0\0tail"
            .encode_utf16()
            .collect();
        // SAFETY: a terminated string.
        assert_eq!(
            unsafe { lower(name.as_ptr()) },
            "luid_0x00000000_0x0001150a_phys_0"
        );
        // SAFETY: null is allowed.
        assert_eq!(unsafe { lower(std::ptr::null()) }, "");
    }

    /// With the switch unset (the tests' environment) nothing is answered.
    #[test]
    fn off_without_the_switch() {
        if std::env::var_os("VICTORY_TEXTURE_DEDICATED_MB").is_none() {
            assert_eq!(room(0), None);
            assert_eq!(census(), None);
        }
    }

    /// On this PC, by hand (`--ignored`): the counter answers for the host
    /// device's adapter, with a value under its size.
    #[test]
    #[ignore = "asks this PC's performance counters"]
    fn the_counter_answers_for_the_host_adapter() {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
        use windows_sys::Win32::System::Performance::{
            PDH_HCOUNTER, PDH_HQUERY, PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData,
            PdhOpenQueryW,
        };
        // SAFETY: plain creation and queries.
        let desc = unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1().unwrap();
            factory.EnumAdapters1(0).unwrap().GetDesc1().unwrap()
        };
        let instance = instance_of(desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart);
        let mut query: PDH_HQUERY = std::ptr::null_mut();
        let mut counter: PDH_HCOUNTER = std::ptr::null_mut();
        let path: Vec<u16> = "\\GPU Adapter Memory(*)\\Dedicated Usage\0"
            .encode_utf16()
            .collect();
        // SAFETY: as in `ask_forever`.
        unsafe {
            assert_eq!(PdhOpenQueryW(std::ptr::null(), 0, &mut query), 0);
            assert_eq!(
                PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter),
                0
            );
            assert_eq!(PdhCollectQueryData(query), 0);
        }
        let used = read(counter, &instance, &mut Vec::new());
        // SAFETY: the query made above.
        unsafe { PdhCloseQuery(query) };
        println!(
            "adapter {instance}: {:?} MB in use of {} MB of its own",
            used.map(|b| b >> 20),
            desc.DedicatedVideoMemory >> 20
        );
        let used = used.expect("no value for the first adapter");
        assert!(desc.DedicatedVideoMemory == 0 || used <= desc.DedicatedVideoMemory as u64);
    }
}
