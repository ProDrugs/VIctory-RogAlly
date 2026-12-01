//! `VICTORY_VISUALSETTINGS=<file>`: the title's visual settings taken from
//! a file of ours, on top of the ones in its archives, and read again when
//! the file changes. Ported from the owner's fork (cyberclanker/victory-rhi
//! 1615746, itself from VIctory-NVIDIA's gtx970 work), with a census.
//!
//! The title keeps its visual settings as floats keyed by the hash of their
//! name and reads each one through a single function (`get_float` below:
//! the hash of the name and a default, in the order "name + this console's
//! suffix", "name", default). That function is replaced by ours: a value in
//! our file wins, then the title's own lookup runs exactly as before.
//!
//! The file has the title's own format: `name value` per line, `#` or `,`
//! starting a comment; `name.xbx` / `name.xbs` apply to one console only,
//! and a name may also be given as its hash (`0x1234abcd`). Located by
//! per-build offsets and checked against the bytes there first, so another
//! build is left untouched.
//!
//! The census: the first read of each setting is logged with its hash (the
//! console's key and the plain one), the title's default, the value it
//! answers and whether it came from our file ("a visual setting read"), so
//! a run lists every setting the title asks for, its value, and when it
//! first asks (some only on a load). A file that does not exist leaves the
//! title's answers as they are and still gives the census.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Instant, SystemTime};

unsafe extern "system" {
    fn VirtualProtect(addr: *mut u8, size: usize, protect: u32, old: *mut u32) -> i32;
    fn FlushInstructionCache(process: isize, addr: *const u8, size: usize) -> i32;
    fn GetCurrentProcess() -> isize;
}

/// One function of the title: its offset and its first bytes (a signature
/// we check before using it). Offsets of build b99f876b as dumped.
struct Site {
    rva: usize,
    head: &'static [u8],
}
/// The function every visual-settings read goes through.
const GET_FLOAT: Site = Site { rva: 0x501_ACA0, head: &[0x56, 0x48, 0x83, 0xEC, 0x30, 0x89, 0xCE, 0xC5, 0xFA, 0x11, 0x4C, 0x24, 0x2C] };
/// The table lookup: hash, out float -> found.
const LOOKUP: Site = Site { rva: 0x501_AD40, head: &[0x56, 0x4C, 0x8B, 0x05] };
/// This console's key suffix.
const SUFFIX: Site = Site { rva: 0x501_ACF0, head: &[0x48, 0x83, 0xEC, 0x28, 0xE8, 0x27] };
/// The name hash continued over a string.
const CONTINUE: Site = Site { rva: 0x4FC_21D0, head: &[0x48, 0x83, 0xEC, 0x28, 0xE8, 0x17] };

static BASE: AtomicUsize = AtomicUsize::new(0);
static OVERRIDES: RwLock<Option<HashMap<u32, f32>>> = RwLock::new(None);
static FILE: Mutex<Option<(PathBuf, Option<SystemTime>, Instant)>> = Mutex::new(None);
/// Settings already logged by the census (by plain hash).
static SEEN: Mutex<Option<HashSet<u32>>> = Mutex::new(None);

fn part(text: &[u8], mut h: u32) -> u32 {
    for &c in text {
        let c = match c {
            b'A'..=b'Z' => c + 32,
            b'\\' => b'/',
            _ => c,
        };
        h = h.wrapping_add(c as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h
}

fn finish(mut h: u32) -> u32 {
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// The title's name hash (and its continuation from a seed, for suffixes).
pub fn hash(text: &str, seed: u32) -> u32 {
    finish(part(text.as_bytes(), seed))
}

/// Parses our file: name (or 0x hash) and value per line.
fn parse(text: &str) -> HashMap<u32, f32> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(',') {
            continue;
        }
        let mut it = line.split_whitespace();
        let (Some(name), Some(value)) = (it.next(), it.next()) else { continue };
        let Ok(value) = value.parse::<f32>() else { continue };
        let key = if let Some(hex) = name.strip_prefix("0x") {
            match u32::from_str_radix(hex, 16) {
                Ok(h) => h,
                Err(_) => continue,
            }
        } else {
            // `name.xbx`: the title hashes the name, then continues over the suffix.
            match [".xbx", ".xbs"].iter().find_map(|s| name.find(s).map(|at| (at, *s))) {
                Some((at, suffix)) => hash(suffix, hash(&name[..at], 0)),
                None => hash(name, 0),
            }
        };
        map.insert(key, value);
    }
    map
}

fn load(path: &PathBuf) -> Option<SystemTime> {
    let stamp = std::fs::metadata(path).and_then(|m| m.modified()).ok();
    match std::fs::read_to_string(path) {
        Ok(text) => {
            let map = parse(&text);
            tracing::info!(settings = map.len(), file = %path.display(), "visual settings of ours (VICTORY_VISUALSETTINGS)");
            *OVERRIDES.write().unwrap_or_else(|e| e.into_inner()) = Some(map);
        }
        Err(e) => {
            tracing::info!(file = %path.display(), %e, "no visual settings of ours to read: the title's own, with the census");
            *OVERRIDES.write().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }
    stamp
}

/// Reads the file again when it changed, at most twice a second.
fn refresh() {
    let Ok(mut guard) = FILE.try_lock() else { return };
    let Some((path, stamp, checked)) = guard.as_mut() else { return };
    if checked.elapsed().as_millis() < 500 {
        return;
    }
    *checked = Instant::now();
    let now = std::fs::metadata(&*path).and_then(|m| m.modified()).ok();
    if now != *stamp {
        *stamp = load(path);
    }
}

fn ours(key: u32) -> Option<f32> {
    OVERRIDES.read().ok()?.as_ref()?.get(&key).copied()
}

fn title<T>(site: &Site) -> T {
    // SAFETY: a function of the mapped title, checked by `install`.
    unsafe { std::mem::transmute_copy(&(BASE.load(Ordering::Relaxed) + site.rva)) }
}

/// Settings the census has logged, as two bits each (a filter that keeps the
/// lock off the title's per-frame reads; two settings sharing both bits
/// would leave the second unlogged, unlikely with a few hundred).
static LOGGED: [AtomicU64; 2048] = [const { AtomicU64::new(0) }; 2048];

fn logged_bits(name: u32) -> [usize; 2] {
    let a = (name as usize) & 0x1_ffff;
    let b = (name.rotate_left(13).wrapping_mul(0x9E37_79B1) >> 15) as usize & 0x1_ffff;
    [a, b]
}

/// The census line, once per setting.
fn census(name: u32, console: u32, default: f32, value: f32, from: &'static str) {
    let bits = logged_bits(name);
    if bits.iter().all(|&i| LOGGED[i / 64].load(Ordering::Relaxed) & (1 << (i % 64)) != 0) {
        return;
    }
    let Ok(mut seen) = SEEN.lock() else { return };
    for &i in &bits {
        LOGGED[i / 64].fetch_or(1 << (i % 64), Ordering::Relaxed);
    }
    if seen.get_or_insert_with(HashSet::new).insert(name) {
        tracing::info!(
            name = format_args!("{name:#010x}"),
            console = format_args!("{console:#010x}"),
            default,
            value,
            from,
            "a visual setting read"
        );
    }
}

extern "system" fn get_float(name: u32, default: f32) -> f32 {
    refresh();
    let suffix: extern "system" fn() -> *const u8 = title(&SUFFIX);
    let extend: extern "system" fn(*const u8, u32) -> u32 = title(&CONTINUE);
    let lookup: extern "system" fn(u32, *mut f32) -> u8 = title(&LOOKUP);
    let console = extend(suffix(), name);
    if let Some(v) = ours(console) {
        census(name, console, default, v, "ours, this console's");
        return v;
    }
    if let Some(v) = ours(name) {
        census(name, console, default, v, "ours");
        return v;
    }
    let mut value = default;
    if lookup(console, &mut value) != 0 {
        census(name, console, default, value, "the title's, this console's");
        return value;
    }
    let mut value = default;
    if lookup(name, &mut value) != 0 {
        census(name, console, default, value, "the title's");
        return value;
    }
    census(name, console, default, default, "the default");
    default
}

fn matches(base: usize, site: &Site) -> bool {
    // SAFETY: a few bytes inside the mapped image (offsets checked by the caller).
    let have = unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, site.head.len()) };
    have == site.head
}

pub fn install(base: usize, size: usize) {
    let Ok(path) = std::env::var("VICTORY_VISUALSETTINGS") else { return };
    let sites = [&GET_FLOAT, &LOOKUP, &SUFFIX, &CONTINUE];
    if sites.iter().any(|s| s.rva + 32 > size || !matches(base, s)) {
        tracing::warn!("VICTORY_VISUALSETTINGS: not the build these offsets are for; left alone");
        return;
    }
    BASE.store(base, Ordering::Relaxed);
    let path = PathBuf::from(path);
    let stamp = load(&path);
    *FILE.lock().unwrap_or_else(|e| e.into_inner()) = Some((path, stamp, Instant::now()));
    let target = (base + GET_FLOAT.rva) as *mut u8;
    let mut jump = [0xFF, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    jump[6..].copy_from_slice(&(get_float as *const () as usize as u64).to_le_bytes());
    // SAFETY: the start of the title's function (checked above); it never runs again.
    unsafe {
        let mut old = 0;
        VirtualProtect(target, jump.len(), 0x40, &mut old);
        std::ptr::copy_nonoverlapping(jump.as_ptr(), target, jump.len());
        VirtualProtect(target, jump.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), target, jump.len());
    }
    tracing::info!("visual settings read through ours (VICTORY_VISUALSETTINGS)");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_is_case_and_slash_blind() {
        assert_eq!(hash("A\\B", 0), hash("a/b", 0));
        assert_ne!(hash("ab", 0), hash("ba", 0));
    }

    #[test]
    fn console_keys_continue_the_name_hash() {
        let m = parse("x.xbs 2\n# c\n, c\nx 1\n0x0000000a 3\n");
        assert_eq!(m.get(&hash(".xbs", hash("x", 0))), Some(&2.0));
        assert_eq!(m.get(&hash("x", 0)), Some(&1.0));
        assert_eq!(m.get(&10), Some(&3.0));
        assert_eq!(m.len(), 3);
    }
}
