//! `amd_fidelityfx_loader_xbox.dll`: AMD FidelityFX's API, served by the
//! host's PC build of it on the host GPU when the user names a folder that
//! holds one (`VICTORY_FIDELITYFX_DIR`) and selects a 4K FSR profile.
//! Other profiles keep the title's own console DLLs.
//!
//! Both builds have the same API (the FidelityFX SDK's, MIT): five functions
//! over chains of descriptions, each starting with a type id and the next
//! one's address; contexts are opaque pointers. The console-specific parts
//! are translated: the backend description names the console device (type
//! 0x0100_0002; on PC type 2 with the host device), and a dispatch names the
//! title's command list and resources (their host list and host copies, in
//! the states the title gives, see `victory_gpu::external`). The rest passes
//! through unchanged: sizes, flags, jitter, motion-vector scale, camera
//! values, the resource descriptions, the context. Only the upscaler: other
//! effects (frame generation) are refused.
#![allow(non_snake_case)]
// Title code calls these through its import table.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, OnceLock};

use victory_gpu::object::Object;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::core::Interface;

use crate::{HleModule, hle_export};

/// The PC build's upscaler, which has the five functions itself.
const DLL: &str = "amd_fidelityfx_upscaler_dx12.dll";

// Return codes.
const OK: u32 = 0;
const UNKNOWN_TYPE: u32 = 2;
const NO_PROVIDER: u32 = 4;
const PARAMETER: u32 = 6;

// Description types.
const CREATE_UPSCALE: u64 = 0x1_0000;
const DISPATCH_UPSCALE: u64 = 0x1_0001;
const CONSOLE_BACKEND: u64 = 0x100_0002;
const HOST_BACKEND: u64 = 2;
const GET_VERSIONS: u64 = 4;
const OVERRIDE_VERSION: u64 = 5;
const GET_PROVIDER_VERSION: u64 = 6;
const MEMORY_USAGE_WITH_DEVICE: u64 = 0x1_0009;
const GET_RENDER_RESOLUTION: u64 = 0x1_0003;
const DISPLAY_RESOLUTION_MOTION_VECTORS: u32 = 1 << 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    kind: u64,
    next: *mut Header,
}

/// An upscaler context: flags, largest render and output sizes, a message
/// callback.
#[repr(C)]
#[derive(Clone, Copy)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: [u32; 2],
    max_output: [u32; 2],
    message: usize,
}

/// The backend description: a device.
#[repr(C)]
struct Backend {
    header: Header,
    device: *mut c_void,
}

/// A resource, its description (type, format, sizes, mips, flags, usage)
/// and the state it is in.
#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    description: [u32; 8],
    state: u32,
}

/// One upscaling: the command list, then colour, depth, motion vectors,
/// exposure, reactive mask, transparency mask and output; then jitter,
/// motion-vector scale, sizes, sharpening, frame time, pre-exposure, reset,
/// camera and flags, which pass through.
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchUpscale {
    header: Header,
    list: *mut c_void,
    resources: [Resource; 7],
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    render_size: [u32; 2],
    upscale_size: [u32; 2],
    settings: [u32; 10],
}

const _: () = assert!(size_of::<CreateUpscale>() == 0x30);
const _: () = assert!(size_of::<Resource>() == 0x30);
const _: () = assert!(size_of::<DispatchUpscale>() == 0x1b0);

/// The versions a backend offers: count in and out, ids, names.
#[repr(C)]
#[derive(Clone, Copy)]
struct GetVersions {
    header: Header,
    create_kind: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MemoryUsageWithDevice {
    header: Header,
    device: *mut c_void,
    max_render: [u32; 2],
    max_output: [u32; 2],
    flags: u32,
    usage: *mut c_void,
}

#[repr(C)]
struct ProviderVersion {
    header: Header,
    id: u64,
    name: *const c_char,
}

#[repr(C)]
struct OverrideVersion {
    header: Header,
    id: u64,
}

type Create = unsafe extern "C" fn(*mut *mut c_void, *mut Header, *const c_void) -> u32;
type Destroy = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> u32;
/// Configure, query and dispatch.
type Call = unsafe extern "C" fn(*mut *mut c_void, *mut Header) -> u32;

struct Host {
    _library: Library,
    create: Create,
    destroy: Destroy,
    configure: Call,
    query: Call,
    dispatch: Call,
    device: ID3D12Device,
    provider_id: u64,
}

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference acquired by LoadLibraryExW.
        unsafe {
            windows_sys::Win32::Foundation::FreeLibrary(self.0);
        }
    }
}

// SAFETY: D3D12 devices are free-threaded; the rest is code.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

static HOST: OnceLock<Host> = OnceLock::new();
struct Context {
    // Serializes recording and destruction for this particular temporal history.
    live: Mutex<bool>,
    first_dispatch: std::sync::Once,
    // The FFX API requires pointers in the creation descriptor to remain
    // live through destroy, including our replacement backend.
    creation: CreateChain,
}

struct CreateChain {
    description: Box<CreateUpscale>,
    _backend: Box<Backend>,
    _version: Box<OverrideVersion>,
}

// SAFETY: after Create, the boxed descriptors are retained immutably.
// The device is held by Host; the remaining extension pointers belong
// to the title under the FFX context lifetime contract.
unsafe impl Send for CreateChain {}
// SAFETY: as above, no thread mutates the retained descriptors.
unsafe impl Sync for CreateChain {}

static CONTEXTS: Mutex<BTreeMap<usize, Arc<Context>>> = Mutex::new(BTreeMap::new());

fn fits(extent: [u32; 2], maximum: [u32; 2]) -> bool {
    extent[0] != 0 && extent[1] != 0 && extent[0] <= maximum[0] && extent[1] <= maximum[1]
}

fn dispatch_output(
    render: [u32; 2],
    output: [u32; 2],
    max_render: [u32; 2],
    max_output: [u32; 2],
) -> Option<[u32; 2]> {
    let output = if output == [0, 0] { max_output } else { output };
    (fits(render, max_render) && fits(output, max_output) && fits(render, output)).then_some(output)
}

fn minimum_extent(index: usize, flags: u32, render: [u32; 2], output: [u32; 2]) -> [u32; 2] {
    match index {
        6 => output,
        2 if flags & DISPLAY_RESOLUTION_MOTION_VECTORS != 0 => output,
        3 => [1, 1], // Optional exposure texture.
        _ => render,
    }
}

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Select the PC provider before the title's import registry is initialized.
pub fn use_host_dir(dir: &Path) -> Result<(), String> {
    let (host, version) = load(dir)?;
    HOST.set(host)
        .map_err(|_| String::from("FidelityFX provider already initialized"))?;
    tracing::info!(folder = %dir.display(), version, "FidelityFX: selected PC upscaler");
    Ok(())
}

/// Whether the host's FidelityFX serves the title's.
pub fn serving() -> bool {
    HOST.get().is_some()
}

fn load(dir: &Path) -> Result<(Host, String), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LoadLibraryExW,
    };
    // The search flags below want a full path.
    let path = std::path::absolute(dir.join(DLL)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {DLL} there"));
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // Its own folder and System32 only, never the current folder.
    let search = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
    // SAFETY: a NUL-terminated path to the user's FidelityFX build.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), search) };
    if module.is_null() {
        return Err(format!(
            "{DLL} did not load ({})",
            std::io::Error::last_os_error()
        ));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{DLL} has no {}", name.to_string_lossy()))
    };
    let device = victory_gpu::external::host_device().ok_or("there is no host GPU")?;
    // SAFETY: the SDK's ffxQuery export, with its declared signature.
    let query = unsafe { std::mem::transmute::<*const c_void, Call>(find(c"ffxQuery")?) };
    let (provider_id, version) = select_version(query, &device)?;
    // SAFETY: the API's exports, with its signatures.
    let host = unsafe {
        Host {
            create: std::mem::transmute::<*const c_void, Create>(find(c"ffxCreateContext")?),
            destroy: std::mem::transmute::<*const c_void, Destroy>(find(c"ffxDestroyContext")?),
            configure: std::mem::transmute::<*const c_void, Call>(find(c"ffxConfigure")?),
            query,
            dispatch: std::mem::transmute::<*const c_void, Call>(find(c"ffxDispatch")?),
            _library: library,
            device,
            provider_id,
        }
    };
    Ok((host, version))
}

fn is_fsr_4_1_2(name: &str) -> bool {
    name.strip_prefix("4.1.2")
        .is_some_and(|suffix| !suffix.starts_with(|c: char| c.is_ascii_digit()))
}

/// The SDK supplies the version id to put in the context creation chain.
fn select_version(query_fn: Call, device: &ID3D12Device) -> Result<(u64, String), String> {
    let mut count = 0u64;
    let mut query = GetVersions {
        header: Header {
            kind: GET_VERSIONS,
            next: null_mut(),
        },
        create_kind: CREATE_UPSCALE,
        device: device.as_raw(),
        count: &mut count,
        ids: null_mut(),
        names: null_mut(),
    };
    // SAFETY: a version query naming the host device.
    let code = unsafe { query_fn(null_mut(), &mut query.header) };
    if code != OK || count == 0 {
        return Err(format!(
            "it offers no upscaler for the host GPU (code {code})"
        ));
    }
    let mut names = vec![null::<c_char>(); count as usize];
    let mut ids = vec![0u64; names.len()];
    query.names = names.as_mut_ptr();
    query.ids = ids.as_mut_ptr();
    // SAFETY: as above, with room for `count` names.
    let code = unsafe { query_fn(null_mut(), &mut query.header) };
    if code != OK {
        return Err(format!(
            "upscaler version names could not be queried (code {code})"
        ));
    }
    let mut available = Vec::new();
    // `VICTORY_FSR_VERSION=<start of a name>` (say `3.1`): the upscaler of
    // that version instead of FSR 4.1.2. FSR 4 is a learned upscaler made
    // for RDNA 4; on an RDNA 3.5 integrated GPU (ROG Xbox Ally X) it runs a
    // slower path, and FSR 3.1's analytic one costs far less of the card.
    let wanted = std::env::var("VICTORY_FSR_VERSION").ok().filter(|v| !v.trim().is_empty());
    let mut all = Vec::new();
    for (id, name) in ids.into_iter().zip(names).take(count as usize) {
        if !name.is_null() {
            // SAFETY: NUL-terminated name owned by the SDK.
            let name = unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned();
            all.push((id, name));
        }
    }
    tracing::info!(versions = ?all.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>(), wanted = ?wanted,
        "FidelityFX: upscaler versions the host DLL offers");
    if let Some(wanted) = &wanted {
        if let Some((id, name)) = all.iter().find(|(_, n)| n.trim().starts_with(wanted.trim())) {
            return Ok((*id, name.clone()));
        }
        tracing::warn!(wanted, "FidelityFX: no upscaler of the version asked for (VICTORY_FSR_VERSION); FSR 4.1.2 then");
    }
    for (id, name) in all {
        if is_fsr_4_1_2(&name) {
            return Ok((id, name));
        }
        available.push(name);
    }
    Err(format!(
        "no FSR 4.1.2 provider for this adapter (available: {})",
        available.join(", ")
    ))
}

/// Puts the host backend after the title's upscaler description, in place
/// of the console's backend that follows it (where the title puts it);
/// anywhere else the console's is left for the host DLL to ignore, ours
/// coming first.
fn link(upscale: &mut CreateUpscale, backend: &mut Backend) {
    let after = upscale.header.next;
    // SAFETY: the title's chain.
    backend.header.next = match unsafe { after.as_ref() } {
        Some(h) if h.kind == CONSOLE_BACKEND => h.next,
        _ => after,
    };
    backend.header.kind = HOST_BACKEND;
    upscale.header.next = &raw mut backend.header;
}

/// A FidelityFX resource state as the host resource state it means (as the
/// PC backend reads it); `None` for generic read and indirect arguments,
/// which a host texture cannot be in.
fn host_state(state: u32) -> Option<u32> {
    Some(match state {
        0x1 | 0x80 => 0,  // common, present
        0x2 => 0x8,       // unordered access
        0x4 => 0x40,      // compute read
        0x8 => 0x80,      // pixel read
        0xc => 0xc0,      // both
        0x10 => 0x800,    // copy source
        0x20 => 0x400,    // copy destination
        0x100 => 0x4,     // render target
        0x200 => 0x10,    // depth write
        _ => return None, // generic read, indirect arguments
    })
}

extern "C" fn ffxCreateContext(
    context: *mut *mut c_void,
    desc: *mut Header,
    memory: *const c_void,
) -> u32 {
    let Some(host) = HOST.get() else {
        return NO_PROVIDER;
    };
    if context.is_null() || desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a chain of descriptions.
    let kind = unsafe { (*desc).kind };
    if kind != CREATE_UPSCALE {
        once!(
            warn,
            kind = format_args!("{kind:#x}"),
            "FidelityFX: only the upscaler runs on the host; another effect was refused"
        );
        return NO_PROVIDER;
    }
    // SAFETY: an upscaler description, by its type.
    let mut upscale = Box::new(unsafe { desc.cast::<CreateUpscale>().read() });
    let mut backend = Box::new(Backend {
        header: Header {
            kind: HOST_BACKEND,
            next: null_mut(),
        },
        device: host.device.as_raw(),
    });
    link(&mut upscale, &mut backend);
    let mut requested = Box::new(OverrideVersion {
        header: Header {
            kind: OVERRIDE_VERSION,
            next: backend.header.next,
        },
        id: host.provider_id,
    });
    backend.header.next = &raw mut requested.header;
    // SAFETY: a PC chain; the title's later descriptions live for the call.
    let code = unsafe { (host.create)(context, &mut upscale.header, memory) };
    if code != OK {
        tracing::error!(code, render = ?upscale.max_render, output = ?upscale.max_output, flags = format_args!("{:#x}", upscale.flags), "FidelityFX: the host refused the title's upscaler");
        return code;
    }
    let mut version = ProviderVersion {
        header: Header {
            kind: GET_PROVIDER_VERSION,
            next: null_mut(),
        },
        id: 0,
        name: null(),
    };
    // SAFETY: a provider query on the context just made.
    let query_code = unsafe { (host.query)(context, &mut version.header) };
    // SAFETY: a NUL-terminated name the DLL keeps, if any.
    let name = (!version.name.is_null())
        .then(|| unsafe { CStr::from_ptr(version.name) }.to_string_lossy());
    // The provider asked for: 4.1.2, or the one `VICTORY_FSR_VERSION` chose
    // (its id is `host.provider_id` then).
    let chosen = std::env::var_os("VICTORY_FSR_VERSION").is_some_and(|v| !v.is_empty());
    if query_code != OK
        || version.id != host.provider_id
        || (!chosen && !name.as_deref().is_some_and(is_fsr_4_1_2))
    {
        tracing::warn!(
            query_code,
            provider = name.as_deref().unwrap_or("?"),
            "FidelityFX created a different provider than the requested 4.1.2"
        );
        // SAFETY: the PC provider just created the context with this allocator.
        unsafe { (host.destroy)(context, memory) };
        return NO_PROVIDER;
    }
    // SAFETY: a successful SDK creation wrote an opaque context into this slot.
    tracing::info!(
        provider = name.as_deref().unwrap_or("?"),
        id = format_args!("{:#x}", version.id),
        render = ?upscale.max_render,
        output = ?upscale.max_output,
        flags = format_args!("{:#x}", upscale.flags),
        "FidelityFX: upscaler context on the host"
    );
    CONTEXTS.lock().unwrap_or_else(|e| e.into_inner()).insert(
        unsafe { *context } as usize,
        Arc::new(Context {
            live: Mutex::new(true),
            first_dispatch: std::sync::Once::new(),
            creation: CreateChain {
                description: upscale,
                _backend: backend,
                _version: requested,
            },
        }),
    );
    OK
}

extern "C" fn ffxDestroyContext(context: *mut *mut c_void, memory: *const c_void) -> u32 {
    let Some(host) = HOST.get() else {
        return NO_PROVIDER;
    };
    if context.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes its context. Capture its value before destroy clears it.
    let handle = unsafe { *context } as usize;
    let ctx = CONTEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&handle)
        .cloned();
    let Some(ctx) = ctx else { return PARAMETER };
    let mut live = ctx.live.lock().unwrap_or_else(|e| e.into_inner());
    if !*live {
        return PARAMETER;
    }
    // The guest releases a context after submitting its frames. The host
    // may still be executing their lists, even after guest Execute returns.
    victory_gpu::external::finish_submitted();
    let code = unsafe { (host.destroy)(context, memory) };
    if code == OK {
        *live = false;
        let mut contexts = CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
        // A concurrent Create may already have reused the released SDK address.
        if contexts
            .get(&handle)
            .is_some_and(|current| Arc::ptr_eq(current, &ctx))
        {
            contexts.remove(&handle);
        }
    }
    code
}

/// Settings (key-value pairs, debug messages) name nothing console-specific.
extern "C" fn ffxConfigure(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    // SAFETY: the title passes its context and descriptions.
    HOST.get()
        .map_or(NO_PROVIDER, |h| unsafe { (h.configure)(context, desc) })
}

extern "C" fn ffxQuery(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    let Some(host) = HOST.get() else {
        return NO_PROVIDER;
    };
    if desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a description.
    let kind = unsafe { (*desc).kind };
    // Substitute the native device; the SDK returns values through the
    // title's original output pointers in both request structures.
    if kind == GET_VERSIONS {
        let mut query = unsafe { *desc.cast::<GetVersions>() };
        query.device = host.device.as_raw();
        return unsafe { (host.query)(context, &mut query.header) };
    }
    if kind == MEMORY_USAGE_WITH_DEVICE {
        let mut query = unsafe { *desc.cast::<MemoryUsageWithDevice>() };
        query.device = host.device.as_raw();
        return unsafe { (host.query)(context, &mut query.header) };
    }
    // The jitter queries, answered here when another version than 4.1.2 was
    // asked for (`VICTORY_FSR_VERSION`): FSR 3.1.6 jumped to a null pointer
    // on the phase count (x136). They are FidelityFX's own formulas: eight
    // phases scaled by the area ratio, and Halton (2, 3) points.
    const GET_JITTER_PHASE_COUNT: u64 = 0x1_0004;
    const GET_JITTER_OFFSET: u64 = 0x1_0005;
    if std::env::var_os("VICTORY_FSR_VERSION").is_some_and(|v| !v.is_empty())
        && (kind == GET_JITTER_PHASE_COUNT || kind == GET_JITTER_OFFSET)
    {
        #[repr(C)]
        struct PhaseCount {
            header: Header,
            render_width: u32,
            display_width: u32,
            out: *mut i32,
        }
        #[repr(C)]
        struct Offset {
            header: Header,
            index: i32,
            phases: i32,
            out_x: *mut f32,
            out_y: *mut f32,
        }
        fn halton(mut index: i32, base: i32) -> f32 {
            let (mut f, mut r) = (1.0f32, 0.0f32);
            while index > 0 {
                f /= base as f32;
                r += f * (index % base) as f32;
                index /= base;
            }
            r
        }
        // SAFETY: the title's description of this type.
        unsafe {
            if kind == GET_JITTER_PHASE_COUNT {
                let q = &*desc.cast::<PhaseCount>();
                let ratio = q.display_width as f32 / q.render_width.max(1) as f32;
                if !q.out.is_null() {
                    *q.out = (8.0 * ratio * ratio) as i32;
                }
            } else {
                let q = &*desc.cast::<Offset>();
                let phases = q.phases.max(1);
                let i = q.index.rem_euclid(phases) + 1;
                if !q.out_x.is_null() {
                    *q.out_x = halton(i, 2) - 0.5;
                }
                if !q.out_y.is_null() {
                    *q.out_y = halton(i, 3) - 0.5;
                }
            }
        }
        return OK;
    }
    // SAFETY: as above.
    let code = unsafe { (host.query)(context, desc) };
    if kind == GET_RENDER_RESOLUTION && code != OK {
        tracing::warn!(
            code,
            "FidelityFX provider refused the render-resolution query"
        );
    }
    code
}

extern "C" fn ffxDispatch(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    let Some(host) = HOST.get() else {
        return NO_PROVIDER;
    };
    if desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a description.
    let kind = unsafe { (*desc).kind };
    if kind != DISPATCH_UPSCALE {
        once!(
            warn,
            kind = format_args!("{kind:#x}"),
            "FidelityFX: only upscaling runs on the host; a dispatch was refused"
        );
        return UNKNOWN_TYPE;
    }
    // SAFETY: an upscaling, by its type.
    let mut dispatch = unsafe { desc.cast::<DispatchUpscale>().read() };
    if context.is_null() {
        once!(warn, "FidelityFX dispatch arrived without a context");
        return PARAMETER;
    }
    if let Some(index) = [0, 1, 2, 6]
        .into_iter()
        .find(|&i| dispatch.resources[i].resource.is_null())
    {
        once!(
            warn,
            index,
            "FidelityFX dispatch is missing a required texture"
        );
        return PARAMETER;
    }
    // SAFETY: the title passes the same opaque context slot as for creation.
    let handle = unsafe { *context } as usize;
    let ctx = CONTEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&handle)
        .cloned();
    let Some(ctx) = ctx else {
        once!(
            warn,
            "FidelityFX dispatch referenced an unregistered context"
        );
        return PARAMETER;
    };
    let live = ctx.live.lock().unwrap_or_else(|e| e.into_inner());
    if !*live {
        return PARAMETER;
    }
    let create = &ctx.creation.description;
    let Some(output_size) = dispatch_output(
        dispatch.render_size,
        dispatch.upscale_size,
        create.max_render,
        create.max_output,
    ) else {
        once!(warn, render = ?dispatch.render_size, output = ?dispatch.upscale_size,
            max_render = ?create.max_render, max_output = ?create.max_output,
            "FidelityFX rejected dispatch dimensions outside the context's allocations");
        return PARAMETER;
    };
    let list = dispatch.list.cast::<Object>().cast_const();
    victory_gpu::external::record(list, |list| {
        record_dispatch(list, host, context, &ctx, &mut dispatch, output_size)
    })
    .unwrap_or_else(|| {
        once!(
            warn,
            "FidelityFX could not record to the title command list"
        );
        PARAMETER
    })
}

/// The title describes its depth to the upscaler as a plain 32-bit float
/// texture (FidelityFX format 28), but the host copy is a depth-stencil one
/// (R32G8X24): a view made from the description does not match the texture,
/// and the upscaler's depth tests (what came into view, what moved in front)
/// read it wrong, which leaves trails behind moving things. With
/// `VICTORY_FSR_DEPTH_COPY=1` the depth plane is copied into an R32_FLOAT
/// texture of ours on the same list, and the upscaler reads that instead.
/// `state` is the host state both are left in (the one the title gave).
fn depth_copy(list: &victory_gpu::external::Recording<'_>, depth: &mut Resource, state: u32) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_FSR_DEPTH_COPY").is_some_and(|v| v == "1")) {
        copy_depth_plane(list, depth, state);
    }
}

/// [`depth_copy`] without its switch (frame generation's inputs too): a
/// depth-stencil host texture's depth plane copied to an R32_FLOAT texture,
/// which `depth` then names. Anything else is left as it is.
fn copy_depth_plane(list: &victory_gpu::external::Recording<'_>, depth: &mut Resource, state: u32) {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    if depth.resource.is_null() {
        return;
    }
    // SAFETY: the live host texture the loop above put there.
    let Some(source) = (unsafe { ID3D12Resource::from_raw_borrowed(&depth.resource) }) else { return };
    // SAFETY: a live resource.
    let desc = unsafe { source.GetDesc() };
    if desc.Format != DXGI_FORMAT_R32G8X24_TYPELESS && desc.Format != DXGI_FORMAT_D32_FLOAT_S8X24_UINT {
        return;
    }
    // One copy texture per size, kept for good (the lists that read it
    // may still be on the card when the size changes).
    static COPIES: Mutex<Vec<(u64, u32, ID3D12Resource)>> = Mutex::new(Vec::new());
    let mut copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let after = D3D12_RESOURCE_STATES(state as i32);
    let (copy, fresh) = match copies.iter().find(|(w, h, _)| *w == desc.Width && *h == desc.Height) {
        Some((_, _, c)) => (c.clone(), false),
        None => {
            let Some(device) = victory_gpu::external::host_device() else { return };
            let mut made: Option<ID3D12Resource> = None;
            let wanted = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: desc.Width,
                Height: desc.Height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            // SAFETY: plain creation.
            let created = unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &wanted,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut made,
                )
            };
            let Some(made) = created.ok().and(made) else {
                once!(warn, "FidelityFX: the depth copy could not be made (VICTORY_FSR_DEPTH_COPY, VICTORY_FRAMEGEN_DEPTH_COPY)");
                return;
            };
            copies.push((desc.Width, desc.Height, made.clone()));
            tracing::info!(width = desc.Width, height = desc.Height, "FidelityFX: depth copied to an R32_FLOAT texture for the upscaler (VICTORY_FSR_DEPTH_COPY) or frame generation (VICTORY_FRAMEGEN_DEPTH_COPY)");
            (made, true)
        }
    };
    let barrier = |resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                // Subresource 0 alone: the depth plane's first level, the one
                // copied (the stencil plane may be in another state).
                Subresource: 0,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    let commands = list.commands();
    let mut before = vec![barrier(source, after, D3D12_RESOURCE_STATE_COPY_SOURCE)];
    if !fresh {
        before.push(barrier(&copy, after, D3D12_RESOURCE_STATE_COPY_DEST));
    }
    let to = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: borrowed for the call.
        pResource: unsafe { std::mem::transmute_copy(&copy) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: borrowed for the call.
        pResource: unsafe { std::mem::transmute_copy(source) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        // Plane 0, level 0: the depth.
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let back = [
        barrier(source, D3D12_RESOURCE_STATE_COPY_SOURCE, after),
        barrier(&copy, D3D12_RESOURCE_STATE_COPY_DEST, after),
    ];
    // SAFETY: an open host list, live resources in the states named.
    unsafe {
        commands.ResourceBarrier(&before);
        commands.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        commands.ResourceBarrier(&back);
    }
    depth.resource = copy.as_raw();
}

fn record_dispatch(
    list: &victory_gpu::external::Recording<'_>,
    host: &Host,
    context: *mut *mut c_void,
    ctx: &Context,
    dispatch: &mut DispatchUpscale,
    output_size: [u32; 2],
) -> u32 {
    let output = dispatch.resources[6].resource.cast::<Object>();
    // Alive for the call (the list holds them too).
    let mut textures = Vec::new();
    let mut backing_extents = [None; 7];
    for (index, r) in dispatch.resources.iter_mut().enumerate() {
        if r.resource.is_null() {
            continue;
        }
        if index < 6 && list.prepare_input(r.resource.cast::<Object>()).is_none() {
            once!(
                warn,
                index,
                "FidelityFX input could not be prepared on the title command list"
            );
            return PARAMETER;
        }
        let wanted = host_state(r.state);
        let texture = wanted.and_then(|w| {
            list.texture(r.resource.cast::<Object>(), w)
                .filter(|&(_, state)| state == w)
        });
        let Some((texture, _)) = texture else {
            once!(
                warn,
                index,
                state = r.state,
                "FidelityFX: a resource has no host texture in its state; the upscaling did not run"
            );
            return PARAMETER;
        };
        let desc = unsafe { texture.GetDesc() };
        backing_extents[index] = Some((desc.Width, desc.Height));
        let needed = minimum_extent(
            index,
            ctx.creation.description.flags,
            dispatch.render_size,
            output_size,
        );
        if desc.Width < u64::from(needed[0]) || desc.Height < needed[1] {
            once!(
                warn,
                index,
                ?needed,
                width = desc.Width,
                height = desc.Height,
                "FidelityFX resource cannot cover the active dispatch rectangle"
            );
            return PARAMETER;
        }
        r.resource = texture.as_raw();
        textures.push(texture);
    }
    once!(info, formats = ?textures.iter().map(|t| {
        // SAFETY: a live texture.
        unsafe { t.GetDesc() }.Format.0
    }).collect::<Vec<_>>(), "FidelityFX: first upscaling, host formats of its textures");
    // Depth as the upscaler is told it is (`VICTORY_FSR_DEPTH_COPY=1`).
    if let Some(w) = host_state(dispatch.resources[1].state) {
        depth_copy(list, &mut dispatch.resources[1], w);
    }
    // The title's descriptions of the resources (FidelityFX's own type,
    // format, width, height, ...) beside the host textures: a format or
    // size that does not match makes the upscaler read them wrong.
    once!(info, descriptions = ?dispatch.resources.iter().map(|r| (r.description, r.state)).collect::<Vec<_>>(),
        "FidelityFX: first upscaling, the title's descriptions of its resources");
    // `VICTORY_FSR_SHARPNESS=<0..1>`: the upscaler's own sharpening pass,
    // which the title leaves off (settings 0 and 1: enable, sharpness). At
    // a low render scale on a small screen it gives back crispness for a
    // fraction of a millisecond.
    {
        static SHARP: OnceLock<Option<f32>> = OnceLock::new();
        let sharp = *SHARP.get_or_init(|| {
            std::env::var("VICTORY_FSR_SHARPNESS").ok().and_then(|v| v.trim().parse::<f32>().ok()).map(|s| s.clamp(0.0, 1.0))
        });
        if let Some(sharp) = sharp {
            dispatch.settings[0] = 1;
            dispatch.settings[1] = sharp.to_bits();
        }
    }
    dispatch.list = list.commands().as_raw();
    // SAFETY: the PC dispatch on host objects. The context is live and locked.
    let code = unsafe { (host.dispatch)(context, &raw mut dispatch.header) };
    if code == OK {
        victory_gpu::external::output_written(output);
        // Frame generation's inputs for this frame, on the same list, after
        // the upscaling that read them (`VICTORY_FRAMEGEN`).
        framegen::prepare(list, dispatch, ctx.creation.description.flags);
        ctx.first_dispatch.call_once(|| {
            tracing::info!(render = ?dispatch.render_size, output = ?output_size, ?backing_extents,
                jitter = ?dispatch.jitter, motion_vector_scale = ?dispatch.motion_scale,
                "FidelityFX 4 recorded the title's temporal dispatch");
        });
        // What the upscaler is given over time (the stretching hunt): the
        // jitter, the motion-vector scale and the frame's settings, every
        // 60th dispatch.
        {
            static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n % 60 == 0 || n < 16 {
                let s = dispatch.settings;
                tracing::info!(dispatch = n, render = ?dispatch.render_size, jitter = ?dispatch.jitter,
                    motion_vector_scale = ?dispatch.motion_scale, frame_ms = f32::from_bits(s[2]),
                    reset = s[4] & 0xff != 0, settings = ?s,
                    "FidelityFX 4: what this dispatch gives the upscaler");
            }
        }
    } else {
        once!(
            warn,
            code,
            "FidelityFX 4 provider rejected the title dispatch"
        );
    }
    code
}

/// AMD FSR frame generation on the host (`VICTORY_FRAMEGEN=1` with
/// `VICTORY_FRAMEGEN_DIR`, the folder of the SDK 2.4.0 signed
/// `amd_fidelityfx_framegeneration_dx12.dll`): the swap chain is made by
/// AMD's frame-generation swap chain, and each frame the title's own FSR
/// upscaling's depth and motion vectors are handed to it (prepare), so that
/// it shows a frame made between each two the title draws. The layouts are
/// the SDK headers' (`ffx_framegeneration.h`, `ffx_api_framegeneration_dx12.h`,
/// MIT), checked by size below.
///
/// When things happen, and on which thread:
///
/// - prepare: when the title records its upscaling (a thread of the title's,
///   or with `VICTORY_THIN=1` a list being handed over), on the same list,
///   with the next frame number; the list carries the number
///   ([`victory_gpu::external::Recording::tag`]).
/// - the number is told when the list goes to the queue ([`submitted`]), and
///   the frame is configured with it right before the `Present` that shows it
///   ([`before_present`]), on the thread that presents: the title may be a
///   frame and more ahead of that thread, so configuring when the upscaling
///   is recorded paired the frames wrongly.
/// - the generation itself: inside that `Present` ([`generate`]).
///
/// The SDK's calls on the frame-generation context (prepare, the
/// generation) are made one at a time ([`Fg::sdk`]): the title's threads
/// and the presenting one used it at once before.
///
/// Switches (all only with `VICTORY_FRAMEGEN=1`):
/// - `VICTORY_FRAMEGEN_VERSION=<start of a name>`: that frame generation of
///   those the DLL offers (logged); else an analytic one (FSR 3.x) if there
///   is one, the learned FSR 4 one being made for RDNA 4.
/// - `VICTORY_FRAMEGEN_SWAPCHAIN_VERSION=<start of a name>`: the same for the
///   swap chain; else the one of the same major version as the generation.
/// - `VICTORY_FRAMEGEN_API_VERSION=0`: the API version descriptions left out
///   of the creations (as before; the headers say new APIs, prepare V2
///   among them, need them).
/// - `VICTORY_FRAMEGEN_AT_RECORD=1`: configured when the upscaling is
///   recorded, as before.
/// - `VICTORY_FRAMEGEN_UI=0`: the interface plane composed into the frame,
///   so interpolated with it, as before; by default the swap chain is given
///   it and puts it over the real and the generated frames.
/// - `VICTORY_FRAMEGEN_DEPTH_COPY=0`: the depth-stencil host texture handed
///   to frame generation as it is (described as R32_FLOAT, which it is not);
///   by default its depth plane is copied to an R32_FLOAT texture, as
///   `VICTORY_FSR_DEPTH_COPY=1` does for the upscaler.
/// - `VICTORY_FRAMEGEN_ASYNC=1`: generation on an async compute queue, with
///   the inputs kept per frame (untested). Only with it does
///   `VICTORY_PRESENT_THREAD=1` put `Present` on a thread of its own; else
///   frame generation's swap chain is presented by the submitting thread,
///   behind the frame's lists and before the next frame's ([`present_thread`]).
/// - `VICTORY_FRAMEGEN_DEBUG=1`: the SDK's checks and messages.
pub mod framegen {
    use super::{Call, Create, Destroy, GET_VERSIONS, GetVersions, Header, Library, OVERRIDE_VERSION, OverrideVersion, Resource};
    use std::collections::VecDeque;
    use std::ffi::{CStr, c_char, c_void};
    use std::path::Path;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, ID3D12CommandQueue, ID3D12Device, ID3D12Resource};
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::{DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain4};
    use windows::core::Interface;

    const DLL: &str = "amd_fidelityfx_framegeneration_dx12.dll";
    const CREATE_FRAMEGENERATION: u64 = 0x2_0001;
    const CONFIGURE_FRAMEGENERATION: u64 = 0x2_0002;
    const DISPATCH_PREPARE_V2: u64 = 0x2_000c;
    /// `ffxCreateContextDescFrameGenerationVersion`.
    const CREATE_FRAMEGENERATION_VERSION: u64 = 0x2_000e;
    /// `FFX_FRAMEGENERATION_VERSION` of the headers beside the DLLs (4.0.2).
    const FRAMEGENERATION_API: u32 = (4 << 22) | 2;
    const CREATE_SWAPCHAIN_FOR_HWND_DX12: u64 = 0x3_0006;
    /// `ffxCreateContextDescFrameGenerationSwapChainVersionDX12`.
    const CREATE_SWAPCHAIN_VERSION_DX12: u64 = 0x3_000b;
    /// `FFX_FRAMEGENERATION_SWAPCHAIN_DX12_VERSION` (4.0.0).
    const SWAPCHAIN_API: u32 = 4 << 22;
    /// `ffxConfigureDescFrameGenerationSwapChainRegisterUiResourceDX12`.
    const CONFIGURE_SWAPCHAIN_UI_DX12: u64 = 0x3_0002;
    const BACKEND_DX12: u64 = 2;
    const ASYNC_WORKLOADS: u32 = 1 << 0;
    const DISPLAY_MOTION_VECTORS: u32 = 1 << 1;
    const JITTER_CANCELLATION: u32 = 1 << 2;
    const DEPTH_INVERTED: u32 = 1 << 3;
    const DEPTH_INFINITE: u32 = 1 << 4;
    /// `FFX_FRAMEGENERATION_ENABLE_DEBUG_CHECKING`: the runtime checks what
    /// it is given and says so through [`message`] (`VICTORY_FRAMEGEN_DEBUG=1`).
    const DEBUG_CHECKING: u32 = 1 << 6;
    /// The interface plane is premultiplied ([`victory_gpu`]'s composer reads
    /// it so), and copied by the swap chain at each `Present`: the title
    /// draws the next one into the same texture.
    const UI_PREMULTIPLIED: u32 = 1 << 0;
    const UI_DOUBLE_BUFFERED: u32 = 1 << 1;
    const CONFIGURE_GLOBAL_DEBUG1: u64 = 1;
    const TEXTURE_2D: u32 = 2;

    /// `ffxConfigureDescGlobalDebug1`.
    #[repr(C)]
    struct GlobalDebug {
        header: Header,
        message: unsafe extern "C" fn(u32, *const u16),
        level: u32,
    }

    /// What the SDK says, in our log.
    unsafe extern "C" fn message(kind: u32, text: *const u16) {
        if text.is_null() {
            return;
        }
        // SAFETY: a NUL-terminated wide string from the SDK.
        let text = unsafe {
            let mut n = 0;
            while *text.add(n) != 0 {
                n += 1;
            }
            String::from_utf16_lossy(std::slice::from_raw_parts(text, n))
        };
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 200 {
            tracing::warn!(kind, "FidelityFX frame generation says: {text}");
        }
    }

    fn switch(name: &str) -> Option<String> {
        std::env::var(name).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
    }

    fn debug() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| switch("VICTORY_FRAMEGEN_DEBUG").as_deref() == Some("1"))
    }

    fn api_versions() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| switch("VICTORY_FRAMEGEN_API_VERSION").as_deref() != Some("0"))
    }

    fn at_record() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| switch("VICTORY_FRAMEGEN_AT_RECORD").as_deref() == Some("1"))
    }

    fn ui_to_swap_chain() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| switch("VICTORY_FRAMEGEN_UI").as_deref() != Some("0"))
    }

    fn async_workloads() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| switch("VICTORY_FRAMEGEN_ASYNC").as_deref() == Some("1"))
    }

    /// Whether frame generation is handed the depth plane copied to an
    /// R32_FLOAT texture (`VICTORY_FRAMEGEN_DEPTH_COPY`, on unless `=0`).
    pub(super) fn depth_copy() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| switch("VICTORY_FRAMEGEN_DEPTH_COPY").as_deref() != Some("0"))
    }

    /// Whether `Present` may run on a thread of its own with the
    /// frame-generation swap chain. Without async workloads the generation
    /// reads the one set of inputs prepare wrote, on the game queue, behind
    /// what is on it when `Present` is called: presented from another thread,
    /// the next frame's lists (its prepare) may reach the queue first, and
    /// the generation reads that frame's inputs with this frame's picture.
    /// With async workloads the inputs are kept per frame, but whatever the
    /// swap chain puts on the game queue at `Present` to hold the frame after
    /// next back may still land behind that frame's lists: so not by default,
    /// only when asked for (`VICTORY_PRESENT_THREAD=1`) with async workloads.
    pub(super) fn present_thread(asked: Option<&str>, async_: bool) -> bool {
        async_ && asked == Some("1")
    }

    #[repr(C)]
    struct CreateFrameGeneration {
        header: Header,
        flags: u32,
        display: [u32; 2],
        max_render: [u32; 2],
        format: u32,
    }

    /// `ffxCreateContextDescFrameGenerationVersion` and
    /// `ffxCreateContextDescFrameGenerationSwapChainVersionDX12`.
    #[repr(C)]
    struct ApiVersion {
        header: Header,
        version: u32,
    }

    #[repr(C)]
    struct Backend {
        header: Header,
        device: *mut c_void,
    }

    /// `ffxCreateContextDescFrameGenerationSwapChainForHwndDX12`.
    #[repr(C)]
    struct SwapChainForHwnd {
        header: Header,
        swap_chain: *mut *mut c_void,
        hwnd: *mut c_void,
        desc: *const DXGI_SWAP_CHAIN_DESC1,
        fullscreen: *const c_void,
        factory: *mut c_void,
        queue: *mut c_void,
    }

    #[repr(C)]
    struct Configure {
        header: Header,
        swap_chain: *mut c_void,
        present_callback: usize,
        present_context: *mut c_void,
        generation_callback: Option<unsafe extern "C" fn(*mut Header, *mut c_void) -> u32>,
        generation_context: *mut c_void,
        enabled: bool,
        async_workloads: bool,
        hudless: Resource,
        flags: u32,
        only_generated: bool,
        rect: [i32; 4],
        frame: u64,
    }

    /// `ffxConfigureDescFrameGenerationSwapChainRegisterUiResourceDX12`.
    #[repr(C)]
    struct RegisterUi {
        header: Header,
        ui: Resource,
        flags: u32,
    }

    #[repr(C)]
    struct PrepareV2 {
        header: Header,
        frame: u64,
        flags: u32,
        list: *mut c_void,
        render: [u32; 2],
        jitter: [f32; 2],
        motion_scale: [f32; 2],
        frame_ms: f32,
        reset: bool,
        near: f32,
        far: f32,
        fov: f32,
        meters: f32,
        depth: Resource,
        motion: Resource,
        camera: [f32; 12],
    }

    const _: () = assert!(size_of::<CreateFrameGeneration>() == 40);
    const _: () = assert!(size_of::<ApiVersion>() == 24);
    const _: () = assert!(size_of::<SwapChainForHwnd>() == 64);
    const _: () = assert!(size_of::<Configure>() == 144);
    const _: () = assert!(size_of::<RegisterUi>() == 72);
    const _: () = assert!(size_of::<PrepareV2>() == 232);

    /// What the next `Present` shows ([`present_begins`]): the frame number
    /// it is configured with (none: no frame was prepared for it, and it is
    /// shown without generation), and whether the swap chain takes its
    /// interface plane.
    #[derive(Clone, Copy, Default)]
    struct Plan {
        frame: Option<u64>,
        ui: bool,
    }

    struct Fg {
        _library: Library,
        create: Create,
        _destroy: Destroy,
        configure: Call,
        dispatch: Call,
        query: Option<Call>,
        device: ID3D12Device,
        /// The frame-generation context and the swap chain with its context,
        /// once made.
        context: AtomicUsize,
        swap_chain: AtomicUsize,
        swap_context: AtomicUsize,
        /// The frame generation chosen when the swap chain was made.
        version: Mutex<Option<(u64, String)>>,
        /// Prepare's frame numbers, one more each time.
        frame: AtomicU64,
        /// Numbers whose lists went to the queue and that no `Present` was
        /// configured with yet, oldest first.
        pending: Mutex<VecDeque<u64>>,
        plan: Mutex<Plan>,
        /// One SDK call at a time on the frame-generation context: prepare
        /// (the title's threads) and the generation (inside `Present`).
        /// Not held over configuration, which may wait for the swap chain,
        /// which may be in the generation.
        sdk: Mutex<()>,
        /// Creation is made once, by the first prepare after the swap chain.
        made: Mutex<bool>,
        display: Mutex<([u32; 2], u32)>,
        /// Presents since the last line: with a frame, without, and the
        /// numbers dropped for being behind.
        shown: [AtomicU64; 3],
    }

    // SAFETY: D3D12 devices and FidelityFX contexts are free-threaded; the
    // rest is code and numbers.
    unsafe impl Send for Fg {}
    // SAFETY: as above.
    unsafe impl Sync for Fg {}

    static FG: OnceLock<Fg> = OnceLock::new();

    /// Loads AMD's frame generation from `dir` and asks for the swap chain
    /// to be made by it, and to be told of each frame.
    pub fn use_dir(dir: &Path) -> Result<(), String> {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let path = std::path::absolute(dir.join(DLL)).map_err(|e| e.to_string())?;
        if !path.is_file() {
            return Err(format!("no {DLL} there"));
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let search = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
        // SAFETY: a NUL-terminated path to AMD's signed DLL.
        let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), search) };
        if module.is_null() {
            return Err(format!("{DLL} did not load ({})", std::io::Error::last_os_error()));
        }
        let library = Library(module);
        let find = |name: &CStr| {
            // SAFETY: a loaded module and a NUL-terminated name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }
                .map(|f| f as *const c_void)
                .ok_or_else(|| format!("{DLL} has no {}", name.to_string_lossy()))
        };
        let device = victory_gpu::external::host_device().ok_or("there is no host GPU")?;
        // SAFETY: the API's exports, with its signatures.
        let fg = unsafe {
            Fg {
                create: std::mem::transmute::<*const c_void, Create>(find(c"ffxCreateContext")?),
                _destroy: std::mem::transmute::<*const c_void, Destroy>(find(c"ffxDestroyContext")?),
                configure: std::mem::transmute::<*const c_void, Call>(find(c"ffxConfigure")?),
                dispatch: std::mem::transmute::<*const c_void, Call>(find(c"ffxDispatch")?),
                query: find(c"ffxQuery").ok().map(|f| std::mem::transmute::<*const c_void, Call>(f)),
                _library: library,
                device,
                context: AtomicUsize::new(0),
                swap_chain: AtomicUsize::new(0),
                swap_context: AtomicUsize::new(0),
                version: Mutex::new(None),
                frame: AtomicU64::new(0),
                pending: Mutex::new(VecDeque::new()),
                plan: Mutex::new(Plan::default()),
                sdk: Mutex::new(()),
                made: Mutex::new(false),
                display: Mutex::new(([0, 0], 0)),
                shown: [const { AtomicU64::new(0) }; 3],
            }
        };
        FG.set(fg).map_err(|_| String::from("frame generation already loaded"))?;
        victory_gpu::set_swap_chain_maker(make);
        let asked = switch("VICTORY_PRESENT_THREAD");
        let threaded = present_thread(asked.as_deref(), async_workloads());
        victory_gpu::set_frame_generation(victory_gpu::FrameGeneration {
            submitted,
            present_begins,
            before_present,
            present_thread: threaded,
        });
        tracing::info!(folder = %dir.display(), at_record = at_record(), ui_to_swap_chain = ui_to_swap_chain(),
            depth_copy = depth_copy(), async_workloads = async_workloads(), present_thread = threaded,
            "FidelityFX: frame generation loaded (VICTORY_FRAMEGEN)");
        Ok(())
    }

    /// A DXGI format as FidelityFX's surface format (typeless as the typed
    /// one the composer reads it as); 0 if not one we hand over.
    fn surface_format(format: DXGI_FORMAT) -> u32 {
        match format {
            DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => 4,
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_TYPELESS => 10,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => 12,
            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_TYPELESS => 14,
            DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R10G10B10A2_TYPELESS => 17,
            _ => 0,
        }
    }

    /// A host resource state as the FidelityFX state that means it (the
    /// reverse of [`super::host_state`]); `None` for one it has no name for.
    pub(super) fn ffx_state(host: u32) -> Option<u32> {
        Some(match host {
            0 => 0x1,       // common (and present)
            0x8 => 0x2,     // unordered access
            0x40 => 0x4,    // compute read
            0x80 => 0x8,    // pixel read
            0xc0 => 0xc,    // both
            0x800 => 0x10,  // copy source
            0x400 => 0x20,  // copy destination
            0x4 => 0x100,   // render target
            0x10 => 0x200,  // depth write
            _ => return None,
        })
    }

    /// The upscaler's creation flags that say how depth and motion vectors
    /// are, as frame generation's (high dynamic range is not passed: it
    /// speaks of the colour frame generation reads, our 8-bit back buffer).
    pub(super) fn creation_flags(upscale: u32) -> u32 {
        upscale & (DISPLAY_MOTION_VECTORS | JITTER_CANCELLATION | DEPTH_INVERTED | DEPTH_INFINITE)
    }

    /// The versions the DLL offers for `create_kind` on the host device, in
    /// its order; empty if it says none.
    fn versions(fg: &Fg, create_kind: u64) -> Vec<(u64, String)> {
        let Some(query) = fg.query else { return Vec::new() };
        let mut count = 0u64;
        let mut ask = GetVersions {
            header: Header { kind: GET_VERSIONS, next: null_mut() },
            create_kind,
            device: fg.device.as_raw(),
            count: &mut count,
            ids: null_mut(),
            names: null_mut(),
        };
        // SAFETY: a version query naming the host device.
        if unsafe { query(null_mut(), &mut ask.header) } != 0 || count == 0 {
            return Vec::new();
        }
        let mut names = vec![null::<c_char>(); count as usize];
        let mut ids = vec![0u64; names.len()];
        ask.names = names.as_mut_ptr();
        ask.ids = ids.as_mut_ptr();
        // SAFETY: as above, with room for `count` of each.
        if unsafe { query(null_mut(), &mut ask.header) } != 0 {
            return Vec::new();
        }
        ids.into_iter()
            .zip(names)
            .take(count as usize)
            .filter(|(_, n)| !n.is_null())
            // SAFETY: NUL-terminated names owned by the SDK.
            .map(|(id, n)| (id, unsafe { CStr::from_ptr(n) }.to_string_lossy().trim().to_owned()))
            .collect()
    }

    /// The major version a name starts with ("3.1.6" is 3).
    fn major(name: &str) -> Option<u32> {
        let digits: String = name.trim_start_matches(|c: char| !c.is_ascii_digit()).chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    }

    /// Which of `all` frame generation to use: the one whose name starts
    /// with `wanted`; else the newest analytic one (FSR 3.x: FSR 4's is a
    /// learned one, made for RDNA 4); else none (the SDK's default).
    pub(super) fn pick_generation(all: &[(u64, String)], wanted: Option<&str>) -> Option<usize> {
        if let Some(w) = wanted
            && let Some(i) = all.iter().position(|(_, n)| n.starts_with(w))
        {
            return Some(i);
        }
        all.iter()
            .enumerate()
            .filter(|(_, (_, n))| major(n) == Some(3))
            .max_by(|(_, (_, a)), (_, (_, b))| version_order(a, b))
            .map(|(i, _)| i)
    }

    /// Which of `all` swap chains to use: the one whose name starts with
    /// `wanted`; else the newest of the generation's major version; else none.
    pub(super) fn pick_swap_chain(all: &[(u64, String)], wanted: Option<&str>, generation: Option<&str>) -> Option<usize> {
        if let Some(w) = wanted
            && let Some(i) = all.iter().position(|(_, n)| n.starts_with(w))
        {
            return Some(i);
        }
        let m = major(generation?)?;
        all.iter()
            .enumerate()
            .filter(|(_, (_, n))| major(n) == Some(m))
            .max_by(|(_, (_, a)), (_, (_, b))| version_order(a, b))
            .map(|(i, _)| i)
    }

    fn version_order(a: &str, b: &str) -> std::cmp::Ordering {
        let parts = |s: &str| -> Vec<u32> {
            s.trim_start_matches(|c: char| !c.is_ascii_digit())
                .split(|c: char| !c.is_ascii_digit())
                .map_while(|p| p.parse().ok())
                .collect()
        };
        parts(a).cmp(&parts(b))
    }

    /// [`victory_gpu::SwapChainMaker`]: AMD's frame-generation swap chain for
    /// our window, made by the SDK (`None`: ours is made as before). The
    /// versions of the generation and the swap chain are chosen here.
    fn make(hwnd: HWND, desc: &DXGI_SWAP_CHAIN_DESC1, factory: &IDXGIFactory2, queue: &ID3D12CommandQueue) -> Option<IDXGISwapChain4> {
        let fg = FG.get()?;
        let generations = versions(fg, CREATE_FRAMEGENERATION);
        let swap_chains = versions(fg, CREATE_SWAPCHAIN_FOR_HWND_DX12);
        let wanted = switch("VICTORY_FRAMEGEN_VERSION");
        let generation = pick_generation(&generations, wanted.as_deref()).map(|i| generations[i].clone());
        let wanted_swap = switch("VICTORY_FRAMEGEN_SWAPCHAIN_VERSION");
        let swap = pick_swap_chain(&swap_chains, wanted_swap.as_deref(), generation.as_ref().map(|(_, n)| n.as_str()))
            .map(|i| swap_chains[i].clone());
        tracing::info!(generations = ?generations.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>(),
            swap_chains = ?swap_chains.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>(),
            wanted = ?wanted, wanted_swap_chain = ?wanted_swap,
            generation = ?generation.as_ref().map(|(_, n)| n.as_str()), swap_chain = ?swap.as_ref().map(|(_, n)| n.as_str()),
            "FidelityFX: the frame generations and swap chains the DLL offers, and the ones chosen (none: the SDK's default)");
        if wanted.is_some() && generation.as_ref().is_none_or(|(_, n)| !n.starts_with(wanted.as_deref().unwrap_or_default())) {
            tracing::warn!(wanted, "FidelityFX: no frame generation of the version asked for (VICTORY_FRAMEGEN_VERSION)");
        }
        *fg.version.lock().unwrap_or_else(|e| e.into_inner()) = generation;
        let mut raw: *mut c_void = null_mut();
        let mut chosen = OverrideVersion { header: Header { kind: OVERRIDE_VERSION, next: null_mut() }, id: swap.as_ref().map_or(0, |(id, _)| *id) };
        let mut api = ApiVersion { header: Header { kind: CREATE_SWAPCHAIN_VERSION_DX12, next: null_mut() }, version: SWAPCHAIN_API };
        let mut next: *mut Header = null_mut();
        if swap.is_some() {
            next = &raw mut chosen.header;
        }
        if api_versions() {
            api.header.next = next;
            next = &raw mut api.header;
        }
        let mut make = SwapChainForHwnd {
            header: Header { kind: CREATE_SWAPCHAIN_FOR_HWND_DX12, next },
            swap_chain: &raw mut raw,
            hwnd: hwnd.0,
            desc,
            fullscreen: null(),
            factory: factory.as_raw(),
            queue: queue.as_raw(),
        };
        let mut context: *mut c_void = null_mut();
        // SAFETY: the SDK's creation for our window, description, factory
        // and queue; the descriptions live through the call; on success
        // `raw` holds a reference of ours.
        let code = unsafe { (fg.create)(&raw mut context, &raw mut make.header, null()) };
        if code != 0 || raw.is_null() {
            tracing::warn!(code, "FidelityFX: the frame-generation swap chain was not made; presenting as before");
            return None;
        }
        // SAFETY: the SDK hands back an IDXGISwapChain4 with a reference for us.
        let made = unsafe { IDXGISwapChain4::from_raw(raw) };
        fg.swap_chain.store(raw as usize, Ordering::Release);
        fg.swap_context.store(context as usize, Ordering::Release);
        *fg.display.lock().unwrap_or_else(|e| e.into_inner()) = ([desc.Width, desc.Height], surface_format(desc.Format));
        tracing::info!(width = desc.Width, height = desc.Height, format = desc.Format.0, "FidelityFX: the swap chain generates frames");
        Some(made)
    }

    /// The frame-generation context, made at the first prepare after the
    /// swap chain was made, with the upscaler's flags `upscale_flags`. Null
    /// if not (yet).
    fn context(fg: &Fg, upscale_flags: u32) -> *mut c_void {
        let made = fg.context.load(Ordering::Acquire);
        if made != 0 {
            return made as *mut c_void;
        }
        if fg.swap_chain.load(Ordering::Acquire) == 0 {
            return null_mut();
        }
        let mut done = fg.made.lock().unwrap_or_else(|e| e.into_inner());
        if *done {
            return fg.context.load(Ordering::Acquire) as *mut c_void;
        }
        *done = true;
        let (size, format) = *fg.display.lock().unwrap_or_else(|e| e.into_inner());
        let version = fg.version.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut chosen = OverrideVersion { header: Header { kind: OVERRIDE_VERSION, next: null_mut() }, id: version.as_ref().map_or(0, |(id, _)| *id) };
        let mut api = ApiVersion { header: Header { kind: CREATE_FRAMEGENERATION_VERSION, next: null_mut() }, version: FRAMEGENERATION_API };
        let mut next: *mut Header = null_mut();
        if version.is_some() {
            next = &raw mut chosen.header;
        }
        if api_versions() {
            api.header.next = next;
            next = &raw mut api.header;
        }
        let mut backend = Backend { header: Header { kind: BACKEND_DX12, next }, device: fg.device.as_raw() };
        let flags = creation_flags(upscale_flags)
            | if async_workloads() { ASYNC_WORKLOADS } else { 0 }
            | if debug() { DEBUG_CHECKING } else { 0 };
        let mut create = CreateFrameGeneration {
            header: Header { kind: CREATE_FRAMEGENERATION, next: &raw mut backend.header },
            flags,
            display: size,
            max_render: size,
            format,
        };
        let mut context: *mut c_void = null_mut();
        // SAFETY: the SDK's creation; the descriptions live through the call.
        let code = unsafe { (fg.create)(&raw mut context, &raw mut create.header, null()) };
        if code != 0 || context.is_null() {
            tracing::warn!(code, ?size, format, flags = format_args!("{flags:#x}"),
                "FidelityFX: no frame-generation context; frames are not generated");
            return null_mut();
        }
        if debug() {
            let mut talk = GlobalDebug { header: Header { kind: CONFIGURE_GLOBAL_DEBUG1, next: null_mut() }, message, level: 0x0fff_ffff };
            // SAFETY: the SDK's debug configuration of our context.
            let code = unsafe { (fg.configure)(&raw mut context, &raw mut talk.header) };
            tracing::info!(code, "FidelityFX: frame generation's messages asked for (VICTORY_FRAMEGEN_DEBUG)");
        }
        // Which provider it is, as the SDK says.
        if let Some(query) = fg.query {
            let mut which = super::ProviderVersion {
                header: Header { kind: super::GET_PROVIDER_VERSION, next: null_mut() },
                id: 0,
                name: null(),
            };
            // SAFETY: a query of our context.
            let code = unsafe { query(&raw mut context, &raw mut which.header) };
            let name = (code == 0 && !which.name.is_null())
                // SAFETY: a NUL-terminated name owned by the SDK.
                .then(|| unsafe { CStr::from_ptr(which.name) }.to_string_lossy().into_owned());
            tracing::info!(code, provider = ?name, id = format_args!("{:#x}", which.id), "FidelityFX: frame generation's provider");
        }
        fg.context.store(context as usize, Ordering::Release);
        tracing::info!(?size, format, flags = format_args!("{flags:#x}"), upscale_flags = format_args!("{upscale_flags:#x}"),
            "FidelityFX: frame-generation context made");
        context
    }

    /// The resource with its format taken from the host texture it is now
    /// (the title's description names the console's): frame generation picks
    /// its programs by these formats. Depth with a stencil reads as R32_FLOAT.
    fn with_host_format(mut r: Resource) -> Resource {
        if r.resource.is_null() {
            return r;
        }
        // SAFETY: a live host texture the upscaling was given.
        let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&r.resource) }) else { return r };
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let format = match desc.Format {
            DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
            | DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_FLOAT => 28,
            DXGI_FORMAT_R16G16_FLOAT | DXGI_FORMAT_R16G16_TYPELESS => 18,
            DXGI_FORMAT_R32G32_FLOAT => 6,
            DXGI_FORMAT_R16_FLOAT => 21,
            DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => 23,
            _ => return r,
        };
        r.description[1] = format;
        r.description[2] = desc.Width as u32;
        r.description[3] = desc.Height;
        r
    }

    /// The SDK asks for the generation itself (inside `Present`): it goes to
    /// the same context, one SDK call at a time.
    unsafe extern "C" fn generate(params: *mut Header, _: *mut c_void) -> u32 {
        let Some(fg) = FG.get() else { return 4 };
        let mut context = fg.context.load(Ordering::Acquire) as *mut c_void;
        let code = {
            let _one = fg.sdk.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the SDK's own description, passed back to it.
            unsafe { (fg.dispatch)(&raw mut context, params) }
        };
        // Generated frames per second, for the log (what the screen shows
        // is the title's frames plus these).
        static COUNT: AtomicU64 = AtomicU64::new(0);
        static SINCE: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
        let start = *since.get_or_insert_with(std::time::Instant::now);
        let secs = start.elapsed().as_secs_f64();
        if secs >= 5.0 {
            let with = fg.shown[0].swap(0, Ordering::Relaxed);
            let without = fg.shown[1].swap(0, Ordering::Relaxed);
            let dropped = fg.shown[2].swap(0, Ordering::Relaxed);
            tracing::info!(generated_per_second = format_args!("{:.1}", n as f64 / secs),
                configured_per_second = format_args!("{:.1}", with as f64 / secs), presents_without_a_frame = without,
                frames_dropped_behind = dropped, code, "FidelityFX: frames generated by frame generation");
            COUNT.store(0, Ordering::Relaxed);
            *since = Some(std::time::Instant::now());
        }
        code
    }

    /// The configuration of frame `frame` (`None`: shown without generation).
    fn configure(fg: &Fg, context: &mut *mut c_void, frame: Option<u64>) -> u32 {
        let (size, _) = *fg.display.lock().unwrap_or_else(|e| e.into_inner());
        let empty = Resource { resource: null_mut(), description: [0; 8], state: 0 };
        let mut configure = Configure {
            header: Header { kind: CONFIGURE_FRAMEGENERATION, next: null_mut() },
            swap_chain: fg.swap_chain.load(Ordering::Acquire) as *mut c_void,
            present_callback: 0,
            present_context: null_mut(),
            generation_callback: Some(generate),
            generation_context: null_mut(),
            enabled: frame.is_some(),
            async_workloads: async_workloads(),
            hudless: empty,
            flags: 0,
            only_generated: false,
            rect: [0, 0, size[0] as i32, size[1] as i32],
            frame: frame.unwrap_or_else(|| fg.frame.load(Ordering::Acquire)),
        };
        // SAFETY: the SDK's configuration of our context.
        unsafe { (fg.configure)(context, &raw mut configure.header) }
    }

    /// After the title's upscaling of a frame, on the list it was recorded
    /// on: frame generation is given the frame's depth and motion vectors
    /// (prepare) with the next frame number, which the list carries to the
    /// queue. `upscale_flags`: the upscaler's creation flags.
    pub(super) fn prepare(list: &victory_gpu::external::Recording<'_>, upscale: &super::DispatchUpscale, upscale_flags: u32) {
        let Some(fg) = FG.get() else { return };
        let mut context = context(fg, upscale_flags);
        if context.is_null() {
            return;
        }
        let frame = fg.frame.fetch_add(1, Ordering::AcqRel) + 1;
        // As before (`VICTORY_FRAMEGEN_AT_RECORD=1`): configured now.
        let configured = if at_record() { configure(fg, &mut context, Some(frame)) } else { 0 };
        let s = upscale.settings;
        let mut depth = upscale.resources[1];
        // The depth plane alone, as an R32_FLOAT texture, unless the
        // upscaler's copy is it already (`VICTORY_FSR_DEPTH_COPY=1`).
        if depth_copy()
            && let Some(state) = super::host_state(depth.state)
        {
            super::copy_depth_plane(list, &mut depth, state);
        }
        let (depth, motion) = (with_host_format(depth), with_host_format(upscale.resources[2]));
        if frame <= 2 {
            tracing::info!(frame, title_depth = ?upscale.resources[1].description, depth = ?depth.description, depth_state = depth.state,
                title_motion = ?upscale.resources[2].description, motion = ?motion.description, motion_state = motion.state,
                "FidelityFX: frame generation's inputs");
        }
        let mut prepare = PrepareV2 {
            header: Header { kind: DISPATCH_PREPARE_V2, next: null_mut() },
            frame,
            flags: 0,
            list: upscale.list,
            render: upscale.render_size,
            jitter: upscale.jitter,
            motion_scale: upscale.motion_scale,
            frame_ms: f32::from_bits(s[2]),
            reset: s[4] & 0xff != 0,
            near: f32::from_bits(s[5]),
            far: f32::from_bits(s[6]),
            fov: f32::from_bits(s[7]),
            meters: f32::from_bits(s[8]),
            depth,
            motion,
            camera: [0.0; 12],
        };
        let prepared = {
            let _one = fg.sdk.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the SDK's prepare, recorded on the host list the
            // upscaling was recorded on, with the host textures it read.
            unsafe { (fg.dispatch)(&raw mut context, &raw mut prepare.header) }
        };
        if prepared == 0 && !at_record() {
            list.tag(frame);
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if (configured != 0 || prepared != 0 || frame == 1) && SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(frame, configured, prepared, near = prepare.near, far = prepare.far, fov = prepare.fov,
                frame_ms = prepare.frame_ms, "FidelityFX: frame generation told of a frame");
        }
    }

    /// [`victory_gpu::FrameGeneration::submitted`]: a list carrying frame
    /// `tag`'s prepare went to the queue.
    fn submitted(tag: u64) {
        let Some(fg) = FG.get() else { return };
        fg.pending.lock().unwrap_or_else(|e| e.into_inner()).push_back(tag);
    }

    /// The frame a `Present` shows: the oldest prepared one not shown yet.
    /// One more may be waiting (the next frame's upscaling can reach the
    /// queue first, on another queue of the title's); more than that and
    /// presents have fallen behind (two upscalings a frame, or presents
    /// without one): the older are dropped. Also how many were.
    pub(super) fn take_frame(pending: &mut VecDeque<u64>) -> (Option<u64>, usize) {
        let mut dropped = 0;
        while pending.len() > 2 {
            pending.pop_front();
            dropped += 1;
        }
        (pending.pop_front(), dropped)
    }

    /// Whether the interface plane `ui` of a `width` x `height` frame can be
    /// put over it by the swap chain: as large as the frame, and in a format
    /// and a state we can describe to it.
    fn ui_fits(width: u32, height: u32, ui: &D3D12_RESOURCE_DESC, state: u32) -> bool {
        ui.Width == u64::from(width) && ui.Height == height && surface_format(ui.Format) != 0 && ffx_state(state).is_some()
    }

    /// [`victory_gpu::FrameGeneration::present_begins`].
    fn present_begins(width: u32, height: u32, ui: Option<(&D3D12_RESOURCE_DESC, u32)>) -> bool {
        let Some(fg) = FG.get() else { return false };
        if at_record() {
            return false;
        }
        // Before the context is made nothing is configured: the swap chain
        // shows our frames as they are.
        if fg.context.load(Ordering::Acquire) == 0 {
            *fg.plan.lock().unwrap_or_else(|e| e.into_inner()) = Plan::default();
            return false;
        }
        let (frame, dropped) = take_frame(&mut fg.pending.lock().unwrap_or_else(|e| e.into_inner()));
        fg.shown[usize::from(frame.is_none())].fetch_add(1, Ordering::Relaxed);
        fg.shown[2].fetch_add(dropped as u64, Ordering::Relaxed);
        // The interface goes to the swap chain only on frames that are
        // generated from (the others are shown as we compose them).
        let take = frame.is_some()
            && ui_to_swap_chain()
            && ui.is_some_and(|(desc, state)| {
                let fits = ui_fits(width, height, desc, state);
                if !fits {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(width, height, ui_width = desc.Width, ui_height = desc.Height, format = desc.Format.0, state,
                            "FidelityFX: the interface plane cannot go to frame generation's swap chain; it is composed into the frame and interpolated with it");
                    });
                }
                fits
            });
        *fg.plan.lock().unwrap_or_else(|e| e.into_inner()) = Plan { frame, ui: take };
        take
    }

    /// [`victory_gpu::FrameGeneration::before_present`]: the frame is
    /// configured (its number, or no generation), and the swap chain is
    /// given its interface plane, or none.
    fn before_present(ui: Option<(&ID3D12Resource, u32)>) {
        let Some(fg) = FG.get() else { return };
        if at_record() {
            return;
        }
        let mut context = fg.context.load(Ordering::Acquire) as *mut c_void;
        if context.is_null() {
            return;
        }
        let plan = *fg.plan.lock().unwrap_or_else(|e| e.into_inner());
        let configured = configure(fg, &mut context, plan.frame);
        let mut registered = 0;
        let mut swap = fg.swap_context.load(Ordering::Acquire) as *mut c_void;
        if !swap.is_null() && ui_to_swap_chain() {
            let resource = match ui.filter(|_| plan.ui) {
                Some((texture, state)) => {
                    // SAFETY: a live resource.
                    let desc = unsafe { texture.GetDesc() };
                    Resource {
                        resource: texture.as_raw(),
                        description: [TEXTURE_2D, surface_format(desc.Format), desc.Width as u32, desc.Height, 1, 1, 0, 0],
                        state: ffx_state(state).unwrap_or(0x1),
                    }
                }
                None => Resource { resource: null_mut(), description: [0; 8], state: 0 },
            };
            let mut register = RegisterUi {
                header: Header { kind: CONFIGURE_SWAPCHAIN_UI_DX12, next: null_mut() },
                ui: resource,
                flags: UI_PREMULTIPLIED | UI_DOUBLE_BUFFERED,
            };
            // SAFETY: the swap chain's own context; the texture lives until
            // the copy list that holds it has run, and the swap chain copies
            // it at the `Present` that follows.
            registered = unsafe { (fg.configure)(&raw mut swap, &raw mut register.header) };
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if (configured != 0 || registered != 0 || plan.frame == Some(1)) && SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(frame = ?plan.frame, configured, ui = plan.ui, registered, "FidelityFX: frame generation configured for a present");
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "fidelityfx",
        dlls: &["amd_fidelityfx_loader_xbox.dll"],
        exports: vec![
            hle_export!(ffxConfigure),
            hle_export!(ffxCreateContext),
            hle_export!(ffxDestroyContext),
            hle_export!(ffxDispatch),
            hle_export!(ffxQuery),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_logical_rectangles_against_the_current_context() {
        for display in [[1920, 1080], [2560, 1440], [3840, 2160]] {
            for divisor in [1.0_f32, 1.5, 1.7, 2.0, 3.0] {
                let render = display.map(|v| (v as f32 / divisor) as u32);
                assert_eq!(
                    dispatch_output(render, display, render, display),
                    Some(display)
                );
                assert_eq!(
                    dispatch_output(render, [0, 0], render, display),
                    Some(display)
                );
                assert_eq!(minimum_extent(2, 0x29, render, display), render);
                assert_eq!(minimum_extent(2, 0x2b, render, display), display);
                assert_eq!(minimum_extent(6, 0x29, render, display), display);
                assert_eq!(minimum_extent(3, 0x29, render, display), [1, 1]);
            }
        }
        assert_eq!(
            dispatch_output([0, 720], [0, 0], [1280, 720], [2560, 1440]),
            None
        );
        assert_eq!(
            dispatch_output([1281, 720], [0, 0], [1280, 720], [2560, 1440]),
            None
        );
        assert_eq!(
            dispatch_output([1280, 720], [0, 1440], [1280, 720], [2560, 1440]),
            None
        );
        assert_eq!(
            dispatch_output([1280, 720], [3000, 1440], [1280, 720], [2560, 1440]),
            None
        );
        assert_eq!(
            dispatch_output([1280, 720], [960, 540], [1280, 720], [2560, 1440]),
            None
        );
    }

    fn header(kind: u64, next: *mut Header) -> Header {
        Header { kind, next }
    }

    /// The title's chain: upscaler, console backend, version.
    #[test]
    fn the_console_backend_becomes_the_hosts() {
        let mut version = header(0x1_000b, null_mut());
        let mut console = Backend {
            header: header(CONSOLE_BACKEND, &raw mut version),
            device: 0x1234 as *mut c_void,
        };
        let mut upscale = CreateUpscale {
            header: header(CREATE_UPSCALE, &raw mut console.header),
            flags: 0x29,
            max_render: [1280, 720],
            max_output: [1920, 1080],
            message: 0,
        };
        let mut backend = Backend {
            header: header(0, null_mut()),
            device: 0x5678 as *mut c_void,
        };
        link(&mut upscale, &mut backend);
        assert_eq!(upscale.header.next, &raw mut backend.header);
        assert_eq!(backend.header.kind, HOST_BACKEND);
        assert_eq!(backend.header.next, &raw mut version);
        assert_eq!(backend.device, 0x5678 as *mut c_void);
        // Without a console backend right after it, ours goes in front.
        let mut upscale = CreateUpscale {
            header: header(CREATE_UPSCALE, &raw mut version),
            ..upscale
        };
        link(&mut upscale, &mut backend);
        assert_eq!(backend.header.next, &raw mut version);
    }

    /// Without the PC build the title's own DLL serves its imports.
    #[test]
    fn without_the_dll_the_titles_own_runs() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load(dir.path()).err().unwrap().contains(DLL));
        assert!(!serving());
        let symbol = victory_pe::ImportSymbol::Name {
            hint: 0,
            name: "ffxCreateContext".into(),
        };
        let resolver = crate::HleResolver::new(crate::HostPolicy::none());
        assert_eq!(
            resolver.classify("amd_fidelityfx_loader_xbox.dll", &symbol),
            None
        );
    }

    #[test]
    fn resource_states_read_as_the_pc_backend_reads_them() {
        assert_eq!(host_state(0xc), Some(0xc0));
        assert_eq!(host_state(0x2), Some(0x8));
        assert_eq!(host_state(0x200), Some(0x10));
        assert_eq!(host_state(0x14), None);
    }

    /// The interface plane's host state, told back to frame generation's
    /// swap chain as the FidelityFX state it came from.
    #[test]
    fn framegen_host_states_read_back_as_fidelityfx_states() {
        for ffx in [0x1, 0x2, 0x4, 0x8, 0xc, 0x10, 0x20, 0x100, 0x200] {
            let host = host_state(ffx).unwrap();
            assert_eq!(framegen::ffx_state(host), Some(ffx), "{ffx:#x}");
        }
        assert_eq!(framegen::ffx_state(0x2000), None);
    }

    /// Each present takes the oldest frame whose lists went to the queue;
    /// one may wait behind it, more are dropped; none: shown without one.
    #[test]
    fn framegen_presents_take_frames_in_queue_order() {
        use std::collections::VecDeque;
        let mut pending = VecDeque::from([7]);
        assert_eq!(framegen::take_frame(&mut pending), (Some(7), 0));
        assert_eq!(framegen::take_frame(&mut pending), (None, 0));
        // The next frame's upscaling reached the queue before this present.
        let mut pending = VecDeque::from([8, 9]);
        assert_eq!(framegen::take_frame(&mut pending), (Some(8), 0));
        pending.push_back(10);
        assert_eq!(framegen::take_frame(&mut pending), (Some(9), 0));
        // Fallen behind: the oldest go.
        let mut pending = VecDeque::from([1, 2, 3, 4, 5]);
        assert_eq!(framegen::take_frame(&mut pending), (Some(4), 3));
        assert_eq!(pending, VecDeque::from([5]));
    }

    #[test]
    fn framegen_prefers_an_analytic_generation() {
        let all = |names: &[&str]| names.iter().enumerate().map(|(i, n)| (i as u64 + 1, n.to_string())).collect::<Vec<_>>();
        let offered = all(&["4.0.2", "3.1.5", "3.1.6"]);
        assert_eq!(framegen::pick_generation(&offered, None), Some(2));
        assert_eq!(framegen::pick_generation(&offered, Some("4.0")), Some(0));
        assert_eq!(framegen::pick_generation(&offered, Some("3.1.5")), Some(1));
        // Asked for one there is not: the analytic one all the same.
        assert_eq!(framegen::pick_generation(&offered, Some("9")), Some(2));
        // Only the learned one: the SDK's default.
        assert_eq!(framegen::pick_generation(&all(&["4.0.2"]), None), None);
        assert_eq!(framegen::pick_generation(&[], None), None);
        // "3.10" is newer than "3.9".
        assert_eq!(framegen::pick_generation(&all(&["3.9.0", "3.10.1"]), None), Some(1));
        // The swap chain follows the generation's major version.
        let chains = all(&["4.0.0", "3.1.6", "3.1.4"]);
        assert_eq!(framegen::pick_swap_chain(&chains, None, Some("3.1.6")), Some(1));
        assert_eq!(framegen::pick_swap_chain(&chains, None, None), None);
        assert_eq!(framegen::pick_swap_chain(&chains, Some("4"), Some("3.1.6")), Some(0));
        assert_eq!(framegen::pick_swap_chain(&all(&["4.0.0"]), None, Some("3.1.6")), None);
    }

    /// Frame generation's swap chain is presented by the submitting thread
    /// unless async workloads are on and a thread of its own is asked for.
    #[test]
    fn framegen_presents_on_the_submitting_thread_by_default() {
        assert!(!framegen::present_thread(None, false));
        assert!(!framegen::present_thread(Some("1"), false));
        assert!(!framegen::present_thread(None, true));
        assert!(!framegen::present_thread(Some("0"), true));
        assert!(framegen::present_thread(Some("1"), true));
    }

    /// The title's upscaler flags (0x29: high dynamic range, inverted depth,
    /// auto exposure) as frame generation's: inverted depth alone.
    #[test]
    fn framegen_takes_the_upscalers_depth_and_motion_flags() {
        assert_eq!(framegen::creation_flags(0x29), 0x8);
        assert_eq!(framegen::creation_flags(0x1f), 0x1e);
        assert_eq!(framegen::creation_flags(0x1), 0);
    }
}
