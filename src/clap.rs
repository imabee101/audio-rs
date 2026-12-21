//! CLAP 1.x plugin export, written directly against the published C ABI.

use crate::dsp::ApolloProcessor;
use crate::plugin::{self, copy_str, guard};
use std::ffi::{c_char, c_void, CStr};
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Version(u32, u32, u32);
const VERSION: Version = Version(1, 2, 2);

#[repr(C)]
pub struct Entry {
    clap_version: Version,
    init: unsafe extern "C" fn(*const c_char) -> bool,
    deinit: unsafe extern "C" fn(),
    get_factory: unsafe extern "C" fn(*const c_char) -> *const c_void,
}

#[repr(C)]
struct Descriptor {
    clap_version: Version,
    id: *const c_char,
    name: *const c_char,
    vendor: *const c_char,
    url: *const c_char,
    manual_url: *const c_char,
    support_url: *const c_char,
    version: *const c_char,
    description: *const c_char,
    features: *const *const c_char,
}
unsafe impl Sync for Descriptor {}

#[repr(C)]
struct Factory {
    get_plugin_count: unsafe extern "C" fn(*const Factory) -> u32,
    get_plugin_descriptor: unsafe extern "C" fn(*const Factory, u32) -> *const Descriptor,
    create_plugin:
        unsafe extern "C" fn(*const Factory, *const c_void, *const c_char) -> *const Plugin,
}

#[repr(C)]
struct Plugin {
    desc: *const Descriptor,
    plugin_data: *mut c_void,
    init: unsafe extern "C" fn(*const Plugin) -> bool,
    destroy: unsafe extern "C" fn(*const Plugin),
    activate: unsafe extern "C" fn(*const Plugin, f64, u32, u32) -> bool,
    deactivate: unsafe extern "C" fn(*const Plugin),
    start_processing: unsafe extern "C" fn(*const Plugin) -> bool,
    stop_processing: unsafe extern "C" fn(*const Plugin),
    reset: unsafe extern "C" fn(*const Plugin),
    process: unsafe extern "C" fn(*const Plugin, *const Process) -> i32,
    get_extension: unsafe extern "C" fn(*const Plugin, *const c_char) -> *const c_void,
    on_main_thread: unsafe extern "C" fn(*const Plugin),
}

#[repr(C)]
struct Process {
    steady_time: i64,
    frames_count: u32,
    transport: *const c_void,
    audio_inputs: *const AudioBuffer,
    audio_outputs: *mut AudioBuffer,
    audio_inputs_count: u32,
    audio_outputs_count: u32,
    in_events: *const c_void,
    out_events: *const c_void,
}

#[repr(C)]
struct AudioBuffer {
    data32: *mut *mut f32,
    data64: *mut *mut f64,
    channel_count: u32,
    latency: u32,
    constant_mask: u64,
}

#[repr(C)]
struct AudioPortInfo {
    id: u32,
    name: [c_char; 256],
    flags: u32,
    channel_count: u32,
    port_type: *const c_char,
    in_place_pair: u32,
}

#[repr(C)]
struct AudioPorts {
    count: unsafe extern "C" fn(*const Plugin, bool) -> u32,
    get: unsafe extern "C" fn(*const Plugin, u32, bool, *mut AudioPortInfo) -> bool,
}

#[repr(C)]
struct Latency {
    get: unsafe extern "C" fn(*const Plugin) -> u32,
}

const PROCESS_ERROR: i32 = 0;
const PROCESS_CONTINUE: i32 = 1;
const PORT_IS_MAIN: u32 = 1;

struct Features([*const c_char; 5]);
unsafe impl Sync for Features {}
static FEATURES: Features = Features([
    c"audio-effect".as_ptr(),
    c"restoration".as_ptr(),
    c"mono".as_ptr(),
    c"stereo".as_ptr(),
    ptr::null(),
]);

/// Hosts use this to find the plugin in saved projects. Never change it.
const ID: &CStr = c"com.github.imabee101.apollo-voice";

static DESCRIPTOR: Descriptor = Descriptor {
    clap_version: VERSION,
    id: ID.as_ptr(),
    name: plugin::NAME.as_ptr(),
    vendor: plugin::VENDOR.as_ptr(),
    url: plugin::URL.as_ptr(),
    manual_url: c"".as_ptr(),
    support_url: c"".as_ptr(),
    version: plugin::VERSION.as_ptr(),
    description: c"Automatic studio vocal chain".as_ptr(),
    features: FEATURES.0.as_ptr(),
};

static FACTORY: Factory = Factory {
    get_plugin_count: factory_count,
    get_plugin_descriptor: factory_descriptor,
    create_plugin: factory_create,
};

static AUDIO_PORTS: AudioPorts = AudioPorts {
    count: ports_count,
    get: ports_get,
};
static LATENCY: Latency = Latency { get: latency_get };

#[no_mangle]
#[allow(non_upper_case_globals)]
pub static clap_entry: Entry = Entry {
    clap_version: VERSION,
    init: entry_init,
    deinit: entry_deinit,
    get_factory: entry_factory,
};

unsafe extern "C" fn entry_init(_path: *const c_char) -> bool {
    true
}
unsafe extern "C" fn entry_deinit() {}
unsafe extern "C" fn entry_factory(id: *const c_char) -> *const c_void {
    if !id.is_null() && CStr::from_ptr(id) == c"clap.plugin-factory" {
        &FACTORY as *const Factory as *const c_void
    } else {
        ptr::null()
    }
}

unsafe extern "C" fn factory_count(_f: *const Factory) -> u32 {
    1
}
unsafe extern "C" fn factory_descriptor(_f: *const Factory, index: u32) -> *const Descriptor {
    if index == 0 {
        &DESCRIPTOR
    } else {
        ptr::null()
    }
}
unsafe extern "C" fn factory_create(
    _f: *const Factory,
    _host: *const c_void,
    id: *const c_char,
) -> *const Plugin {
    if id.is_null() || CStr::from_ptr(id) != ID {
        return ptr::null();
    }
    guard(ptr::null(), || {
        let dsp = Box::new(ApolloProcessor::new(48_000.0));
        Box::into_raw(Box::new(Plugin {
            desc: &DESCRIPTOR,
            plugin_data: Box::into_raw(dsp) as *mut c_void,
            init: plugin_init,
            destroy: plugin_destroy,
            activate: plugin_activate,
            deactivate: plugin_noop,
            start_processing: plugin_init,
            stop_processing: plugin_noop,
            reset: plugin_reset,
            process: plugin_process,
            get_extension: plugin_extension,
            on_main_thread: plugin_noop,
        })) as *const Plugin
    })
}

#[allow(clippy::mut_from_ref)]
unsafe fn dsp<'a>(p: *const Plugin) -> &'a mut ApolloProcessor {
    &mut *((*p).plugin_data as *mut ApolloProcessor)
}

unsafe extern "C" fn plugin_init(_p: *const Plugin) -> bool {
    true
}
unsafe extern "C" fn plugin_noop(_p: *const Plugin) {}
unsafe extern "C" fn plugin_destroy(p: *const Plugin) {
    drop(Box::from_raw((*p).plugin_data as *mut ApolloProcessor));
    drop(Box::from_raw(p as *mut Plugin));
}
unsafe extern "C" fn plugin_activate(p: *const Plugin, rate: f64, _min: u32, _max: u32) -> bool {
    guard(false, || {
        *dsp(p) = ApolloProcessor::new(rate);
        true
    })
}
unsafe extern "C" fn plugin_reset(p: *const Plugin) {
    dsp(p).reset();
}
unsafe extern "C" fn plugin_process(p: *const Plugin, process: *const Process) -> i32 {
    let io = &*process;
    if io.audio_outputs_count == 0 || io.audio_outputs.is_null() {
        return PROCESS_CONTINUE;
    }
    let out = &mut *io.audio_outputs;
    let (inputs, in_channels) = if io.audio_inputs_count == 0 || io.audio_inputs.is_null() {
        (ptr::null_mut(), 0)
    } else {
        let b = &*io.audio_inputs;
        (b.data32, b.channel_count)
    };
    out.constant_mask = 0;
    guard(PROCESS_ERROR, || {
        plugin::process_channels(
            dsp(p),
            inputs,
            in_channels as usize,
            out.data32,
            out.channel_count as usize,
            io.frames_count as usize,
        );
        PROCESS_CONTINUE
    })
}
unsafe extern "C" fn plugin_extension(_p: *const Plugin, id: *const c_char) -> *const c_void {
    if id.is_null() {
        return ptr::null();
    }
    let id = CStr::from_ptr(id);
    if id == c"clap.audio-ports" {
        &AUDIO_PORTS as *const AudioPorts as *const c_void
    } else if id == c"clap.latency" {
        &LATENCY as *const Latency as *const c_void
    } else {
        ptr::null()
    }
}

unsafe extern "C" fn ports_count(_p: *const Plugin, _input: bool) -> u32 {
    1
}
unsafe extern "C" fn ports_get(
    _p: *const Plugin,
    index: u32,
    input: bool,
    info: *mut AudioPortInfo,
) -> bool {
    if index != 0 || info.is_null() {
        return false;
    }
    let info = &mut *info;
    info.id = 0;
    copy_str(&mut info.name, if input { "Input" } else { "Output" });
    info.flags = PORT_IS_MAIN;
    info.channel_count = 2;
    info.port_type = c"stereo".as_ptr();
    info.in_place_pair = 0;
    true
}
unsafe extern "C" fn latency_get(p: *const Plugin) -> u32 {
    dsp(p).latency_samples() as u32
}
