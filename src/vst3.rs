//! VST3 plugin export, written directly against the published binary interface.
//!
//! One object implements `IComponent`, `IAudioProcessor` and `IEditController`. A COM interface
//! pointer is a pointer to a vtable pointer, so the object starts with three of them and every
//! method steps back from its own slot to the start of the object.

use crate::dsp::ApolloProcessor;
use crate::plugin::{self, copy_str, guard};
use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

type Obj = *mut c_void;
type Res = i32;
type Uid = [u8; 16];

const OK: Res = 0;
const FALSE: Res = 1;
#[cfg(windows)]
mod codes {
    pub const NO_INTERFACE: i32 = 0x8000_4002_u32 as i32;
    pub const INVALID_ARG: i32 = 0x8007_0057_u32 as i32;
    pub const NOT_IMPLEMENTED: i32 = 0x8000_4001_u32 as i32;
}
#[cfg(not(windows))]
mod codes {
    pub const NO_INTERFACE: i32 = -1;
    pub const INVALID_ARG: i32 = 2;
    pub const NOT_IMPLEMENTED: i32 = 3;
}
use codes::*;

/// Windows stores the first half in COM's mixed-endian GUID order. Everywhere else is big-endian.
const fn uid(a: u32, b: u32, c: u32, d: u32) -> Uid {
    let (a, b, c, d) = (a.to_be_bytes(), b.to_be_bytes(), c.to_be_bytes(), d.to_be_bytes());
    if cfg!(windows) {
        [
            a[3], a[2], a[1], a[0], b[1], b[0], b[3], b[2], c[0], c[1], c[2], c[3], d[0], d[1],
            d[2], d[3],
        ]
    } else {
        [
            a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3], d[0], d[1],
            d[2], d[3],
        ]
    }
}

const IID_UNKNOWN: Uid = uid(0, 0, 0xC000_0000, 0x0000_0046);
const IID_PLUGIN_BASE: Uid = uid(0x2288_8DDB, 0x156E_45AE, 0x8358_B348, 0x0819_0625);
const IID_FACTORY: Uid = uid(0x7A4D_811C, 0x5211_4A1F, 0xAED9_D2EE, 0x0B43_BF9F);
const IID_FACTORY2: Uid = uid(0x0007_B650, 0xF24B_4C0B, 0xA464_EDB9, 0xF00B_2ABB);
const IID_COMPONENT: Uid = uid(0xE831_FF31, 0xF2D5_4301, 0x928E_BBEE, 0x2569_7802);
const IID_PROCESSOR: Uid = uid(0x4204_3F99, 0xB7DA_453C, 0xA569_E79D, 0x9AAE_C33D);
const IID_CONTROLLER: Uid = uid(0xDCD7_BBE3, 0x7742_448D, 0xA874_AACC, 0x979C_759E);

/// Hosts use this to find the plugin in saved projects. Never change it.
const CLASS_ID: Uid = uid(0x4170_6F6C, 0x6C6F_566F, 0x6963_6543, 0x6861_696E);

const SPEAKER_STEREO: u64 = 0b11;
const SPEAKER_MONO: u64 = 1 << 19;

#[repr(C)]
struct FactoryInfo {
    vendor: [c_char; 64],
    url: [c_char; 256],
    email: [c_char; 128],
    flags: i32,
}
#[repr(C)]
struct ClassInfo {
    cid: Uid,
    cardinality: i32,
    category: [c_char; 32],
    name: [c_char; 64],
}
#[repr(C)]
struct ClassInfo2 {
    base: ClassInfo,
    class_flags: u32,
    sub_categories: [c_char; 128],
    vendor: [c_char; 64],
    version: [c_char; 64],
    sdk_version: [c_char; 64],
}
#[repr(C)]
struct BusInfo {
    media_type: i32,
    direction: i32,
    channel_count: i32,
    name: [u16; 128],
    bus_type: i32,
    flags: u32,
}
#[repr(C)]
struct ProcessSetup {
    process_mode: i32,
    symbolic_sample_size: i32,
    max_samples_per_block: i32,
    sample_rate: f64,
}
#[repr(C)]
struct AudioBusBuffers {
    num_channels: i32,
    silence_flags: u64,
    buffers: *mut *mut f32,
}
#[repr(C)]
struct ProcessData {
    process_mode: i32,
    symbolic_sample_size: i32,
    num_samples: i32,
    num_inputs: i32,
    num_outputs: i32,
    inputs: *mut AudioBusBuffers,
    outputs: *mut AudioBusBuffers,
    input_param_changes: Obj,
    output_param_changes: Obj,
    input_events: Obj,
    output_events: Obj,
    context: Obj,
}

#[repr(C)]
struct UnknownVtbl {
    query_interface: unsafe extern "system" fn(Obj, *const Uid, *mut Obj) -> Res,
    add_ref: unsafe extern "system" fn(Obj) -> u32,
    release: unsafe extern "system" fn(Obj) -> u32,
}
#[repr(C)]
struct FactoryVtbl {
    unknown: UnknownVtbl,
    get_factory_info: unsafe extern "system" fn(Obj, *mut FactoryInfo) -> Res,
    count_classes: unsafe extern "system" fn(Obj) -> i32,
    get_class_info: unsafe extern "system" fn(Obj, i32, *mut ClassInfo) -> Res,
    create_instance: unsafe extern "system" fn(Obj, *const Uid, *const Uid, *mut Obj) -> Res,
    get_class_info2: unsafe extern "system" fn(Obj, i32, *mut ClassInfo2) -> Res,
}
#[repr(C)]
struct BaseVtbl {
    unknown: UnknownVtbl,
    initialize: unsafe extern "system" fn(Obj, Obj) -> Res,
    terminate: unsafe extern "system" fn(Obj) -> Res,
}
#[repr(C)]
struct ComponentVtbl {
    base: BaseVtbl,
    get_controller_class_id: unsafe extern "system" fn(Obj, *mut Uid) -> Res,
    set_io_mode: unsafe extern "system" fn(Obj, i32) -> Res,
    get_bus_count: unsafe extern "system" fn(Obj, i32, i32) -> i32,
    get_bus_info: unsafe extern "system" fn(Obj, i32, i32, i32, *mut BusInfo) -> Res,
    get_routing_info: unsafe extern "system" fn(Obj, Obj, Obj) -> Res,
    activate_bus: unsafe extern "system" fn(Obj, i32, i32, i32, u8) -> Res,
    set_active: unsafe extern "system" fn(Obj, u8) -> Res,
    set_state: unsafe extern "system" fn(Obj, Obj) -> Res,
    get_state: unsafe extern "system" fn(Obj, Obj) -> Res,
}
#[repr(C)]
struct ProcessorVtbl {
    unknown: UnknownVtbl,
    set_bus_arrangements:
        unsafe extern "system" fn(Obj, *const u64, i32, *const u64, i32) -> Res,
    get_bus_arrangement: unsafe extern "system" fn(Obj, i32, i32, *mut u64) -> Res,
    can_process_sample_size: unsafe extern "system" fn(Obj, i32) -> Res,
    get_latency_samples: unsafe extern "system" fn(Obj) -> u32,
    setup_processing: unsafe extern "system" fn(Obj, *const ProcessSetup) -> Res,
    set_processing: unsafe extern "system" fn(Obj, u8) -> Res,
    process: unsafe extern "system" fn(Obj, *mut ProcessData) -> Res,
    get_tail_samples: unsafe extern "system" fn(Obj) -> u32,
}
#[repr(C)]
struct ControllerVtbl {
    base: BaseVtbl,
    set_component_state: unsafe extern "system" fn(Obj, Obj) -> Res,
    set_state: unsafe extern "system" fn(Obj, Obj) -> Res,
    get_state: unsafe extern "system" fn(Obj, Obj) -> Res,
    get_parameter_count: unsafe extern "system" fn(Obj) -> i32,
    get_parameter_info: unsafe extern "system" fn(Obj, i32, Obj) -> Res,
    get_param_string_by_value: unsafe extern "system" fn(Obj, u32, f64, *mut u16) -> Res,
    get_param_value_by_string: unsafe extern "system" fn(Obj, u32, *const u16, *mut f64) -> Res,
    normalized_param_to_plain: unsafe extern "system" fn(Obj, u32, f64) -> f64,
    plain_param_to_normalized: unsafe extern "system" fn(Obj, u32, f64) -> f64,
    get_param_normalized: unsafe extern "system" fn(Obj, u32) -> f64,
    set_param_normalized: unsafe extern "system" fn(Obj, u32, f64) -> Res,
    set_component_handler: unsafe extern "system" fn(Obj, Obj) -> Res,
    create_view: unsafe extern "system" fn(Obj, *const c_char) -> Obj,
}

#[repr(C)]
struct Effect {
    component: &'static ComponentVtbl,
    processor: &'static ProcessorVtbl,
    controller: &'static ControllerVtbl,
    refs: AtomicU32,
    sample_rate: f64,
    in_channels: i32,
    out_channels: i32,
    dsp: ApolloProcessor,
}

const COMPONENT: usize = 0;
const PROCESSOR: usize = 1;
const CONTROLLER: usize = 2;

/// Recovers the object from the interface pointer in slot `SLOT`.
unsafe fn effect<const SLOT: usize>(this: Obj) -> *mut Effect {
    (this as *mut *const c_void).sub(SLOT) as *mut Effect
}

const fn unknown<const SLOT: usize>() -> UnknownVtbl {
    UnknownVtbl {
        query_interface: query_interface::<SLOT>,
        add_ref: add_ref::<SLOT>,
        release: release::<SLOT>,
    }
}
const fn base<const SLOT: usize>() -> BaseVtbl {
    BaseVtbl {
        unknown: unknown::<SLOT>(),
        initialize: accept_obj,
        terminate: accept,
    }
}

static COMPONENT_VTBL: ComponentVtbl = ComponentVtbl {
    base: base::<COMPONENT>(),
    get_controller_class_id,
    set_io_mode,
    get_bus_count,
    get_bus_info,
    get_routing_info,
    activate_bus,
    set_active,
    set_state: accept_obj,
    get_state: accept_obj,
};
static PROCESSOR_VTBL: ProcessorVtbl = ProcessorVtbl {
    unknown: unknown::<PROCESSOR>(),
    set_bus_arrangements,
    get_bus_arrangement,
    can_process_sample_size,
    get_latency_samples,
    setup_processing,
    set_processing,
    process,
    get_tail_samples: get_latency_samples,
};
static CONTROLLER_VTBL: ControllerVtbl = ControllerVtbl {
    base: base::<CONTROLLER>(),
    set_component_state: accept_obj,
    set_state: accept_obj,
    get_state: accept_obj,
    get_parameter_count,
    get_parameter_info,
    get_param_string_by_value,
    get_param_value_by_string,
    normalized_param_to_plain: param_identity,
    plain_param_to_normalized: param_identity,
    get_param_normalized,
    set_param_normalized,
    set_component_handler: accept_obj,
    create_view,
};

unsafe extern "system" fn query_interface<const SLOT: usize>(
    this: Obj,
    iid: *const Uid,
    out: *mut Obj,
) -> Res {
    if iid.is_null() || out.is_null() {
        return INVALID_ARG;
    }
    let slot = match *iid {
        IID_UNKNOWN | IID_PLUGIN_BASE | IID_COMPONENT => COMPONENT,
        IID_PROCESSOR => PROCESSOR,
        IID_CONTROLLER => CONTROLLER,
        _ => {
            *out = ptr::null_mut();
            return NO_INTERFACE;
        }
    };
    let e = effect::<SLOT>(this);
    (*e).refs.fetch_add(1, Ordering::Relaxed);
    *out = (e as *mut *const c_void).add(slot) as Obj;
    OK
}
unsafe extern "system" fn add_ref<const SLOT: usize>(this: Obj) -> u32 {
    (*effect::<SLOT>(this)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn release<const SLOT: usize>(this: Obj) -> u32 {
    let e = effect::<SLOT>(this);
    let left = (*e).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        drop(Box::from_raw(e));
    }
    left
}

unsafe extern "system" fn accept(_this: Obj) -> Res {
    OK
}
/// There are no parameters, so there is no state to save or restore.
unsafe extern "system" fn accept_obj(_this: Obj, _arg: Obj) -> Res {
    OK
}

// --- IComponent ---

unsafe extern "system" fn get_controller_class_id(_this: Obj, _cid: *mut Uid) -> Res {
    // The component is its own controller; hosts query it for IEditController.
    FALSE
}
unsafe extern "system" fn set_io_mode(_this: Obj, _mode: i32) -> Res {
    NOT_IMPLEMENTED
}
unsafe extern "system" fn get_bus_count(_this: Obj, media: i32, _dir: i32) -> i32 {
    (media == 0) as i32
}
unsafe extern "system" fn get_bus_info(
    this: Obj,
    media: i32,
    dir: i32,
    index: i32,
    info: *mut BusInfo,
) -> Res {
    if media != 0 || index != 0 || !(0..=1).contains(&dir) || info.is_null() {
        return INVALID_ARG;
    }
    let e = &*effect::<COMPONENT>(this);
    let info = &mut *info;
    info.media_type = 0;
    info.direction = dir;
    info.channel_count = if dir == 0 { e.in_channels } else { e.out_channels };
    info.name = [0; 128];
    let name = if dir == 0 { "Input" } else { "Output" };
    for (d, s) in info.name.iter_mut().zip(name.encode_utf16()) {
        *d = s;
    }
    info.bus_type = 0;
    info.flags = 1; // active by default
    OK
}
unsafe extern "system" fn get_routing_info(_this: Obj, _i: Obj, _o: Obj) -> Res {
    NOT_IMPLEMENTED
}
unsafe extern "system" fn activate_bus(
    _this: Obj,
    media: i32,
    dir: i32,
    index: i32,
    _state: u8,
) -> Res {
    if media == 0 && index == 0 && (0..=1).contains(&dir) {
        OK
    } else {
        INVALID_ARG
    }
}
unsafe extern "system" fn set_active(this: Obj, state: u8) -> Res {
    let e = &mut *effect::<COMPONENT>(this);
    if state != 0 {
        e.dsp.reset();
    }
    OK
}

// --- IAudioProcessor ---

fn channels(arrangement: u64) -> Option<i32> {
    match arrangement {
        SPEAKER_MONO => Some(1),
        SPEAKER_STEREO => Some(2),
        _ => None,
    }
}
unsafe extern "system" fn set_bus_arrangements(
    this: Obj,
    inputs: *const u64,
    num_ins: i32,
    outputs: *const u64,
    num_outs: i32,
) -> Res {
    if num_ins != 1 || num_outs != 1 || inputs.is_null() || outputs.is_null() {
        return FALSE;
    }
    match (channels(*inputs), channels(*outputs)) {
        (Some(i), Some(o)) => {
            let e = &mut *effect::<PROCESSOR>(this);
            e.in_channels = i;
            e.out_channels = o;
            OK
        }
        _ => FALSE,
    }
}
unsafe extern "system" fn get_bus_arrangement(
    this: Obj,
    dir: i32,
    index: i32,
    arr: *mut u64,
) -> Res {
    if index != 0 || !(0..=1).contains(&dir) || arr.is_null() {
        return INVALID_ARG;
    }
    let e = &*effect::<PROCESSOR>(this);
    let n = if dir == 0 { e.in_channels } else { e.out_channels };
    *arr = if n == 1 { SPEAKER_MONO } else { SPEAKER_STEREO };
    OK
}
unsafe extern "system" fn can_process_sample_size(_this: Obj, size: i32) -> Res {
    if size == 0 {
        OK
    } else {
        FALSE
    }
}
unsafe extern "system" fn get_latency_samples(this: Obj) -> u32 {
    (*effect::<PROCESSOR>(this)).dsp.latency_samples() as u32
}
unsafe extern "system" fn setup_processing(this: Obj, setup: *const ProcessSetup) -> Res {
    if setup.is_null() || (*setup).symbolic_sample_size != 0 {
        return FALSE;
    }
    let e = &mut *effect::<PROCESSOR>(this);
    let rate = (*setup).sample_rate;
    if rate != e.sample_rate {
        return guard(FALSE, || {
            e.dsp = ApolloProcessor::new(rate);
            e.sample_rate = rate;
            OK
        });
    }
    OK
}
unsafe extern "system" fn set_processing(_this: Obj, _state: u8) -> Res {
    OK
}
unsafe extern "system" fn process(this: Obj, data: *mut ProcessData) -> Res {
    if data.is_null() {
        return INVALID_ARG;
    }
    let d = &*data;
    // Hosts may send empty blocks just to flush parameters.
    if d.num_samples <= 0 || d.num_outputs < 1 || d.outputs.is_null() {
        return OK;
    }
    if d.symbolic_sample_size != 0 {
        return FALSE;
    }
    let out = &mut *d.outputs;
    let (inputs, n) = if d.num_inputs < 1 || d.inputs.is_null() {
        (ptr::null_mut(), 0)
    } else {
        ((*d.inputs).buffers, (*d.inputs).num_channels.max(0) as usize)
    };
    out.silence_flags = 0;
    let e = &mut *effect::<PROCESSOR>(this);
    guard(FALSE, || {
        plugin::process_channels(
            &mut e.dsp,
            inputs,
            n,
            out.buffers,
            out.num_channels.max(0) as usize,
            d.num_samples as usize,
        );
        OK
    })
}

// --- IEditController (no parameters, no window) ---

unsafe extern "system" fn get_parameter_count(_this: Obj) -> i32 {
    0
}
unsafe extern "system" fn get_parameter_info(_this: Obj, _index: i32, _info: Obj) -> Res {
    INVALID_ARG
}
unsafe extern "system" fn get_param_string_by_value(
    _this: Obj,
    _id: u32,
    _value: f64,
    _string: *mut u16,
) -> Res {
    INVALID_ARG
}
unsafe extern "system" fn get_param_value_by_string(
    _this: Obj,
    _id: u32,
    _string: *const u16,
    _value: *mut f64,
) -> Res {
    INVALID_ARG
}
unsafe extern "system" fn param_identity(_this: Obj, _id: u32, value: f64) -> f64 {
    value
}
unsafe extern "system" fn get_param_normalized(_this: Obj, _id: u32) -> f64 {
    0.0
}
unsafe extern "system" fn set_param_normalized(_this: Obj, _id: u32, _value: f64) -> Res {
    INVALID_ARG
}
unsafe extern "system" fn create_view(_this: Obj, _name: *const c_char) -> Obj {
    ptr::null_mut()
}

// --- Factory (a static, so reference counts are nominal) ---

#[repr(C)]
#[allow(dead_code)] // read by the host through the interface pointer
struct StaticFactory(&'static FactoryVtbl);
static FACTORY: StaticFactory = StaticFactory(&FACTORY_VTBL);
static FACTORY_VTBL: FactoryVtbl = FactoryVtbl {
    unknown: UnknownVtbl {
        query_interface: factory_query,
        add_ref: factory_ref,
        release: factory_ref,
    },
    get_factory_info,
    count_classes,
    get_class_info,
    create_instance,
    get_class_info2,
};

unsafe extern "system" fn factory_query(this: Obj, iid: *const Uid, out: *mut Obj) -> Res {
    if iid.is_null() || out.is_null() {
        return INVALID_ARG;
    }
    if matches!(*iid, IID_UNKNOWN | IID_FACTORY | IID_FACTORY2) {
        *out = this;
        OK
    } else {
        *out = ptr::null_mut();
        NO_INTERFACE
    }
}
unsafe extern "system" fn factory_ref(_this: Obj) -> u32 {
    1
}
unsafe extern "system" fn get_factory_info(_this: Obj, info: *mut FactoryInfo) -> Res {
    if info.is_null() {
        return INVALID_ARG;
    }
    let info = &mut *info;
    copy_str(&mut info.vendor, plugin::VENDOR.to_str().unwrap_or(""));
    copy_str(&mut info.url, plugin::URL.to_str().unwrap_or(""));
    copy_str(&mut info.email, "");
    info.flags = 16; // strings are Unicode
    OK
}
unsafe extern "system" fn count_classes(_this: Obj) -> i32 {
    1
}
fn fill_class(info: &mut ClassInfo) {
    info.cid = CLASS_ID;
    info.cardinality = 0x7FFF_FFFF;
    copy_str(&mut info.category, "Audio Module Class");
    copy_str(&mut info.name, plugin::NAME.to_str().unwrap_or(""));
}
unsafe extern "system" fn get_class_info(_this: Obj, index: i32, info: *mut ClassInfo) -> Res {
    if index != 0 || info.is_null() {
        return INVALID_ARG;
    }
    fill_class(&mut *info);
    OK
}
unsafe extern "system" fn get_class_info2(_this: Obj, index: i32, info: *mut ClassInfo2) -> Res {
    if index != 0 || info.is_null() {
        return INVALID_ARG;
    }
    let info = &mut *info;
    fill_class(&mut info.base);
    info.class_flags = 0;
    copy_str(&mut info.sub_categories, "Fx|Restoration");
    copy_str(&mut info.vendor, plugin::VENDOR.to_str().unwrap_or(""));
    copy_str(&mut info.version, plugin::VERSION.to_str().unwrap_or(""));
    copy_str(&mut info.sdk_version, "VST 3.7");
    OK
}
unsafe extern "system" fn create_instance(
    _this: Obj,
    cid: *const Uid,
    iid: *const Uid,
    out: *mut Obj,
) -> Res {
    if cid.is_null() || iid.is_null() || out.is_null() {
        return INVALID_ARG;
    }
    *out = ptr::null_mut();
    if *cid != CLASS_ID {
        return NO_INTERFACE;
    }
    let e = guard(ptr::null_mut(), || {
        Box::into_raw(Box::new(Effect {
            component: &COMPONENT_VTBL,
            processor: &PROCESSOR_VTBL,
            controller: &CONTROLLER_VTBL,
            refs: AtomicU32::new(1),
            sample_rate: 48_000.0,
            in_channels: 2,
            out_channels: 2,
            dsp: ApolloProcessor::new(48_000.0),
        }))
    });
    if e.is_null() {
        return FALSE;
    }
    let res = query_interface::<COMPONENT>(e as Obj, iid, out);
    release::<COMPONENT>(e as Obj);
    res
}

#[no_mangle]
pub extern "system" fn GetPluginFactory() -> *mut c_void {
    &FACTORY as *const StaticFactory as *mut c_void
}

// Module entry points, one pair per platform.
#[cfg(target_os = "linux")]
#[no_mangle]
pub extern "C" fn ModuleEntry(_library: *mut c_void) -> bool {
    true
}
#[cfg(target_os = "linux")]
#[no_mangle]
pub extern "C" fn ModuleExit() -> bool {
    true
}
#[cfg(target_os = "macos")]
#[no_mangle]
pub extern "C" fn bundleEntry(_bundle: *mut c_void) -> bool {
    true
}
#[cfg(target_os = "macos")]
#[no_mangle]
pub extern "C" fn bundleExit() -> bool {
    true
}
#[cfg(windows)]
#[no_mangle]
pub extern "system" fn InitDll() -> bool {
    true
}
#[cfg(windows)]
#[no_mangle]
pub extern "system" fn ExitDll() -> bool {
    true
}
