//! Self-contained LADSPA 1.1 C ABI plugin export for PipeWire `libpipewire-module-filter-chain`
//! and any Linux DAW / host (Ardour, Carla, Reaper, Audacity, OBS).
//!
//! Zero control knobs required: 100% automatic studio broadcast vocal chain.

use crate::dsp::ApolloProcessor;
use crate::monitor::{self, Listener};
use std::ffi::{c_char, c_int, c_ulong, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

pub type LadspaData = f32;
pub type LadspaProperties = c_int;
pub type LadspaPortDescriptor = c_int;
pub type LadspaPortRangeHintDescriptor = c_int;
pub type LadspaHandle = *mut c_void;

pub const LADSPA_PROPERTY_REALTIME: LadspaProperties = 0x1;
pub const LADSPA_PROPERTY_HARD_RT_CAPABLE: LadspaProperties = 0x4;

pub const LADSPA_PORT_INPUT: LadspaPortDescriptor = 0x1;
pub const LADSPA_PORT_OUTPUT: LadspaPortDescriptor = 0x2;
pub const LADSPA_PORT_AUDIO: LadspaPortDescriptor = 0x8;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct LadspaPortRangeHint {
    pub hint_descriptor: LadspaPortRangeHintDescriptor,
    pub lower_bound: LadspaData,
    pub upper_bound: LadspaData,
}

#[repr(C)]
pub struct LadspaDescriptor {
    pub unique_id: c_ulong,
    pub label: *const c_char,
    pub properties: LadspaProperties,
    pub name: *const c_char,
    pub maker: *const c_char,
    pub copyright: *const c_char,
    pub port_count: c_ulong,
    pub port_descriptors: *const LadspaPortDescriptor,
    pub port_names: *const *const c_char,
    pub port_range_hints: *const LadspaPortRangeHint,
    pub implementation_data: *mut c_void,
    pub instantiate:
        Option<unsafe extern "C" fn(*const LadspaDescriptor, c_ulong) -> LadspaHandle>,
    pub connect_port: Option<unsafe extern "C" fn(LadspaHandle, c_ulong, *mut LadspaData)>,
    pub activate: Option<unsafe extern "C" fn(LadspaHandle)>,
    pub run: Option<unsafe extern "C" fn(LadspaHandle, c_ulong)>,
    pub run_adding: Option<unsafe extern "C" fn(LadspaHandle, c_ulong)>,
    pub set_run_adding_gain: Option<unsafe extern "C" fn(LadspaHandle, LadspaData)>,
    pub deactivate: Option<unsafe extern "C" fn(LadspaHandle)>,
    pub cleanup: Option<unsafe extern "C" fn(LadspaHandle)>,
}

unsafe impl Sync for LadspaDescriptor {}

struct PtrArray<const N: usize>([*const c_char; N]);
unsafe impl<const N: usize> Sync for PtrArray<N> {}

struct ApolloStereoInstance {
    dsp: ApolloProcessor,
    listener: Listener,
    in_l: *mut f32,
    in_r: *mut f32,
    out_l: *mut f32,
    out_r: *mut f32,
}

struct ApolloMonoInstance {
    dsp: ApolloProcessor,
    input: *mut f32,
    output: *mut f32,
}

// --- Stereo (Dual-Mono Studio Mic) Plugin Callbacks ---

unsafe extern "C" fn instantiate_stereo(
    _descriptor: *const LadspaDescriptor,
    sample_rate: c_ulong,
) -> LadspaHandle {
    let res = catch_unwind(|| {
        let sr = if sample_rate == 0 {
            48000.0
        } else {
            sample_rate as f64
        };
        let inst = Box::new(ApolloStereoInstance {
            dsp: ApolloProcessor::new(sr),
            listener: Listener::new(sr),
            in_l: ptr::null_mut(),
            in_r: ptr::null_mut(),
            out_l: ptr::null_mut(),
            out_r: ptr::null_mut(),
        });
        Box::into_raw(inst) as LadspaHandle
    });
    res.unwrap_or(ptr::null_mut())
}

unsafe extern "C" fn connect_port_stereo(
    instance: LadspaHandle,
    port: c_ulong,
    data_location: *mut LadspaData,
) {
    if instance.is_null() {
        return;
    }
    let inst = &mut *(instance as *mut ApolloStereoInstance);
    match port {
        0 => inst.in_l = data_location,
        1 => inst.in_r = data_location,
        2 => inst.out_l = data_location,
        3 => inst.out_r = data_location,
        _ => {}
    }
}

unsafe extern "C" fn activate_stereo(instance: LadspaHandle) {
    if instance.is_null() {
        return;
    }
    let inst = &mut *(instance as *mut ApolloStereoInstance);
    let _ = catch_unwind(AssertUnwindSafe(|| {
        inst.dsp.reset();
    }));
}

unsafe extern "C" fn run_stereo(instance: LadspaHandle, sample_count: c_ulong) {
    if instance.is_null() {
        return;
    }
    let inst = &mut *(instance as *mut ApolloStereoInstance);
    if inst.in_l.is_null() || inst.in_r.is_null() || inst.out_l.is_null() || inst.out_r.is_null() {
        return;
    }
    let n = sample_count as usize;
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // Sample-by-sample read-before-write ensures 100% safety even when buffers alias in-place
        inst.listener.begin(n);
        for i in 0..n {
            let l = *inst.in_l.add(i);
            let r = *inst.in_r.add(i);
            // Speaker sound goes first; on headphones this returns its input unchanged.
            let mic = inst.listener.process(0.5 * (l + r));
            let y = inst.dsp.process_sample(mic);
            *inst.out_l.add(i) = y;
            *inst.out_r.add(i) = y;
        }
        inst.listener.end();
    }));
}

unsafe extern "C" fn deactivate_stereo(_instance: LadspaHandle) {}

unsafe extern "C" fn cleanup_stereo(instance: LadspaHandle) {
    if !instance.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(instance as *mut ApolloStereoInstance));
        }));
    }
}

// --- Mono Plugin Callbacks ---

unsafe extern "C" fn instantiate_mono(
    _descriptor: *const LadspaDescriptor,
    sample_rate: c_ulong,
) -> LadspaHandle {
    let res = catch_unwind(|| {
        let sr = if sample_rate == 0 {
            48000.0
        } else {
            sample_rate as f64
        };
        let inst = Box::new(ApolloMonoInstance {
            dsp: ApolloProcessor::new(sr),
            input: ptr::null_mut(),
            output: ptr::null_mut(),
        });
        Box::into_raw(inst) as LadspaHandle
    });
    res.unwrap_or(ptr::null_mut())
}

unsafe extern "C" fn connect_port_mono(
    instance: LadspaHandle,
    port: c_ulong,
    data_location: *mut LadspaData,
) {
    if instance.is_null() {
        return;
    }
    let inst = &mut *(instance as *mut ApolloMonoInstance);
    match port {
        0 => inst.input = data_location,
        1 => inst.output = data_location,
        _ => {}
    }
}

unsafe extern "C" fn activate_mono(instance: LadspaHandle) {
    if instance.is_null() {
        return;
    }
    let inst = &mut *(instance as *mut ApolloMonoInstance);
    let _ = catch_unwind(AssertUnwindSafe(|| {
        inst.dsp.reset();
    }));
}

unsafe extern "C" fn run_mono(instance: LadspaHandle, sample_count: c_ulong) {
    if instance.is_null() {
        return;
    }
    let inst = &mut *(instance as *mut ApolloMonoInstance);
    if inst.input.is_null() || inst.output.is_null() {
        return;
    }
    let n = sample_count as usize;
    let _ = catch_unwind(AssertUnwindSafe(|| {
        for i in 0..n {
            let x = *inst.input.add(i);
            let y = inst.dsp.process_sample(x);
            *inst.output.add(i) = y;
        }
    }));
}

unsafe extern "C" fn deactivate_mono(_instance: LadspaHandle) {}

unsafe extern "C" fn cleanup_mono(instance: LadspaHandle) {
    if !instance.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(instance as *mut ApolloMonoInstance));
        }));
    }
}

// --- Playback Reference (feeds the stereo plugin above) ---
//
// PipeWire never runs a filter without outputs, so this one has two that stay silent.

unsafe extern "C" fn instantiate_reference(
    _descriptor: *const LadspaDescriptor,
    _sample_rate: c_ulong,
) -> LadspaHandle {
    Box::into_raw(Box::new([ptr::null_mut::<LadspaData>(); 4])) as LadspaHandle
}

unsafe extern "C" fn connect_port_reference(
    instance: LadspaHandle,
    port: c_ulong,
    data_location: *mut LadspaData,
) {
    if !instance.is_null() && port < 4 {
        (*(instance as *mut [*mut LadspaData; 4]))[port as usize] = data_location;
    }
}

unsafe extern "C" fn run_reference(instance: LadspaHandle, sample_count: c_ulong) {
    if instance.is_null() {
        return;
    }
    let [l, r, out_l, out_r] = *(instance as *const [*mut LadspaData; 4]);
    if !l.is_null() && !r.is_null() {
        monitor::publish(sample_count as usize, |i| (*l.add(i), *r.add(i)));
    }
    for out in [out_l, out_r] {
        if !out.is_null() {
            ptr::write_bytes(out, 0, sample_count as usize);
        }
    }
}

unsafe extern "C" fn cleanup_reference(instance: LadspaHandle) {
    if !instance.is_null() {
        drop(Box::from_raw(instance as *mut [*mut LadspaData; 4]));
    }
}

// --- Static Descriptors ---

const ZERO_HINT: LadspaPortRangeHint = LadspaPortRangeHint {
    hint_descriptor: 0,
    lower_bound: 0.0,
    upper_bound: 0.0,
};

static STEREO_PORT_DESCRIPTORS: [LadspaPortDescriptor; 4] = [
    LADSPA_PORT_INPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_INPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_OUTPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_OUTPUT | LADSPA_PORT_AUDIO,
];

static STEREO_PORT_NAMES: PtrArray<4> = PtrArray([
    c"Input L".as_ptr(),
    c"Input R".as_ptr(),
    c"Output L".as_ptr(),
    c"Output R".as_ptr(),
]);

static STEREO_PORT_HINTS: [LadspaPortRangeHint; 4] = [ZERO_HINT; 4];

static STEREO_DESCRIPTOR: LadspaDescriptor = LadspaDescriptor {
    unique_id: 0x4150_4C32,
    label: c"apollo_broadcast_stereo".as_ptr(),
    properties: LADSPA_PROPERTY_REALTIME | LADSPA_PROPERTY_HARD_RT_CAPABLE,
    name: c"Apollo Studio Broadcast Vocal Chain (Stereo Mic)".as_ptr(),
    maker: c"audio-rs".as_ptr(),
    copyright: c"MIT".as_ptr(),
    port_count: 4,
    port_descriptors: STEREO_PORT_DESCRIPTORS.as_ptr(),
    port_names: STEREO_PORT_NAMES.0.as_ptr(),
    port_range_hints: STEREO_PORT_HINTS.as_ptr(),
    implementation_data: ptr::null_mut(),
    instantiate: Some(instantiate_stereo),
    connect_port: Some(connect_port_stereo),
    activate: Some(activate_stereo),
    run: Some(run_stereo),
    run_adding: None,
    set_run_adding_gain: None,
    deactivate: Some(deactivate_stereo),
    cleanup: Some(cleanup_stereo),
};

static MONO_PORT_DESCRIPTORS: [LadspaPortDescriptor; 2] = [
    LADSPA_PORT_INPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_OUTPUT | LADSPA_PORT_AUDIO,
];

static MONO_PORT_NAMES: PtrArray<2> = PtrArray([c"Input".as_ptr(), c"Output".as_ptr()]);

static MONO_PORT_HINTS: [LadspaPortRangeHint; 2] = [ZERO_HINT; 2];

static MONO_DESCRIPTOR: LadspaDescriptor = LadspaDescriptor {
    unique_id: 0x4150_4C31,
    label: c"apollo_broadcast_mono".as_ptr(),
    properties: LADSPA_PROPERTY_REALTIME | LADSPA_PROPERTY_HARD_RT_CAPABLE,
    name: c"Apollo Studio Broadcast Vocal Chain (Mono)".as_ptr(),
    maker: c"audio-rs".as_ptr(),
    copyright: c"MIT".as_ptr(),
    port_count: 2,
    port_descriptors: MONO_PORT_DESCRIPTORS.as_ptr(),
    port_names: MONO_PORT_NAMES.0.as_ptr(),
    port_range_hints: MONO_PORT_HINTS.as_ptr(),
    implementation_data: ptr::null_mut(),
    instantiate: Some(instantiate_mono),
    connect_port: Some(connect_port_mono),
    activate: Some(activate_mono),
    run: Some(run_mono),
    run_adding: None,
    set_run_adding_gain: None,
    deactivate: Some(deactivate_mono),
    cleanup: Some(cleanup_mono),
};

static REFERENCE_PORT_NAMES: PtrArray<4> = PtrArray([
    c"Playback L".as_ptr(),
    c"Playback R".as_ptr(),
    c"Silence L".as_ptr(),
    c"Silence R".as_ptr(),
]);

static REFERENCE_DESCRIPTOR: LadspaDescriptor = LadspaDescriptor {
    unique_id: 0x4150_4C33,
    label: c"apollo_reference".as_ptr(),
    properties: LADSPA_PROPERTY_REALTIME | LADSPA_PROPERTY_HARD_RT_CAPABLE,
    name: c"Apollo Playback Reference".as_ptr(),
    maker: c"audio-rs".as_ptr(),
    copyright: c"MIT".as_ptr(),
    port_count: 4,
    port_descriptors: STEREO_PORT_DESCRIPTORS.as_ptr(),
    port_names: REFERENCE_PORT_NAMES.0.as_ptr(),
    port_range_hints: STEREO_PORT_HINTS.as_ptr(),
    implementation_data: ptr::null_mut(),
    instantiate: Some(instantiate_reference),
    connect_port: Some(connect_port_reference),
    activate: None,
    run: Some(run_reference),
    run_adding: None,
    set_run_adding_gain: None,
    deactivate: None,
    cleanup: Some(cleanup_reference),
};

/// Standard LADSPA 1.1 entry point discovered by PipeWire & Linux audio hosts.
///
/// # Safety
///
/// Safe to call with any index. The host must use the descriptor as the LADSPA standard says.
#[no_mangle]
pub unsafe extern "C" fn ladspa_descriptor(index: c_ulong) -> *const LadspaDescriptor {
    match index {
        0 => &STEREO_DESCRIPTOR,
        1 => &MONO_DESCRIPTOR,
        2 => &REFERENCE_DESCRIPTOR,
        _ => ptr::null(),
    }
}
