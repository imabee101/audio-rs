//! Windows audio through WASAPI shared mode. Windows converts both ends to 48 kHz stereo float.

use super::{bridge, Capture, Device, Playback};
use std::ffi::c_void;
use std::ptr;
use std::sync::mpsc;

type Hr = i32;
type Obj = *mut c_void;

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

const CLSID_ENUMERATOR: Guid = Guid(0xbcde0395, 0xe52f, 0x467c, [0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e]);
const IID_ENUMERATOR: Guid = Guid(0xa95664d2, 0x9614, 0x4f35, [0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6]);
const IID_CLIENT: Guid = Guid(0x1cb9ad4c, 0xdbfa, 0x4c32, [0xb1, 0x78, 0xc2, 0xf5, 0x68, 0xa7, 0x03, 0xb2]);
const IID_RENDER: Guid = Guid(0xf294acfc, 0x3146, 0x4483, [0xa7, 0xbf, 0xad, 0xdc, 0xa7, 0xc2, 0x60, 0xe2]);
const IID_CAPTURE: Guid = Guid(0xc8adbd64, 0xe71e, 0x48a0, [0xa4, 0xde, 0x18, 0x5c, 0x39, 0x5c, 0xd3, 0x17]);

#[repr(C)]
struct PropertyKey(Guid, u32);
const FRIENDLY_NAME: PropertyKey = PropertyKey(
    Guid(0xa45c254e, 0xdf1c, 0x4efd, [0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0]),
    14,
);

#[repr(C)]
struct PropVariant {
    vt: u16,
    reserved: [u16; 3],
    ptr: *mut u16,
    extra: usize,
}
const VT_LPWSTR: u16 = 31;

#[repr(C, packed)]
struct WaveFormat {
    tag: u16,
    channels: u16,
    rate: u32,
    bytes_per_sec: u32,
    block_align: u16,
    bits: u16,
    extra: u16,
}

#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(reserved: Obj, mode: u32) -> Hr;
    fn CoCreateInstance(cls: *const Guid, outer: Obj, ctx: u32, iid: *const Guid, out: *mut Obj) -> Hr;
    fn PropVariantClear(p: *mut PropVariant) -> Hr;
}
#[link(name = "kernel32")]
extern "system" {
    fn CreateEventW(attrs: Obj, manual: i32, initial: i32, name: *const u16) -> Obj;
    fn WaitForSingleObject(handle: Obj, ms: u32) -> u32;
}
#[link(name = "avrt")]
extern "system" {
    fn AvSetMmThreadCharacteristicsW(task: *const u16, index: *mut u32) -> Obj;
}

const CLSCTX_ALL: u32 = 23;
const RENDER: u32 = 0;
const CAPTURE: u32 = 1;
const ACTIVE: u32 = 1;
const EVENT_CALLBACK: u32 = 0x0004_0000;
const AUTO_CONVERT: u32 = 0x8000_0000;
const SRC_QUALITY: u32 = 0x0800_0000;
const BUFFER_SILENT: u32 = 2;
const RATE: u32 = 48_000;
const BUFFER_100NS: i64 = 200_000; // 20 ms

/// Owned COM pointer. Methods are called by vtable slot; 0-2 are IUnknown.
struct Com(Obj);
impl Com {
    unsafe fn slot(&self, n: usize) -> *const c_void {
        *(*(self.0 as *const *const *const c_void)).add(n)
    }
}
impl Drop for Com {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let release: unsafe extern "system" fn(Obj) -> u32 =
                    std::mem::transmute(self.slot(2));
                release(self.0);
            }
        }
    }
}
/// `call!(object, slot, (argument: Type, ...))`, returning an HRESULT.
macro_rules! call {
    ($o:expr, $slot:expr $(, $a:expr => $t:ty)*) => {{
        let f: unsafe extern "system" fn(Obj $(, $t)*) -> Hr = std::mem::transmute($o.slot($slot));
        f($o.0 $(, $a)*)
    }};
}

fn check(hr: Hr, what: &str) -> Result<(), String> {
    match hr as u32 {
        _ if hr >= 0 => Ok(()),
        0x8007_0005 => Err(format!(
            "{what}: access denied. Allow desktop apps in Settings > Privacy > Microphone."
        )),
        0x8889_0004 => Err(format!("{what}: the device was disconnected")),
        0x8889_000A => Err(format!("{what}: another app has exclusive use of the device")),
        code => Err(format!("{what} failed (0x{code:08X})")),
    }
}

unsafe fn enumerator() -> Result<Com, String> {
    CoInitializeEx(ptr::null_mut(), 0); // already-initialized is fine
    let mut p = Com(ptr::null_mut());
    check(
        CoCreateInstance(&CLSID_ENUMERATOR, ptr::null_mut(), CLSCTX_ALL, &IID_ENUMERATOR, &mut p.0),
        "Opening Windows audio",
    )?;
    Ok(p)
}

unsafe fn wide(p: *const u16) -> String {
    let len = (0..).take_while(|&i| *p.add(i) != 0).count();
    String::from_utf16_lossy(std::slice::from_raw_parts(p, len))
}

unsafe fn name(device: &Com) -> Option<String> {
    let mut store = Com(ptr::null_mut());
    if call!(device, 4, 0 => u32, &mut store.0 => *mut Obj) < 0 {
        return None;
    }
    let mut v = PropVariant { vt: 0, reserved: [0; 3], ptr: ptr::null_mut(), extra: 0 };
    let hr = call!(store, 5, &FRIENDLY_NAME => *const PropertyKey, &mut v => *mut PropVariant);
    let s = (hr >= 0 && v.vt == VT_LPWSTR && !v.ptr.is_null()).then(|| wide(v.ptr));
    PropVariantClear(&mut v);
    s
}

unsafe fn endpoints(e: &Com, flow: u32) -> Result<Vec<(String, Com)>, String> {
    let mut list = Com(ptr::null_mut());
    check(
        call!(e, 3, flow => u32, ACTIVE => u32, &mut list.0 => *mut Obj),
        "Listing audio devices",
    )?;
    let mut n = 0u32;
    check(call!(list, 3, &mut n => *mut u32), "Listing audio devices")?;
    let mut out = Vec::new();
    for i in 0..n {
        let mut d = Com(ptr::null_mut());
        if call!(list, 4, i => u32, &mut d.0 => *mut Obj) >= 0 {
            if let Some(s) = name(&d) {
                out.push((s, d));
            }
        }
    }
    Ok(out)
}

pub fn devices() -> Result<Vec<Device>, String> {
    unsafe {
        let e = enumerator()?;
        let mut d = Com(ptr::null_mut());
        let default = if call!(e, 4, CAPTURE => u32, 0 => u32, &mut d.0 => *mut Obj) >= 0 {
            name(&d)
        } else {
            None
        };
        let mut out = Vec::new();
        for (flow, input) in [(CAPTURE, true), (RENDER, false)] {
            for (name, _) in endpoints(&e, flow)? {
                out.push(Device {
                    default_input: input && default.as_ref() == Some(&name),
                    name,
                    input,
                    output: !input,
                });
            }
        }
        Ok(out)
    }
}

struct Stream {
    client: Com,
    service: Com,
    event: Obj,
    buffer: u32,
}

unsafe fn open(wanted: &str, flow: u32) -> Result<Stream, String> {
    let e = enumerator()?;
    let (_, device) = endpoints(&e, flow)?
        .into_iter()
        .find(|(n, _)| n == wanted)
        .ok_or_else(|| format!("{wanted} is no longer available"))?;
    let mut client = Com(ptr::null_mut());
    check(
        call!(device, 3, &IID_CLIENT => *const Guid, CLSCTX_ALL => u32, ptr::null_mut() => Obj, &mut client.0 => *mut Obj),
        wanted,
    )?;
    let format = WaveFormat {
        tag: 3, // IEEE float
        channels: 2,
        rate: RATE,
        bytes_per_sec: RATE * 8,
        block_align: 8,
        bits: 32,
        extra: 0,
    };
    check(
        call!(client, 3,
            0 => u32,
            EVENT_CALLBACK | AUTO_CONVERT | SRC_QUALITY => u32,
            BUFFER_100NS => i64,
            0 => i64,
            &format => *const WaveFormat,
            ptr::null() => *const Guid),
        wanted,
    )?;
    let mut buffer = 0u32;
    check(call!(client, 4, &mut buffer => *mut u32), wanted)?;
    let event = CreateEventW(ptr::null_mut(), 0, 0, ptr::null());
    check(call!(client, 13, event => Obj), wanted)?;
    let mut service = Com(ptr::null_mut());
    let iid = if flow == CAPTURE { &IID_CAPTURE } else { &IID_RENDER };
    check(call!(client, 14, iid => *const Guid, &mut service.0 => *mut Obj), wanted)?;
    Ok(Stream { client, service, event, buffer })
}

unsafe fn start(s: &Stream, what: &str) -> Result<(), String> {
    let task: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
    let mut index = 0;
    AvSetMmThreadCharacteristicsW(task.as_ptr(), &mut index);
    check(call!(s.client, 10), what)
}

/// Waits for the device; a long silence means it is gone or suspended.
unsafe fn wait(s: &Stream, what: &str) -> Result<(), String> {
    if WaitForSingleObject(s.event, 2000) == 0 {
        return Ok(());
    }
    let mut padding = 0u32;
    check(call!(s.client, 6, &mut padding => *mut u32), what)
}

unsafe fn capture_loop(input: &str, mut capture: Capture) -> Result<(), String> {
    let s = open(input, CAPTURE)?;
    start(&s, input)?;
    loop {
        wait(&s, input)?;
        loop {
            let mut packet = 0u32;
            check(call!(s.service, 5, &mut packet => *mut u32), input)?;
            if packet == 0 {
                break;
            }
            let (mut data, mut frames, mut flags) = (ptr::null_mut::<f32>(), 0u32, 0u32);
            check(
                call!(s.service, 3,
                    &mut data => *mut *mut f32,
                    &mut frames => *mut u32,
                    &mut flags => *mut u32,
                    ptr::null_mut() => *mut u64,
                    ptr::null_mut() => *mut u64),
                input,
            )?;
            let silent = flags & BUFFER_SILENT != 0 || data.is_null();
            capture.push((0..frames as usize).map(|i| {
                if silent {
                    0.0
                } else {
                    0.5 * (*data.add(i * 2) + *data.add(i * 2 + 1))
                }
            }));
            check(call!(s.service, 4, frames => u32), input)?;
        }
    }
}

unsafe fn playback_loop(output: &str, mut playback: Playback) -> Result<(), String> {
    let s = open(output, RENDER)?;
    start(&s, output)?;
    loop {
        wait(&s, output)?;
        let mut padding = 0u32;
        check(call!(s.client, 6, &mut padding => *mut u32), output)?;
        let frames = s.buffer.saturating_sub(padding);
        if frames == 0 {
            continue;
        }
        let mut data = ptr::null_mut::<f32>();
        check(call!(s.service, 3, frames => u32, &mut data => *mut *mut f32), output)?;
        playback.pull(frames as usize, |i, y| {
            *data.add(i * 2) = y;
            *data.add(i * 2 + 1) = y;
        });
        check(call!(s.service, 4, frames => u32, 0 => u32), output)?;
    }
}

pub fn run(input: &str, output: &str) -> Result<(), String> {
    let (capture, playback) = bridge(RATE as f64, RATE as f64);
    let (tx, rx) = mpsc::channel();
    let (tx2, input, output) = (tx.clone(), input.to_string(), output.to_string());
    std::thread::spawn(move || tx.send(unsafe { capture_loop(&input, capture) }));
    std::thread::spawn(move || tx2.send(unsafe { playback_loop(&output, playback) }));
    // Either loop only returns on failure.
    rx.recv().map_err(|e| e.to_string())?
}
