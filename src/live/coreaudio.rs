//! macOS audio through the system CoreAudio HAL. IO procs always exchange 32-bit float.

use super::{bridge, Capture, Device, Playback};
use std::ffi::{c_char, c_void};
use std::ptr;
use std::time::Duration;

type Id = u32;

#[repr(C)]
struct Address {
    selector: u32,
    scope: u32,
    element: u32,
}
#[repr(C)]
struct AudioBuffer {
    channels: u32,
    bytes: u32,
    data: *mut f32,
}
#[repr(C)]
struct AudioBufferList {
    count: u32,
    buffers: [AudioBuffer; 1],
}
type IoProc = unsafe extern "C" fn(
    Id,
    *const c_void,
    *const AudioBufferList,
    *const c_void,
    *mut AudioBufferList,
    *const c_void,
    *mut c_void,
) -> i32;

#[link(name = "CoreAudio", kind = "framework")]
extern "C" {
    fn AudioObjectGetPropertyDataSize(
        id: Id,
        addr: *const Address,
        qualifier_size: u32,
        qualifier: *const c_void,
        size: *mut u32,
    ) -> i32;
    fn AudioObjectGetPropertyData(
        id: Id,
        addr: *const Address,
        qualifier_size: u32,
        qualifier: *const c_void,
        size: *mut u32,
        data: *mut c_void,
    ) -> i32;
    fn AudioDeviceCreateIOProcID(
        id: Id,
        proc_: IoProc,
        client: *mut c_void,
        out: *mut *mut c_void,
    ) -> i32;
    fn AudioDeviceStart(id: Id, proc_id: *mut c_void) -> i32;
}
#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFStringGetCString(s: *const c_void, buf: *mut c_char, size: isize, encoding: u32) -> u8;
    fn CFRelease(s: *const c_void);
}

const fn cc(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}
const SYSTEM: Id = 1;
const GLOBAL: u32 = cc(b"glob");
const INPUT: u32 = cc(b"inpt");
const OUTPUT: u32 = cc(b"outp");
const UTF8: u32 = 0x0800_0100;

fn check(status: i32, what: &str) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed (CoreAudio error {status})"))
    }
}

fn get<T: Copy>(id: Id, selector: u32, scope: u32, zero: T) -> Result<T, String> {
    let addr = Address { selector, scope, element: 0 };
    let mut value = zero;
    let mut size = std::mem::size_of::<T>() as u32;
    let status = unsafe {
        AudioObjectGetPropertyData(
            id,
            &addr,
            0,
            ptr::null(),
            &mut size,
            &mut value as *mut T as *mut c_void,
        )
    };
    check(status, "Reading an audio property")?;
    Ok(value)
}

/// Variable-size property, as 8-byte words so any contained pointers are aligned.
fn get_words(id: Id, selector: u32, scope: u32) -> Result<(Vec<u64>, usize), String> {
    let addr = Address { selector, scope, element: 0 };
    let mut size = 0u32;
    unsafe {
        check(
            AudioObjectGetPropertyDataSize(id, &addr, 0, ptr::null(), &mut size),
            "Reading an audio property",
        )?;
        let mut words = vec![0u64; size as usize / 8 + 1];
        check(
            AudioObjectGetPropertyData(
                id,
                &addr,
                0,
                ptr::null(),
                &mut size,
                words.as_mut_ptr() as *mut c_void,
            ),
            "Reading an audio property",
        )?;
        Ok((words, size as usize))
    }
}

fn channel_count(id: Id, scope: u32) -> u32 {
    let Ok((words, size)) = get_words(id, cc(b"slay"), scope) else {
        return 0;
    };
    if size < 4 {
        return 0;
    }
    let list = words.as_ptr() as *const AudioBufferList;
    unsafe { buffers(list).iter().map(|b| b.channels).sum() }
}

unsafe fn buffers<'a>(list: *const AudioBufferList) -> &'a [AudioBuffer] {
    if list.is_null() {
        return &[];
    }
    std::slice::from_raw_parts(
        ptr::addr_of!((*list).buffers) as *const AudioBuffer,
        (*list).count as usize,
    )
}

fn name(id: Id) -> Option<String> {
    let s: *const c_void = get(id, cc(b"lnam"), GLOBAL, ptr::null()).ok()?;
    if s.is_null() {
        return None;
    }
    let mut buf = [0u8; 512];
    unsafe {
        let ok = CFStringGetCString(s, buf.as_mut_ptr() as *mut c_char, 512, UTF8);
        CFRelease(s);
        if ok == 0 {
            return None;
        }
    }
    let end = buf.iter().position(|&b| b == 0)?;
    Some(String::from_utf8_lossy(&buf[..end]).into_owned())
}

fn ids() -> Result<Vec<Id>, String> {
    let (words, size) = get_words(SYSTEM, cc(b"dev#"), GLOBAL)?;
    let p = words.as_ptr() as *const Id;
    Ok(unsafe { std::slice::from_raw_parts(p, size / 4) }.to_vec())
}

pub fn devices() -> Result<Vec<Device>, String> {
    let default: Id = get(SYSTEM, cc(b"dIn "), GLOBAL, 0).unwrap_or(0);
    Ok(ids()?
        .into_iter()
        .filter_map(|id| {
            Some(Device {
                name: name(id)?,
                input: channel_count(id, INPUT) > 0,
                output: channel_count(id, OUTPUT) > 0,
                default_input: id == default,
            })
        })
        .collect())
}

fn find(wanted: &str, scope: u32) -> Result<Id, String> {
    ids()?
        .into_iter()
        .find(|&id| channel_count(id, scope) > 0 && name(id).as_deref() == Some(wanted))
        .ok_or_else(|| format!("{wanted} is no longer available"))
}

unsafe extern "C" fn capture_proc(
    _id: Id,
    _now: *const c_void,
    input: *const AudioBufferList,
    _input_time: *const c_void,
    _output: *mut AudioBufferList,
    _output_time: *const c_void,
    client: *mut c_void,
) -> i32 {
    let capture = &mut *(client as *mut Capture);
    // First stream only, averaged down to one voice.
    if let Some(b) = buffers(input).first().filter(|b| b.channels > 0 && !b.data.is_null()) {
        let ch = b.channels as usize;
        let samples = std::slice::from_raw_parts(b.data, b.bytes as usize / 4);
        let used = ch.min(2);
        capture.push(
            samples
                .chunks_exact(ch)
                .map(|f| f[..used].iter().sum::<f32>() / used as f32),
        );
    }
    0
}

unsafe extern "C" fn playback_proc(
    _id: Id,
    _now: *const c_void,
    _input: *const AudioBufferList,
    _input_time: *const c_void,
    output: *mut AudioBufferList,
    _output_time: *const c_void,
    client: *mut c_void,
) -> i32 {
    let playback = &mut *(client as *mut Playback);
    // The system hands over zeroed buffers. Write the first two channels.
    if let Some(b) = buffers(output).first().filter(|b| b.channels > 0 && !b.data.is_null()) {
        let ch = b.channels as usize;
        let frames = b.bytes as usize / 4 / ch;
        let data = b.data;
        playback.pull(frames, |i, y| {
            for c in 0..ch.min(2) {
                *data.add(i * ch + c) = y;
            }
        });
    }
    0
}

pub fn run(input: &str, output: &str) -> Result<(), String> {
    let i = find(input, INPUT)?;
    let o = find(output, OUTPUT)?;
    let in_rate: f64 = get(i, cc(b"nsrt"), GLOBAL, 0.0)?;
    let out_rate: f64 = get(o, cc(b"nsrt"), GLOBAL, 0.0)?;
    let (capture, playback) = bridge(in_rate, out_rate);
    // Owned by the IO procs until the process exits.
    let capture = Box::into_raw(Box::new(capture)) as *mut c_void;
    let playback = Box::into_raw(Box::new(playback)) as *mut c_void;
    unsafe {
        let (mut ip, mut op) = (ptr::null_mut(), ptr::null_mut());
        check(AudioDeviceCreateIOProcID(i, capture_proc, capture, &mut ip), "Opening the microphone")?;
        check(AudioDeviceCreateIOProcID(o, playback_proc, playback, &mut op), "Opening the output")?;
        check(AudioDeviceStart(i, ip), "Starting the microphone")?;
        check(AudioDeviceStart(o, op), "Starting the output")?;
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
        for (id, scope, label) in [(i, INPUT, input), (o, OUTPUT, output)] {
            if get(id, cc(b"livn"), GLOBAL, 0u32).unwrap_or(0) == 0 {
                return Err(format!("{label} was disconnected"));
            }
            let rate: f64 = get(id, cc(b"nsrt"), GLOBAL, 0.0)?;
            if rate != if scope == INPUT { in_rate } else { out_rate } {
                return Err(format!("{label} changed sample rate; start again"));
            }
        }
    }
}
