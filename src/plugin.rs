//! Pieces shared by the CLAP and VST3 exports.

use crate::dsp::ApolloProcessor;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub const NAME: &CStr = c"Apollo Voice";
pub const VENDOR: &CStr = c"imabee101";
pub const URL: &CStr = c"https://github.com/imabee101/audio-rs";
pub const VERSION: &CStr =
    match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(s) => s,
        Err(_) => c"",
    };

/// A bug in here must never take down the host application.
pub fn guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

pub fn copy_str(dst: &mut [c_char], src: &str) {
    dst.fill(0);
    let room = dst.len() - 1;
    for (d, s) in dst[..room].iter_mut().zip(src.bytes()) {
        *d = s as c_char;
    }
}

/// Averages the inputs to one voice and writes the result to every output.
///
/// # Safety
/// Non-null channel arrays must hold the given number of pointers, each valid for `frames`
/// samples. Inputs and outputs may alias.
pub unsafe fn process_channels(
    dsp: &mut ApolloProcessor,
    inputs: *const *mut f32,
    in_channels: usize,
    outputs: *const *mut f32,
    out_channels: usize,
    frames: usize,
) {
    if outputs.is_null() {
        return;
    }
    let in_channels = if inputs.is_null() { 0 } else { in_channels };
    let scale = 1.0 / in_channels.max(1) as f32;
    for i in 0..frames {
        let mut x = 0.0;
        for c in 0..in_channels {
            let p = *inputs.add(c);
            if !p.is_null() {
                x += *p.add(i);
            }
        }
        let y = dsp.process_sample(x * scale);
        for c in 0..out_channels {
            let p = *outputs.add(c);
            if !p.is_null() {
                *p.add(i) = y;
            }
        }
    }
}
