//! Links the microphone chain to what the computer is playing (Linux/PipeWire).
//!
//! The service runs two filters in one process: this library's `apollo_reference` hears the
//! playback, `apollo_broadcast_stereo` hears the microphone. They share a lock-free ring here.
//! A small memory-mapped file lets the command line read the verdict and change the mode
//! without the audio thread ever making a system call.

use crate::echo::{EchoCanceller, Listening, Mode};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

const RING: usize = 1 << 15;
static PLAYED: [AtomicU64; RING] = [const { AtomicU64::new(0) }; RING];
static WRITTEN: AtomicUsize = AtomicUsize::new(0);

/// Called with each stereo sample being played.
pub fn publish(frames: usize, sample: impl Fn(usize) -> (f32, f32)) {
    let w = WRITTEN.load(Ordering::Relaxed);
    for i in 0..frames {
        let (l, r) = sample(i);
        let clean = |v: f32| if v.is_finite() { v.clamp(-8.0, 8.0).to_bits() as u64 } else { 0 };
        PLAYED[w.wrapping_add(i) % RING].store(clean(l) << 32 | clean(r), Ordering::Relaxed);
    }
    WRITTEN.store(w.wrapping_add(frames), Ordering::Release);
}

/// The microphone side.
pub struct Listener {
    echo: EchoCanceller,
    read: usize,
    synced: bool,
    control: Option<&'static Control>,
    resyncs: u32,
}

impl Listener {
    pub fn new(sample_rate: f64) -> Self {
        let control = control::map(true);
        if let Some(c) = control {
            c.mode.store(control::saved_mode() as u32, Ordering::Relaxed);
        }
        Self {
            echo: EchoCanceller::new(sample_rate),
            read: WRITTEN.load(Ordering::Acquire),
            synced: false,
            control,
            resyncs: 0,
        }
    }

    /// Lines up the playback ring for a block of `frames`. Call once per block.
    pub fn begin(&mut self, frames: usize) {
        let written = WRITTEN.load(Ordering::Acquire);
        let ready = written.wrapping_sub(self.read);
        if !self.synced || ready > 4 * frames + 2048 {
            // Playback just started, or a stall left a backlog.
            self.synced = ready >= frames && frames > 0;
            if self.synced {
                self.read = written.wrapping_sub(frames);
                self.resyncs += 1;
            }
        } else if ready < frames {
            // Playback stopped. Silence from here until it returns.
            self.synced = false;
            self.read = written;
        }
        if let Some(c) = self.control {
            self.echo.set_mode(mode_from(c.mode.load(Ordering::Relaxed)));
        }
    }

    #[inline]
    pub fn process(&mut self, mic: f32) -> f32 {
        if !self.synced {
            return self.echo.process(mic, 0.0, 0.0);
        }
        let v = PLAYED[self.read % RING].load(Ordering::Relaxed);
        self.read = self.read.wrapping_add(1);
        self.echo
            .process(mic, f32::from_bits((v >> 32) as u32), f32::from_bits(v as u32))
    }

    /// Publishes the verdict for `apollo-voice status`.
    pub fn end(&mut self) {
        if let Some(c) = self.control {
            c.state.store(self.echo.listening() as u32, Ordering::Relaxed);
            c.evidence.store(self.echo.evidence().to_bits(), Ordering::Relaxed);
            c.echo_db.store(self.echo.echo_db().to_bits(), Ordering::Relaxed);
            c.removed_db.store(self.echo.removed_db().to_bits(), Ordering::Relaxed);
            c.resyncs.store(self.resyncs, Ordering::Relaxed);
            c.beat.fetch_add(1, Ordering::Relaxed);
            c.playback_db.store(self.echo.playback_db().to_bits(), Ordering::Relaxed);
        }
    }
}

#[repr(C)]
pub struct Control {
    mode: AtomicU32,
    state: AtomicU32,
    evidence: AtomicU32,
    echo_db: AtomicU32,
    removed_db: AtomicU32,
    resyncs: AtomicU32,
    beat: AtomicU32,
    playback_db: AtomicU32,
}

fn mode_from(v: u32) -> Mode {
    match v {
        1 => Mode::Headphones,
        2 => Mode::Speakers,
        _ => Mode::Auto,
    }
}

mod control {
    use super::*;
    use std::path::PathBuf;

    fn setting_file() -> Option<PathBuf> {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".config")))?;
        Some(base.join("apollo-voice").join("listening"))
    }

    pub fn saved_mode() -> Mode {
        match setting_file().and_then(|p| std::fs::read_to_string(p).ok()).as_deref().map(str::trim)
        {
            Some("headphones") => Mode::Headphones,
            Some("speakers") => Mode::Speakers,
            _ => Mode::Auto,
        }
    }

    pub fn save_mode(name: &str) -> Result<(), String> {
        let path = setting_file().ok_or("HOME is not set")?;
        std::fs::create_dir_all(path.parent().unwrap_or(&path))
            .and_then(|_| std::fs::write(&path, format!("{name}\n")))
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    #[cfg(target_os = "linux")]
    pub fn map(create: bool) -> Option<&'static Control> {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;
        extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: isize,
            ) -> *mut std::ffi::c_void;
        }
        const SIZE: usize = 4096;
        let path = PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR")?).join("apollo-voice");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(create)
            .truncate(false)
            .mode(0o600)
            .open(path)
            .ok()?;
        if file.metadata().ok()?.len() < SIZE as u64 {
            if !create {
                return None;
            }
            file.set_len(SIZE as u64).ok()?;
        }
        // Read + write, shared. Stays mapped for the life of the process.
        let p = unsafe { mmap(std::ptr::null_mut(), SIZE, 3, 1, file.as_raw_fd(), 0) };
        if p as isize == -1 {
            None
        } else {
            Some(unsafe { &*(p as *const Control) })
        }
    }
    #[cfg(not(target_os = "linux"))]
    pub fn map(_create: bool) -> Option<&'static Control> {
        None
    }
}

/// `apollo-voice listening [auto|headphones|speakers]`
pub fn set_listening(name: &str) -> Result<(), String> {
    let mode = match name {
        "auto" => Mode::Auto,
        "headphones" => Mode::Headphones,
        "speakers" => Mode::Speakers,
        _ => return Err("Choose auto, headphones or speakers.".into()),
    };
    control::save_mode(name)?;
    if let Some(c) = control::map(false) {
        c.mode.store(mode as u32, Ordering::Relaxed);
    }
    Ok(())
}

/// One line describing the current setting and what is being heard.
pub fn describe() -> String {
    let Some(c) = control::map(false) else {
        return "not running".into();
    };
    // Long enough for a new setting to take effect, and to see whether the microphone is running.
    let before = c.beat.load(Ordering::Relaxed);
    std::thread::sleep(std::time::Duration::from_millis(150));
    let f = |a: &AtomicU32| f32::from_bits(a.load(Ordering::Relaxed));
    let (evidence, echo, removed) = (f(&c.evidence), f(&c.echo_db), f(&c.removed_db).max(0.0));
    let speakers = c.state.load(Ordering::Relaxed) == Listening::Speakers as u32;
    let detail = if speakers {
        format!("speakers (sound in mic {echo:.0} dBFS, {removed:.0} dB removed)")
    } else if c.state.load(Ordering::Relaxed) == Listening::Headphones as u32 {
        "headphones (microphone untouched)".into()
    } else {
        "not sure yet (needs a few seconds of playback while the mic is in use)".into()
    };
    let idle = if c.beat.load(Ordering::Relaxed) == before { ", mic idle" } else { "" };
    let how = match mode_from(c.mode.load(Ordering::Relaxed)) {
        Mode::Auto => "auto",
        _ => "set by you",
    };
    let resyncs = c.resyncs.load(Ordering::Relaxed);
    format!("{detail} [{how}{idle}; evidence {evidence:.1}, playback {:.0} dBFS, realigned {resyncs}x]", f(&c.playback_db))
}
