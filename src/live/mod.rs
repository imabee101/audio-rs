//! Real-time microphone to output device, for systems without PipeWire.
//!
//! Capture and playback run on separate hardware clocks. `Bridge` joins them with a lock-free
//! ring and a resampler whose rate is trimmed by at most 0.3% to hold the fill level steady.

#![cfg_attr(not(any(target_os = "macos", windows)), allow(dead_code))]

use apollo_voice::sinc::{SincTable, TAPS};
use apollo_voice::ApolloProcessor;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;

#[cfg(target_os = "macos")]
#[path = "coreaudio.rs"]
mod backend;
#[cfg(windows)]
#[path = "wasapi.rs"]
mod backend;

const RING: usize = 1 << 16;
const MAX_TRIM: f64 = 0.003;
/// Seconds over which a fill error is corrected.
const TRIM_SECONDS: f64 = 4.0;

struct Ring {
    data: Box<[AtomicU32]>,
    written: AtomicUsize,
    read: AtomicUsize,
    capture_block: AtomicUsize,
}

pub struct Capture {
    ring: Arc<Ring>,
    dsp: ApolloProcessor,
}

pub struct Playback {
    ring: Arc<Ring>,
    sinc: SincTable,
    ratio: f64,
    in_rate: f64,
    out_rate: f64,
    pos: f64,
    trim: f64,
    fill: f64,
    running: bool,
    pub dropouts: u32,
}

pub fn bridge(in_rate: f64, out_rate: f64) -> (Capture, Playback) {
    let ring = Arc::new(Ring {
        data: (0..RING).map(|_| AtomicU32::new(0)).collect(),
        written: AtomicUsize::new(0),
        read: AtomicUsize::new(0),
        capture_block: AtomicUsize::new(0),
    });
    let ratio = in_rate / out_rate;
    (
        Capture {
            ring: ring.clone(),
            dsp: ApolloProcessor::new(in_rate),
        },
        Playback {
            ring,
            sinc: SincTable::new((0.95 / ratio).min(1.0)),
            ratio,
            in_rate,
            out_rate,
            pos: 0.0,
            trim: 0.0,
            fill: 0.0,
            running: false,
            dropouts: 0,
        },
    )
}

impl Capture {
    /// Processes one block of mono samples and queues the result.
    pub fn push(&mut self, block: impl ExactSizeIterator<Item = f32>) {
        let n = block.len();
        self.ring.capture_block.store(n, Ordering::Relaxed);
        let w = self.ring.written.load(Ordering::Relaxed);
        let room = RING - w.wrapping_sub(self.ring.read.load(Ordering::Acquire));
        for (i, x) in block.enumerate() {
            let y = self.dsp.process_sample(x);
            if i < room {
                self.ring.data[(w.wrapping_add(i)) % RING].store(y.to_bits(), Ordering::Relaxed);
            }
        }
        self.ring
            .written
            .store(w.wrapping_add(n.min(room)), Ordering::Release);
    }
}

impl Playback {
    /// Fills one block. Outputs silence until enough audio is queued.
    pub fn pull(&mut self, frames: usize, mut write: impl FnMut(usize, f32)) {
        let mut r = self.ring.read.load(Ordering::Relaxed);
        let mut fill = self.ring.written.load(Ordering::Acquire).wrapping_sub(r);
        let need = (frames as f64 * self.ratio * (1.0 + MAX_TRIM)) as usize + TAPS + 2;
        // Enough for this block, plus one late capture block.
        let target = need + self.ring.capture_block.load(Ordering::Relaxed) * 3 / 2 + 64;

        if self.running && fill < need {
            self.running = false;
            self.dropouts += 1;
        }
        if !self.running {
            if fill < target {
                (0..frames).for_each(|i| write(i, 0.0));
                return;
            }
            self.running = true;
            self.fill = target as f64;
            self.trim = 0.0;
        }
        // After a stall, skip ahead instead of carrying the delay forever.
        if fill > target * 3 + self.in_rate as usize / 20 {
            r = r.wrapping_add(fill - target);
            fill = target;
            self.fill = target as f64;
        }

        let smooth = (frames as f64 / self.out_rate / 0.5).min(1.0);
        self.fill += smooth * (fill as f64 - self.fill);
        self.trim = ((self.fill - target as f64) / (self.in_rate * TRIM_SECONDS))
            .clamp(-MAX_TRIM, MAX_TRIM);
        let step = self.ratio * (1.0 + self.trim);

        for i in 0..frames {
            let ring = &self.ring;
            let y = self.sinc.interpolate(self.pos as f32, |k| {
                f32::from_bits(ring.data[r.wrapping_add(k) % RING].load(Ordering::Relaxed))
            });
            write(i, y);
            self.pos += step;
            let whole = self.pos as usize;
            r = r.wrapping_add(whole);
            self.pos -= whole as f64;
        }
        self.ring.read.store(r, Ordering::Release);
    }
}

pub struct Device {
    pub name: String,
    pub input: bool,
    pub output: bool,
    pub default_input: bool,
}

fn is_virtual_cable(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["blackhole", "vb-audio", "vb-cable", "voicemeeter", "loopback", "virtual"]
        .iter()
        .any(|k| n.contains(k))
}

fn pick<'a>(devices: &[&'a Device], wanted: &str) -> Result<&'a Device, String> {
    let w = wanted.to_lowercase();
    let exact = devices.iter().find(|d| d.name.to_lowercase() == w);
    exact
        .or_else(|| devices.iter().find(|d| d.name.to_lowercase().contains(&w)))
        .copied()
        .ok_or_else(|| format!("No device matches \"{wanted}\". Run `apollo-voice devices`."))
}

/// Chooses devices. Never falls back to speakers, which would feed back into the microphone.
fn choose<'a>(
    devices: &'a [Device],
    input: Option<&str>,
    output: Option<&str>,
) -> Result<(&'a Device, &'a Device), String> {
    let inputs: Vec<&Device> = devices.iter().filter(|d| d.input).collect();
    let outputs: Vec<&Device> = devices.iter().filter(|d| d.output).collect();
    let i = match input {
        Some(name) => pick(&inputs, name)?,
        None => inputs
            .iter()
            .find(|d| d.default_input && !is_virtual_cable(&d.name))
            .or_else(|| inputs.iter().find(|d| !is_virtual_cable(&d.name)))
            .copied()
            .ok_or("No microphone found.")?,
    };
    let o = match output {
        Some(name) => pick(&outputs, name)?,
        None => outputs
            .iter()
            .find(|d| is_virtual_cable(&d.name))
            .copied()
            .ok_or(
                "No virtual audio cable found. Install one (BlackHole on macOS, VB-CABLE on \
                 Windows), or name any output with --output, e.g. headphones to hear yourself.",
            )?,
    };
    Ok((i, o))
}

#[cfg(any(target_os = "macos", windows))]
pub fn list() -> Result<(), String> {
    for d in backend::devices()? {
        let kind = match (d.input, d.output) {
            (true, true) => "in/out",
            (true, false) => "in    ",
            _ => "   out",
        };
        let note = if d.default_input { "  (default microphone)" } else { "" };
        println!("  {kind}  {}{note}", d.name);
    }
    Ok(())
}

#[cfg(any(target_os = "macos", windows))]
pub fn run(args: &[String]) -> Result<(), String> {
    let (mut input, mut output) = (None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let slot = match a.as_str() {
            "--input" => &mut input,
            "--output" => &mut output,
            other => return Err(format!("Unknown option: {other}")),
        };
        *slot = Some(it.next().ok_or_else(|| format!("{a} needs a device name"))?.as_str());
    }
    let devices = backend::devices()?;
    let (i, o) = choose(&devices, input, output)?;
    println!("Microphone : {}\nOutput     : {}", i.name, o.name);
    println!("Running. Press Ctrl+C to stop.");
    backend::run(&i.name, &o.name)
}

#[cfg(not(any(target_os = "macos", windows)))]
pub fn list() -> Result<(), String> {
    Err("On Linux, use `apollo-voice status`.".into())
}
#[cfg(not(any(target_os = "macos", windows)))]
pub fn run(_args: &[String]) -> Result<(), String> {
    Err("On Linux, use `apollo-voice install-pipewire` for a system-wide microphone.".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One minute of two clocks up to 200 ppm apart, with unequal blocks and rates: there must
    /// be no dropouts and the queue must stay bounded.
    fn run_drift(in_rate: f64, out_rate: f64, ppm: f64) {
        let (mut cap, mut play) = bridge(in_rate, out_rate);
        let (in_block, out_block) = (480usize, 512usize);
        let (mut t_in, mut t_out) = (0.0f64, 0.0f64);
        let (mut n, mut max_fill) = (0u64, 0usize);
        while t_out < 60.0 {
            if t_in <= t_out {
                cap.push((0..in_block).map(|i| ((n + i as u64) as f32 * 0.02).sin() * 0.05));
                n += in_block as u64;
                t_in += in_block as f64 / (in_rate * (1.0 + ppm));
            } else {
                play.pull(out_block, |_, y| assert!(y.is_finite()));
                t_out += out_block as f64 / out_rate;
                let w = cap.ring.written.load(Ordering::Relaxed);
                max_fill = max_fill.max(w - cap.ring.read.load(Ordering::Relaxed));
            }
        }
        assert_eq!(play.dropouts, 0, "{in_rate}->{out_rate} at {ppm}");
        assert!(max_fill < 2600, "queue grew to {max_fill}");
    }

    #[test]
    fn test_bridge_survives_clock_drift() {
        std::thread::scope(|s| {
            for (i, o, ppm) in [
                (48_000.0, 48_000.0, 200e-6),
                (48_000.0, 48_000.0, -200e-6),
                (48_000.0, 44_100.0, 100e-6),
                (44_100.0, 48_000.0, -100e-6),
            ] {
                s.spawn(move || run_drift(i, o, ppm));
            }
        });
    }

    #[test]
    fn test_resampled_tone_is_clean() {
        let (cap, mut play) = bridge(48_000.0, 44_100.0);
        let w = 40_000;
        let freq = 3_000.0f64;
        for i in 0..w {
            let x = (2.0 * std::f64::consts::PI * freq * i as f64 / 48_000.0).sin() as f32;
            cap.ring.data[i].store(x.to_bits(), Ordering::Relaxed);
        }
        cap.ring.written.store(w, Ordering::Release);
        play.running = true;
        let mut out = vec![0.0f32; 4096];
        // A huge backlog makes `pull` skip ahead, then run at a fixed trim for the block.
        play.pull(4096, |i, y| out[i] = y);
        let f = freq * (1.0 + play.trim) / 44_100.0;
        // Least-squares fit of the tone; whatever it does not explain is distortion.
        let (mut ss, mut cc, mut sc, mut ys, mut yc, mut yy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (i, &y) in out.iter().enumerate() {
            let (s, c) = (2.0 * std::f64::consts::PI * f * i as f64).sin_cos();
            let y = y as f64;
            ss += s * s;
            cc += c * c;
            sc += s * c;
            ys += y * s;
            yc += y * c;
            yy += y * y;
        }
        let det = ss * cc - sc * sc;
        let tone = (ys * (ys * cc - yc * sc) + yc * (yc * ss - ys * sc)) / det;
        let residual_db = 10.0 * ((yy - tone).max(1e-12) / yy).log10();
        assert!(residual_db < -60.0, "residual {residual_db:.1} dB");
    }

    #[test]
    fn test_device_choice_never_picks_speakers() {
        let dev = |name: &str, input, output, default_input| Device {
            name: name.into(),
            input,
            output,
            default_input,
        };
        let mut list = vec![
            dev("CABLE Output (VB-Audio Virtual Cable)", true, false, true),
            dev("HyperX SoloCast", true, false, false),
            dev("Speakers", false, true, false),
        ];
        assert!(choose(&list, None, None).is_err());
        assert!(choose(&list, None, Some("speak")).is_ok());
        list.push(dev("CABLE Input (VB-Audio Virtual Cable)", false, true, false));
        let (i, o) = choose(&list, None, None).unwrap();
        assert_eq!(i.name, "HyperX SoloCast");
        assert!(o.name.starts_with("CABLE Input"));
    }
}
