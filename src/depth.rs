//! Subtle voice deepening: pitch and formants lowered together by a fraction of a semitone.
//!
//! The signal is read slightly slower than it is written. When the read point falls too far
//! behind, it jumps forward by a whole number of glottal cycles, found by normalized
//! cross-correlation, and crossfades. A few splices per second, each on a matching waveform.
//! It jumps as soon as one clean cycle fits, which keeps the delay short. In steady noise it jumps freely,
//! so the next word starts with a short delay.

use crate::sinc::{SincTable, TAPS};

/// Shift in semitones. Beyond about -1.5 it starts to sound processed.
const DEPTH_SEMITONES: f64 = -0.8;
/// An early jump needs a waveform match at least this good.
const CLEAN_MATCH: f32 = 0.95;
/// Below this match nothing repeats: room tone, breath or a held "s", which can be joined anywhere unheard.
const NOISE_MATCH: f32 = 0.5;

#[derive(Clone)]
pub struct VoiceDepth {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    /// Fixed-point (32.32) delays keep long runs drift-free.
    delay: u64,
    old_delay: u64,
    drift: u64,
    fade_pos: usize,
    fade_len: usize,
    fade_rho: f32,
    margin: usize,
    history: usize,
    lag_min: usize,
    lag_max: usize,
    check_len: usize,
    check_pos: usize,
    sinc: SincTable,
}

const ONE: f64 = 4_294_967_296.0;

impl VoiceDepth {
    pub fn new(sample_rate: f64) -> Self {
        let ms = |v: f64| (sample_rate * v * 0.001).round() as usize;
        let margin = ms(0.5).max(TAPS);
        let history = ms(6.0);
        let lag_min = ms(3.5).max(4);
        let lag_max = ms(12.5);
        let size = (margin + history + 2 * lag_max + 4 * TAPS).next_power_of_two();
        let ratio = 2.0_f64.powf(DEPTH_SEMITONES / 12.0);

        let mut s = Self {
            buf: vec![0.0; size],
            mask: size - 1,
            write: 0,
            delay: 0,
            old_delay: 0,
            drift: ((1.0 - ratio) * ONE).round() as u64,
            fade_pos: 0,
            fade_len: ms(5.0).max(8),
            fade_rho: 0.0,
            margin,
            history,
            lag_min,
            lag_max,
            check_len: ms(1.0).max(1),
            check_pos: 0,
            sinc: SincTable::new(1.0),
        };
        s.reset();
        s
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
        self.delay = (self.latency_samples() as u64) << 32;
        self.old_delay = self.delay;
        self.fade_pos = self.fade_len;
        self.fade_rho = 0.0;
        self.check_pos = 0;
    }

    /// Nominal delay, the average measured on speech. The actual one wanders a few milliseconds around it.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.margin + self.lag_max / 3
    }

    #[inline]
    fn at(&self, delay: usize) -> f32 {
        self.buf[self.write.wrapping_sub(delay) & self.mask]
    }

    #[inline]
    fn read(&self, delay: u64) -> f32 {
        let int = (delay >> 32) as usize;
        let frac = (delay & 0xFFFF_FFFF) as f32 / ONE as f32;
        let first = int + 1 - TAPS / 2;
        self.sinc.interpolate(frac, |i| self.at(first + i))
    }

    fn correlation(&self, delay: usize, lag: usize, step: usize) -> f32 {
        let (mut xy, mut xx, mut yy) = (0.0f32, 1e-12f32, 1e-12f32);
        let newest = delay - self.margin;
        let mut d = newest;
        while d < delay + self.history {
            let (a, b) = (self.at(d), self.at(d - lag));
            xy += a * b;
            xx += a * a;
            yy += b * b;
            d += step;
        }
        xy / (xx * yy).sqrt()
    }

    /// Looks for a clean cycle that already fits. Coarse first, so most checks are cheap.
    fn try_early_splice(&mut self) {
        let delay = (self.delay >> 32) as usize;
        if delay < self.margin + self.lag_min + 4 {
            return;
        }
        let max = (delay - self.margin).min(self.lag_max);
        let (mut best, mut rho) = (self.lag_min, f32::MIN);
        for lag in (self.lag_min..=max).step_by(3) {
            let c = self.correlation(delay, lag, 4);
            if c > rho {
                (best, rho) = (lag, c);
            }
        }
        // Only when it is worth it: every join is one more chance to meet the start of a word.
        let noise = rho < NOISE_MATCH && delay >= self.margin + 2 * self.lag_min && self.is_steady(delay);
        if rho < CLEAN_MATCH - 0.15 && !noise {
            return;
        }
        rho = f32::MIN;
        for lag in best.saturating_sub(3).max(self.lag_min)..=(best + 3).min(max) {
            let c = self.correlation(delay, lag, 1);
            if c > rho {
                (best, rho) = (lag, c);
            }
        }
        // At the very edge the true peak may lie just beyond reach: wait for it.
        if noise || (rho >= CLEAN_MATCH && best + 2 <= max) {
            self.jump(best, rho);
        }
    }

    /// True if the level is even from the newest sample to the far side of the splice: no click, no word starting.
    fn is_steady(&self, delay: usize) -> bool {
        const PARTS: usize = 6;
        let len = (delay + self.history) / PARTS;
        let (mut low, mut high) = (f32::MAX, 0.0f32);
        for part in 0..PARTS {
            let energy: f32 = (part * len..(part + 1) * len).map(|d| self.at(d) * self.at(d)).sum();
            low = low.min(energy);
            high = high.max(energy);
        }
        high < 5.0 * low
    }

    fn jump(&mut self, lag: usize, rho: f32) {
        self.old_delay = self.delay;
        self.delay -= (lag as u64) << 32;
        self.fade_pos = 0;
        self.fade_rho = rho.clamp(0.0, 1.0);
    }

    fn start_splice(&mut self) {
        let delay = (self.delay >> 32) as usize;
        let max = self.lag_max.min(delay - self.margin);
        let (mut best, mut rho) = (self.lag_min, f32::MIN);
        for lag in (self.lag_min..=max).step_by(2) {
            let c = self.correlation(delay, lag, 2);
            if c > rho {
                (best, rho) = (lag, c);
            }
        }
        rho = f32::MIN;
        for lag in best.saturating_sub(2).max(self.lag_min)..=(best + 2).min(max) {
            let c = self.correlation(delay, lag, 1);
            if c > rho {
                (best, rho) = (lag, c);
            }
        }
        self.jump(best, rho);
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.write = (self.write + 1) & self.mask;
        self.buf[self.write] = x;
        self.delay += self.drift;
        self.old_delay += self.drift;

        if self.fade_pos >= self.fade_len {
            self.check_pos += 1;
            if (self.delay >> 32) as usize >= self.margin + self.lag_max {
                self.start_splice();
            } else if self.check_pos >= self.check_len {
                self.check_pos = 0;
                self.try_early_splice();
            }
        }

        let y = self.read(self.delay);
        if self.fade_pos >= self.fade_len {
            return y;
        }
        self.fade_pos += 1;
        let t = self.fade_pos as f32 / self.fade_len as f32;
        let b = t * t * (3.0 - 2.0 * t);
        let a = 1.0 - b;
        // Constant loudness whether the two sides match (voice) or not (breath, room tone).
        let norm = (a * a + b * b + 2.0 * a * b * self.fade_rho).sqrt();
        (a * self.read(self.old_delay) + b * y) / norm
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// A click in room tone must come out whole, wherever it falls.
    #[test]
    fn test_clicks_survive() {
        for start in (9600..19200).step_by(311) {
            let mut vd = VoiceDepth::new(48000.0);
            let mut seed = 1u32;
            let (mut into, mut out) = (0.0f32, 0.0f32);
            for n in 0..24000 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * 0.001;
                let t = n as f32 - start as f32;
                let click = if t >= 0.0 { 0.3 * (-t / 60.0).exp() * (t * 0.4).sin() } else { 0.0 };
                into += click * click;
                let y = vd.process(noise + click);
                out += y * y - 0.001 * 0.001 / 3.0;
            }
            let db = 10.0 * (out / into).log10();
            assert!(db.abs() < 1.5, "click at {start} changed by {db:.1} dB");
        }
    }

    /// Room tone must keep its level, and leave the delay short for the next word.
    #[test]
    fn test_pauses_keep_the_delay_short_and_the_level_steady() {
        for level in [0.0004, 0.004, 0.04] {
            let mut vd = VoiceDepth::new(48000.0);
            let mut seed = 1u32;
            let (mut power_in, mut levels, mut total) = (0.0f32, Vec::new(), 0.0);
            for _ in 0..40 {
                let mut out = 0.0;
                for _ in 0..4800 {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let x = ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * level;
                    let y = vd.process(x);
                    power_in += x * x / 40.0;
                    out += y * y;
                    total += (vd.delay >> 32) as f64 / 192_000.0;
                }
                levels.push(out);
            }
            assert!(total < 48.0 * 7.0, "mean delay {total:.0} samples");
            for l in &levels[1..] {
                let db = 10.0 * (l / power_in).log10();
                assert!(db.abs() < 0.6, "room tone changed by {db:.2} dB");
            }
        }
    }

    #[test]
    fn test_pitch_drops_smoothly_without_level_change() {
        let sr = 48000.0;
        for f0 in [90.0, 120.0, 170.0] {
            let mut vd = VoiceDepth::new(sr);
            let out: Vec<f32> = (0..96000)
                .map(|n| {
                    let t = n as f64 / sr;
                    let x: f64 = (1..=12)
                        .map(|h| (2.0 * PI * f0 * h as f64 * t).sin() / h as f64)
                        .sum();
                    vd.process(0.2 * x as f32)
                })
                .collect();
            let target = f0 * 2.0_f64.powf(DEPTH_SEMITONES / 12.0);
            let period = (sr / target).round() as usize;
            let s = &out[9600..];
            let best = (period * 9 / 10..=period * 11 / 10)
                .max_by(|&a, &b| {
                    let c = |l: usize| s.iter().zip(&s[l..]).map(|(x, y)| x * y).sum::<f32>();
                    (c(a) / (s.len() - a) as f32).total_cmp(&(c(b) / (s.len() - b) as f32))
                })
                .unwrap();
            assert!(best.abs_diff(period) <= 2, "{f0} Hz: {best} vs {period}");

            let rms: Vec<f32> = s
                .chunks_exact(2400)
                .map(|c| (c.iter().map(|x| x * x).sum::<f32>() / 2400.0).sqrt())
                .collect();
            let hi = rms.iter().cloned().fold(0.0, f32::max);
            let lo = rms.iter().cloned().fold(f32::MAX, f32::min);
            assert!(hi / lo < 1.12, "{f0} Hz: level wobble {}", hi / lo);
        }
    }
}
