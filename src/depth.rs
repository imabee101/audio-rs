//! Subtle voice deepening: pitch and formants lowered together by a fraction of a semitone.
//!
//! The signal is read slightly slower than it is written. When the read point falls too far
//! behind, it jumps forward by a whole number of glottal cycles, found by normalized
//! cross-correlation, and crossfades. A few splices per second, each on a matching waveform.

use crate::sinc::{SincTable, TAPS};

/// Shift in semitones. Beyond about -1.5 it starts to sound processed.
const DEPTH_SEMITONES: f64 = -0.8;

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
    sinc: SincTable,
}

const ONE: f64 = 4_294_967_296.0;

impl VoiceDepth {
    pub fn new(sample_rate: f64) -> Self {
        let ms = |v: f64| (sample_rate * v * 0.001).round() as usize;
        let margin = ms(2.0).max(TAPS);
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
    }

    /// Nominal delay. The actual one wanders a few milliseconds around it.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.margin + self.lag_max - self.lag_max / 3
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
        self.old_delay = self.delay;
        self.delay -= (best as u64) << 32;
        self.fade_pos = 0;
        self.fade_rho = rho.clamp(0.0, 1.0);
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.write = (self.write + 1) & self.mask;
        self.buf[self.write] = x;
        self.delay += self.drift;
        self.old_delay += self.drift;

        if self.fade_pos >= self.fade_len
            && (self.delay >> 32) as usize >= self.margin + self.lag_max
        {
            self.start_splice();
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
