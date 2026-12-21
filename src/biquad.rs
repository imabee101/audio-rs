//! Double-precision state biquads, 4th-order Butterworth filters,
//! phase-coherent Linkwitz-Riley 4th-order crossovers, DC blocker,
//! and 2x polyphase half-band oversampler.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Direct-Form II Transposed biquad using f64 internal state and coefficients
/// to eliminate low-frequency quantization noise and denormal stalls.
#[derive(Clone, Copy, Debug)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Default for Biquad {
    fn default() -> Self {
        Self::bypass()
    }
}

impl Biquad {
    #[inline]
    pub const fn bypass() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn clamp_freq(freq_hz: f64, sample_rate: f64) -> f64 {
        freq_hz.clamp(5.0, sample_rate * 0.485)
    }

    pub fn set_highpass(&mut self, sample_rate: f64, freq_hz: f64, q: f64) {
        let f = Self::clamp_freq(freq_hz, sample_rate);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.05));

        let b0 = (1.0 + cos_w0) * 0.5;
        let b1 = -(1.0 + cos_w0);
        let b2 = (1.0 + cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    pub fn highpass(sample_rate: f64, freq_hz: f64, q: f64) -> Self {
        let mut s = Self::bypass();
        s.set_highpass(sample_rate, freq_hz, q);
        s
    }

    pub fn set_lowpass(&mut self, sample_rate: f64, freq_hz: f64, q: f64) {
        let f = Self::clamp_freq(freq_hz, sample_rate);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.05));

        let b0 = (1.0 - cos_w0) * 0.5;
        let b1 = 1.0 - cos_w0;
        let b2 = (1.0 - cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    pub fn lowpass(sample_rate: f64, freq_hz: f64, q: f64) -> Self {
        let mut s = Self::bypass();
        s.set_lowpass(sample_rate, freq_hz, q);
        s
    }

    pub fn set_bandpass(&mut self, sample_rate: f64, freq_hz: f64, q: f64) {
        let f = Self::clamp_freq(freq_hz, sample_rate);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.05));

        let b0 = alpha;
        let b1 = 0.0;
        let b2 = -alpha;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    pub fn bandpass(sample_rate: f64, freq_hz: f64, q: f64) -> Self {
        let mut s = Self::bypass();
        s.set_bandpass(sample_rate, freq_hz, q);
        s
    }

    pub fn set_peaking(&mut self, sample_rate: f64, freq_hz: f64, q: f64, gain_db: f64) {
        let f = Self::clamp_freq(freq_hz, sample_rate);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.05));

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;

        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    pub fn peaking(sample_rate: f64, freq_hz: f64, q: f64, gain_db: f64) -> Self {
        let mut s = Self::bypass();
        s.set_peaking(sample_rate, freq_hz, q, gain_db);
        s
    }

    pub fn set_low_shelf(&mut self, sample_rate: f64, freq_hz: f64, q: f64, gain_db: f64) {
        let f = Self::clamp_freq(freq_hz, sample_rate);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    pub fn low_shelf(sample_rate: f64, freq_hz: f64, q: f64, gain_db: f64) -> Self {
        let mut s = Self::bypass();
        s.set_low_shelf(sample_rate, freq_hz, q, gain_db);
        s
    }

    pub fn set_high_shelf(&mut self, sample_rate: f64, freq_hz: f64, q: f64, gain_db: f64) {
        let f = Self::clamp_freq(freq_hz, sample_rate);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * f / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    pub fn high_shelf(sample_rate: f64, freq_hz: f64, q: f64, gain_db: f64) -> Self {
        let mut s = Self::bypass();
        s.set_high_shelf(sample_rate, freq_hz, q, gain_db);
        s
    }

    #[inline]
    fn set_normalized(&mut self, b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) {
        let inv_a0 = 1.0 / a0;
        self.b0 = b0 * inv_a0;
        self.b1 = b1 * inv_a0;
        self.b2 = b2 * inv_a0;
        self.a1 = a1 * inv_a0;
        self.a2 = a2 * inv_a0;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let xd = x as f64;
        let y = self.b0 * xd + self.z1;
        let mut next_z1 = self.b1 * xd - self.a1 * y + self.z2;
        let mut next_z2 = self.b2 * xd - self.a2 * y;
        // Deterministic denormal flush
        if next_z1.abs() < 1e-30 {
            next_z1 = 0.0;
        }
        if next_z2.abs() < 1e-30 {
            next_z2 = 0.0;
        }
        self.z1 = next_z1;
        self.z2 = next_z2;
        y as f32
    }
}

/// First-order DC blocker (high-pass at ~15 Hz).
#[derive(Clone, Copy, Debug)]
pub struct DcBlocker {
    r: f64,
    x_prev: f64,
    y_prev: f64,
}

impl DcBlocker {
    pub fn new(sample_rate: f64, cutoff_hz: f64) -> Self {
        let r = (-2.0 * PI * cutoff_hz / sample_rate).exp();
        Self {
            r,
            x_prev: 0.0,
            y_prev: 0.0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.x_prev = 0.0;
        self.y_prev = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let xd = x as f64;
        let mut y = xd - self.x_prev + self.r * self.y_prev;
        if y.abs() < 1e-30 {
            y = 0.0;
        }
        self.x_prev = xd;
        self.y_prev = y;
        y as f32
    }
}

/// True 4th-order Butterworth high-pass filter (24 dB/oct, maximally flat passband).
/// Cascade Q values: 1 / (2 cos(pi/8)) = 0.54119610 and 1 / (2 cos(3pi/8)) = 1.30656296.
#[derive(Clone, Copy, Debug)]
pub struct ButterworthHp4 {
    s1: Biquad,
    s2: Biquad,
}

impl ButterworthHp4 {
    pub fn new(sample_rate: f64, freq_hz: f64) -> Self {
        Self {
            s1: Biquad::highpass(sample_rate, freq_hz, 0.541_196_100_146_197),
            s2: Biquad::highpass(sample_rate, freq_hz, 1.306_562_964_876_376_6),
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.s2.process(self.s1.process(x))
    }
}

/// Phase-coherent 4th-order Linkwitz-Riley (LR4) 2-band crossover.
/// Sum `low + high` equals a pure all-pass filter with 0.0000 dB flat magnitude response.
#[derive(Clone, Copy, Debug)]
pub struct Lr4Crossover {
    lp1: Biquad,
    lp2: Biquad,
    hp1: Biquad,
    hp2: Biquad,
}

impl Lr4Crossover {
    pub fn new(sample_rate: f64, crossover_hz: f64) -> Self {
        Self {
            lp1: Biquad::lowpass(sample_rate, crossover_hz, FRAC_1_SQRT_2),
            lp2: Biquad::lowpass(sample_rate, crossover_hz, FRAC_1_SQRT_2),
            hp1: Biquad::highpass(sample_rate, crossover_hz, FRAC_1_SQRT_2),
            hp2: Biquad::highpass(sample_rate, crossover_hz, FRAC_1_SQRT_2),
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.lp1.reset();
        self.lp2.reset();
        self.hp1.reset();
        self.hp2.reset();
    }

    #[inline]
    pub fn split(&mut self, x: f32) -> (f32, f32) {
        let low = self.lp2.process(self.lp1.process(x));
        let high = self.hp2.process(self.hp1.process(x));
        (low, high)
    }
}

/// 2-Stage 175 Hz Broadcast Phase Rotator (Orban/FM Radio Vocal Symmetrizer).
/// Disperses asymmetric male glottal pulse phase (`0.000 dB` flat magnitude across 20 Hz - 20 kHz),
/// lowering raw vocal peak-to-RMS crest factor by ~2-3 dB for richer, smoother chest density
/// and cleaner analog compression.
#[derive(Clone, Copy, Debug)]
pub struct BroadcastPhaseRotator {
    a: f64,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
}

impl BroadcastPhaseRotator {
    pub fn new(sample_rate: f64, center_hz: f64) -> Self {
        let t = (PI * center_hz.clamp(40.0, 1000.0) / sample_rate).tan();
        let a = (t - 1.0) / (t + 1.0);
        Self {
            a,
            x1: 0.0,
            y1: 0.0,
            x2: 0.0,
            y2: 0.0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
        self.x2 = 0.0;
        self.y2 = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let u0 = x as f64;
        let mut u1 = self.a * (u0 - self.y1) + self.x1;
        if u1.abs() < 1e-30 {
            u1 = 0.0;
        }
        self.x1 = u0;
        self.y1 = u1;

        let mut u2 = self.a * (u1 - self.y2) + self.x2;
        if u2.abs() < 1e-30 {
            u2 = 0.0;
        }
        self.x2 = u1;
        self.y2 = u2;
        u2 as f32
    }
}

/// First-order all-pass cell for polyphase half-band 2x oversampling:
/// H(z) = (a + z^-1) / (1 + a * z^-1) evaluated at decimated/polyphase rate.
#[derive(Clone, Copy, Debug, Default)]
struct AllpassCell {
    a: f64,
    x_prev: f64,
    y_prev: f64,
}

impl AllpassCell {
    const fn new(a: f64) -> Self {
        Self {
            a,
            x_prev: 0.0,
            y_prev: 0.0,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.x_prev = 0.0;
        self.y_prev = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let mut y = self.a * (x - self.y_prev) + self.x_prev;
        if y.abs() < 1e-30 {
            y = 0.0;
        }
        self.x_prev = x;
        self.y_prev = y;
        y
    }
}

/// Steep 8th-order elliptic half-band polyphase IIR 2x oversampler (Laurent De Soras HIIR design).
/// >78 dB stopband rejection above Nyquist with minimal latency (~2 samples) and tiny CPU cost.
#[derive(Clone, Copy, Debug)]
pub struct Oversampler2x {
    up_b0: [AllpassCell; 2],
    up_b1: [AllpassCell; 2],
    dn_b0: [AllpassCell; 2],
    dn_b1: [AllpassCell; 2],
}

impl Default for Oversampler2x {
    fn default() -> Self {
        Self::new()
    }
}

impl Oversampler2x {
    // 4-coefficient polyphase half-band design (~80 dB rejection, <0.01 dB passband ripple)
    const A0: f64 = 0.079_866_426_236_357_51;
    const A1: f64 = 0.545_353_651_071_132_2;
    const A2: f64 = 0.283_829_344_874_109_93;
    const A3: f64 = 0.834_411_891_480_737_9;

    pub const fn new() -> Self {
        Self {
            up_b0: [AllpassCell::new(Self::A0), AllpassCell::new(Self::A1)],
            up_b1: [AllpassCell::new(Self::A2), AllpassCell::new(Self::A3)],
            dn_b0: [AllpassCell::new(Self::A0), AllpassCell::new(Self::A1)],
            dn_b1: [AllpassCell::new(Self::A2), AllpassCell::new(Self::A3)],
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        for c in &mut self.up_b0 {
            c.reset();
        }
        for c in &mut self.up_b1 {
            c.reset();
        }
        for c in &mut self.dn_b0 {
            c.reset();
        }
        for c in &mut self.dn_b1 {
            c.reset();
        }
    }

    /// Upsamples `x` into two 2x-rate samples `(y0, y1)` at times `2n` and `2n + 1`.
    #[inline]
    pub fn upsample(&mut self, x: f32) -> (f32, f32) {
        let xd = x as f64;
        let t0 = self.up_b0[0].process(xd);
        let y0 = self.up_b0[1].process(t0);
        let t1 = self.up_b1[0].process(xd);
        let y1 = self.up_b1[1].process(t1);
        (y0 as f32, y1 as f32)
    }

    /// Downsamples two 2x-rate samples `(s0, s1)` (at times `2n` and `2n + 1`) back to 1x-rate.
    /// Evaluates H(z) = 0.5 * [A0(z^2) + z^-1 A1(z^2)] at time `2n + 1`:
    /// current sample is `s1` -> A0, z^-1 sample is `s0` -> A1.
    #[inline]
    pub fn downsample(&mut self, s0: f32, s1: f32) -> f32 {
        let t0 = self.dn_b0[0].process(s1 as f64);
        let b0 = self.dn_b0[1].process(t0);
        let t1 = self.dn_b1[0].process(s0 as f64);
        let b1 = self.dn_b1[1].process(t1);
        (0.5 * (b0 + b1)) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lr4_flat_reconstruction() {
        let sr = 48000.0;
        let mut xover = Lr4Crossover::new(sr, 4500.0);
        // Test steady-state sine RMS gain across frequencies (immune to discrete sample-phase grid)
        for &freq in &[80.0, 400.0, 1500.0, 4500.0, 8000.0, 14000.0] {
            xover.reset();
            let mut in_sq = 0.0f64;
            let mut out_sq = 0.0f64;
            for n in 0..4800 {
                let x = (2.0 * PI * freq * (n as f64) / sr).sin() as f32;
                let (lo, hi) = xover.split(x);
                let y = lo + hi;
                if n >= 2400 {
                    in_sq += (x as f64) * (x as f64);
                    out_sq += (y as f64) * (y as f64);
                }
            }
            let gain = (out_sq / in_sq).sqrt();
            assert!(
                (gain - 1.0).abs() < 1e-4,
                "LR4 sum not flat at {freq} Hz: gain={gain}"
            );
        }
    }

    #[test]
    fn test_oversampler_unity_passband() {
        let sr = 48000.0;
        let mut os = Oversampler2x::new();
        for &freq in &[120.0, 1000.0, 8000.0, 16000.0] {
            os.reset();
            let mut in_sq = 0.0f64;
            let mut out_sq = 0.0f64;
            for n in 0..2400 {
                let x = (2.0 * PI * freq * (n as f64) / sr).sin() as f32;
                let (u0, u1) = os.upsample(x);
                let y = os.downsample(u0, u1);
                if n >= 1200 {
                    in_sq += (x as f64) * (x as f64);
                    out_sq += (y as f64) * (y as f64);
                }
            }
            let gain = (out_sq / in_sq).sqrt();
            assert!(
                (gain - 1.0).abs() < 0.005,
                "Oversampler passband error at {freq} Hz: gain={gain}"
            );
        }
    }
}
