//! Shared 16-tap windowed-sinc fractional interpolator.

use std::f64::consts::PI;

pub const TAPS: usize = 16;
const PHASES: usize = 512;

#[derive(Clone)]
pub struct SincTable {
    rows: Vec<[f32; TAPS]>,
}

impl SincTable {
    /// `cutoff` is relative to Nyquist: 1.0 for plain interpolation, lower when downsampling.
    pub fn new(cutoff: f64) -> Self {
        let mut rows = vec![[0.0f32; TAPS]; PHASES + 1];
        for (p, row) in rows.iter_mut().enumerate() {
            let frac = p as f64 / PHASES as f64;
            let mut c = [0.0f64; TAPS];
            for (i, v) in c.iter_mut().enumerate() {
                let t = i as f64 - (TAPS / 2 - 1) as f64 - frac;
                let x = t * cutoff;
                let s = if x.abs() < 1e-9 { 1.0 } else { (PI * x).sin() / (PI * x) };
                let w = (0.5 * PI * t / (TAPS / 2) as f64).cos().max(0.0);
                *v = s * w * w;
            }
            let sum: f64 = c.iter().sum();
            for (r, v) in row.iter_mut().zip(c) {
                *r = (v / sum) as f32;
            }
        }
        Self { rows }
    }

    /// Interpolates at `TAPS / 2 - 1 + frac` within the 16 points returned by `at(0..16)`.
    #[inline]
    pub fn interpolate(&self, frac: f32, at: impl Fn(usize) -> f32) -> f32 {
        let pos = frac * PHASES as f32;
        let p = (pos as usize).min(PHASES - 1);
        let f = pos - p as f32;
        let (a, b) = (&self.rows[p], &self.rows[p + 1]);
        let mut y = 0.0;
        for i in 0..TAPS {
            y += at(i) * (a[i] + f * (b[i] - a[i]));
        }
        y
    }
}
