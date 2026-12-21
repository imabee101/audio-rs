//! High-efficiency, zero-allocation Radix-2 FFT/IFFT with precomputed twiddles.
//! Strictly deterministic IEEE-754 arithmetic.

use std::f64::consts::PI;

#[derive(Clone)]
pub struct Radix2Fft {
    n: usize,
    bit_rev: Vec<usize>,
    twiddle_re: Vec<f32>,
    twiddle_im: Vec<f32>,
    inv_n: f32,
}

impl Radix2Fft {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 4, "FFT size must be a power of two >= 4");
        let bits = n.trailing_zeros() as usize;
        let mut bit_rev = vec![0usize; n];
        for (i, item) in bit_rev.iter_mut().enumerate() {
            *item = i.reverse_bits() >> (usize::BITS as usize - bits);
        }

        // Precompute twiddles for all butterfly stages sequentially.
        // Total twiddles across log2(n) stages = 1 + 2 + 4 + ... + n/2 = n - 1.
        let mut twiddle_re = Vec::with_capacity(n);
        let mut twiddle_im = Vec::with_capacity(n);
        let mut half = 1usize;
        while half < n {
            let step_angle = -PI / (half as f64);
            for k in 0..half {
                let angle = step_angle * (k as f64);
                twiddle_re.push(angle.cos() as f32);
                twiddle_im.push(angle.sin() as f32);
            }
            half <<= 1;
        }

        Self {
            n,
            bit_rev,
            twiddle_re,
            twiddle_im,
            inv_n: 1.0 / (n as f32),
        }
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.n
    }

    /// In-place forward complex FFT. Zero allocations.
    pub fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);

        for i in 0..n {
            let j = self.bit_rev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let mut tw_offset = 0usize;
        let mut half = 1usize;
        while half < n {
            let step = half << 1;
            let tw_re_slice = &self.twiddle_re[tw_offset..tw_offset + half];
            let tw_im_slice = &self.twiddle_im[tw_offset..tw_offset + half];

            let mut base = 0usize;
            while base < n {
                for k in 0..half {
                    let i0 = base + k;
                    let i1 = i0 + half;
                    let wr = tw_re_slice[k];
                    let wi = tw_im_slice[k];
                    let xr = re[i1];
                    let xi = im[i1];

                    let tr = wr * xr - wi * xi;
                    let ti = wr * xi + wi * xr;

                    let u_re = re[i0];
                    let u_im = im[i0];
                    re[i0] = u_re + tr;
                    im[i0] = u_im + ti;
                    re[i1] = u_re - tr;
                    im[i1] = u_im - ti;
                }
                base += step;
            }

            tw_offset += half;
            half = step;
        }
    }

    /// In-place inverse complex IFFT, normalized by 1/N. Zero allocations.
    pub fn inverse(&self, re: &mut [f32], im: &mut [f32]) {
        for v in im.iter_mut() {
            *v = -*v;
        }
        self.forward(re, im);
        let scale = self.inv_n;
        for v in re.iter_mut() {
            *v *= scale;
        }
        for v in im.iter_mut() {
            *v = -*v * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fft_roundtrip() {
        let fft = Radix2Fft::new(512);
        let mut orig = vec![0.0f32; 512];
        for (i, v) in orig.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin() + 0.4 * ((i as f32) * 0.71).cos();
        }
        let mut re = orig.clone();
        let mut im = vec![0.0f32; 512];
        fft.forward(&mut re, &mut im);
        fft.inverse(&mut re, &mut im);
        for i in 0..512 {
            assert!((re[i] - orig[i]).abs() < 1e-5, "mismatch at {i}: {} vs {}", re[i], orig[i]);
            assert!(im[i].abs() < 1e-5);
        }
    }
}
