//! Low-latency WOLA STFT Stationary Spectral Cleaner & Harmonic Voice Detector.
//!
//! Designed for ZERO noise pumping / ZERO "cutting in and out":
//! - Time-invariant smooth stationary noise attenuation (17 dB constant floor, 5-bin
//!   frequency smoothing, 55 ms release) so background air never
//!   surges in behind words or drops into artificial digital black holes.
//! - Unbiased symmetric silence tracking + 4-subwindow Martin minimum-statistics noise
//!   floor estimator that ignores speech, keyboard typing, and paper foley.
//! - Harmonic-pitch vocal detector (`speech_prob`) distinguishing close human vocal cords
//!   from keyboard clatter, desk bumps, and paper rustling.

use crate::fft::Radix2Fft;
use std::f64::consts::PI;

const NUM_MIN_SUBWINDOWS: usize = 4;
const LATE_REV_DELAY_HOPS: usize = 12;
const MIN_VOICED_HOPS: usize = 3;

#[derive(Clone, Copy, Debug)]
pub struct SpectralFrameInfo {
    /// Smoothed human vocal-cord speech presence confidence in [0.0, 1.0].
    pub speech_prob: f32,
    /// Smoothed non-stationary tactile studio foley confidence in [0.0, 1.0].
    pub foley_prob: f32,
    /// Estimated wideband stationary room noise floor in dBFS (e.g. -52.0).
    pub noise_floor_db: f32,
}

#[derive(Clone)]
pub struct SpectralDenoiser {
    fft: Radix2Fft,
    n: usize,
    /// Output step. Gains are worked out on every second one, so the analysis runs every `n / 4`.
    hop: usize,
    bins: usize,
    between: bool,

    window: Vec<f32>,
    synthesis: Vec<f32>,
    in_ring: Vec<f32>,
    ola_ring: Vec<f32>,
    ring_pos: usize,
    hop_count: usize,

    fft_re: Vec<f32>,
    fft_im: Vec<f32>,
    raw_gain: Vec<f32>,
    smooth_gain: Vec<f32>,

    init_noise_psd: Vec<f32>,
    noise_psd: Vec<f32>,
    smoothed_psd: Vec<f32>,
    prev_raw_psd: Vec<f32>,
    prev_clean_psd: Vec<f32>,
    gain_env: Vec<f32>,

    subwin_min: Vec<[f32; NUM_MIN_SUBWINDOWS]>,
    subwin_cur: Vec<f32>,
    subwin_idx: usize,
    subwin_frame_count: usize,
    subwin_len_frames: usize,

    clean_history: Vec<[f32; LATE_REV_DELAY_HOPS]>,
    hist_idx: usize,
    late_rev_psd: Vec<f32>,
    rev_weight_per_bin: Vec<f32>,

    voice_bin_lo: usize,
    voice_bin_hi: usize,
    formant_bin_lo: usize,
    foley_bin_lo: usize,
    foley_bin_hi: usize,
    rev_decay: f32,
    gain_attack: f32,
    gain_release: f32,
    bypass_gains: bool,

    speech_prob: f32,
    foley_prob: f32,
    voiced_run: usize,
    vowel_hold_hops: usize,
    max_vowel_hold_hops: usize,
    noise_floor_db: f32,
}

impl SpectralDenoiser {
    pub fn choose_fft_size(sample_rate: f64) -> usize {
        let target = (sample_rate * 0.010_67).round() as usize;
        target.next_power_of_two().clamp(128, 2048)
    }

    pub fn new(sample_rate: f64) -> Self {
        let n = Self::choose_fft_size(sample_rate);
        let hop = n / 8;
        let analysis_hop = 2 * hop;
        let bins = n / 2 + 1;
        let fft = Radix2Fft::new(n);

        // Asymmetric windows: the analysis sees all `n` samples (full frequency resolution, same
        // energy as a root-Hann), the synthesis only the newest `2 * hop`. Their product is a
        // Hann window of that length, so frames still add up to exactly one, with half the delay.
        let mut window = vec![0.0f32; n];
        let mut synthesis = vec![0.0f32; n];
        let (rise, tail) = (n - hop, n - 2 * hop);
        for i in 0..n {
            let product = |j: usize| 0.5 * (1.0 - (PI * j as f64 / hop as f64).cos());
            let a = if i < rise {
                (0.5 * (1.0 - (PI * i as f64 / rise as f64).cos())).max(0.0).sqrt()
            } else {
                product(i - tail).max(0.0).sqrt()
            };
            window[i] = a as f32;
            if i > tail {
                synthesis[i] = (product(i - tail) / a) as f32;
            }
        }

        let bin_hz = sample_rate / (n as f64);
        let voice_bin_lo = ((115.0 / bin_hz).round() as usize).clamp(1, bins - 2);
        let voice_bin_hi = ((1550.0 / bin_hz).round() as usize).clamp(voice_bin_lo + 1, bins - 1);
        let formant_bin_lo =
            ((280.0 / bin_hz).round() as usize).clamp(voice_bin_lo, voice_bin_hi);
        let foley_bin_lo = ((700.0 / bin_hz).round() as usize).clamp(1, bins - 2);
        let foley_bin_hi = ((12000.0 / bin_hz).round() as usize).clamp(foley_bin_lo + 1, bins - 1);

        // Calibrated USB condenser room + capsule thermal noise prior (~ -52 dBFS wideband)
        let base_sigma2 = 10.0_f64.powf(-52.0 / 10.0);
        let half_n = 0.5 * (n as f64);
        let mut init_noise_psd = vec![0.0f32; bins];
        let mut rev_weight_per_bin = vec![0.0f32; bins];

        for k in 0..bins {
            let f = (k as f64) * bin_hz;
            let shape = if f < 100.0 {
                2.0
            } else if f < 5500.0 {
                1.0
            } else {
                (5500.0 / f).powf(0.7).clamp(0.25, 1.0)
            };
            init_noise_psd[k] = (half_n * base_sigma2 * shape) as f32;

            // Gentle room slapback / desk early-decay polish (220 Hz - 4.2 kHz)
            let rw = if (200.0..=4500.0).contains(&f) {
                let bell = if f < 400.0 {
                    (f - 200.0) / 200.0
                } else if f > 2600.0 {
                    (4500.0 - f) / 1900.0
                } else {
                    1.0
                };
                0.10 * bell
            } else {
                0.0
            };
            rev_weight_per_bin[k] = rw as f32;
        }

        let hop_sec = (analysis_hop as f64) / sample_rate;
        let subwin_len_frames = ((0.40 / hop_sec).round() as usize).max(16);
        let max_vowel_hold_hops = ((0.18 / hop_sec).round() as usize).max(8);
        let rev_decay = (-hop_sec / 0.050).exp() as f32;
        let gain_attack = 1.0 - (-hop_sec / 0.0022).exp() as f32; // 2.2 ms crisp transient open
        let gain_release = 1.0 - (-hop_sec / 0.055).exp() as f32; // 55 ms release: no chatter, no noise tail behind words

        let mut s = Self {
            fft,
            n,
            hop,
            bins,
            between: false,
            window,
            synthesis,
            in_ring: vec![0.0; n],
            ola_ring: vec![0.0; n],
            ring_pos: 0,
            hop_count: 0,
            fft_re: vec![0.0; n],
            fft_im: vec![0.0; n],
            raw_gain: vec![1.0; bins],
            smooth_gain: vec![1.0; bins],
            noise_psd: init_noise_psd.clone(),
            smoothed_psd: init_noise_psd.clone(),
            prev_raw_psd: init_noise_psd.clone(),
            prev_clean_psd: vec![0.0; bins],
            gain_env: vec![1.0; bins],
            subwin_min: vec![[0.0; NUM_MIN_SUBWINDOWS]; bins],
            subwin_cur: init_noise_psd.clone(),
            subwin_idx: 0,
            subwin_frame_count: 0,
            subwin_len_frames,
            clean_history: vec![[0.0; LATE_REV_DELAY_HOPS]; bins],
            hist_idx: 0,
            late_rev_psd: vec![0.0; bins],
            rev_weight_per_bin,
            init_noise_psd,
            voice_bin_lo,
            voice_bin_hi,
            formant_bin_lo,
            foley_bin_lo,
            foley_bin_hi,
            rev_decay,
            gain_attack,
            gain_release,
            bypass_gains: false,
            speech_prob: 0.0,
            foley_prob: 0.0,
            voiced_run: 0,
            vowel_hold_hops: 0,
            max_vowel_hold_hops,
            noise_floor_db: -52.0,
        };
        s.reset();
        s
    }

    pub fn reset(&mut self) {
        self.in_ring.fill(0.0);
        self.ola_ring.fill(0.0);
        self.ring_pos = 0;
        self.hop_count = 0;
        self.between = false;
        self.fft_re.fill(0.0);
        self.fft_im.fill(0.0);
        self.raw_gain.fill(1.0);
        self.smooth_gain.fill(1.0);
        self.noise_psd.copy_from_slice(&self.init_noise_psd);
        self.smoothed_psd.copy_from_slice(&self.init_noise_psd);
        self.prev_raw_psd.copy_from_slice(&self.init_noise_psd);
        self.prev_clean_psd.fill(0.0);
        self.gain_env.fill(1.0);
        for k in 0..self.bins {
            let v = self.init_noise_psd[k] * 4.0;
            self.subwin_min[k] = [v; NUM_MIN_SUBWINDOWS];
            self.subwin_cur[k] = v;
            self.clean_history[k] = [0.0; LATE_REV_DELAY_HOPS];
        }
        self.subwin_idx = 0;
        self.subwin_frame_count = 0;
        self.hist_idx = 0;
        self.late_rev_psd.fill(0.0);
        self.speech_prob = 0.0;
        self.foley_prob = 0.0;
        self.voiced_run = 0;
        self.vowel_hold_hops = 0;
        self.noise_floor_db = -52.0;
    }

    #[inline]
    pub fn latency_samples(&self) -> usize {
        2 * self.hop - 1
    }

    #[inline]
    pub fn frame_info(&self) -> SpectralFrameInfo {
        SpectralFrameInfo {
            speech_prob: self.speech_prob,
            foley_prob: self.foley_prob,
            noise_floor_db: self.noise_floor_db,
        }
    }

    #[cfg(test)]
    pub fn set_unity_test_mode(&mut self, unity: bool) {
        self.bypass_gains = unity;
    }

    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let mask = self.n - 1;
        self.in_ring[self.ring_pos] = x;
        self.hop_count += 1;

        let oldest_pos = (self.ring_pos + 1) & mask;

        if self.hop_count == self.hop {
            self.hop_count = 0;
            self.process_stft_hop(oldest_pos, mask);
        }

        let out_pos = (oldest_pos + self.n - 2 * self.hop) & mask;
        let y = self.ola_ring[out_pos];
        self.ola_ring[out_pos] = 0.0;
        self.ring_pos = oldest_pos;
        y
    }

    #[inline]
    fn apply_gain(&mut self, k: usize, g: f32) {
        self.fft_re[k] *= g;
        self.fft_im[k] *= g;
        if k > 0 && k < self.bins - 1 {
            let mirror = self.n - k;
            self.fft_re[mirror] *= g;
            self.fft_im[mirror] *= g;
        }
    }

    fn process_stft_hop(&mut self, oldest_pos: usize, mask: usize) {
        let n = self.n;
        let bins = self.bins;

        for i in 0..n {
            let idx = (oldest_pos + i) & mask;
            self.fft_re[i] = self.in_ring[idx] * self.window[i];
            self.fft_im[i] = 0.0;
        }

        self.fft.forward(&mut self.fft_re, &mut self.fft_im);

        let between = self.between;
        self.between = !between;
        if self.bypass_gains {
            // nothing to apply
        } else if between {
            for k in 0..bins {
                self.apply_gain(k, self.gain_env[k]);
            }
        } else {
            let mut voice_pow_sum = 0.0f32;
            let mut voice_noise_sum = 0.0f32;
            let mut voice_peak_bin = 0.0f32;
            let mut formant_pow = 0.0f32;
            let mut formant_noise = 0.0f32;
            let voice_bin_count = (self.voice_bin_hi - self.voice_bin_lo + 1).max(1) as f32;
            for k in self.voice_bin_lo..=self.voice_bin_hi {
                let p = self.fft_re[k] * self.fft_re[k] + self.fft_im[k] * self.fft_im[k];
                voice_pow_sum += p;
                voice_noise_sum += self.noise_psd[k];
                if k >= self.formant_bin_lo {
                    formant_pow += p;
                    formant_noise += self.noise_psd[k];
                }
                if p > voice_peak_bin {
                    voice_peak_bin = p;
                }
            }

            let mut foley_pow_sum = 0.0f32;
            let mut foley_flux_sum = 0.0f32;
            let mut foley_noise_sum = 0.0f32;
            let mut hf_only_pow = 0.0f32;
            for k in self.foley_bin_lo..=self.foley_bin_hi {
                let p = self.fft_re[k] * self.fft_re[k] + self.fft_im[k] * self.fft_im[k];
                let prev_p = self.prev_raw_psd[k];
                if p > self.noise_psd[k] * 4.5 {
                    foley_flux_sum += (p - prev_p).max(0.0);
                }
                foley_pow_sum += p;
                foley_noise_sum += self.noise_psd[k];
                if k > self.voice_bin_hi {
                    hf_only_pow += p;
                }
            }

            let frame_voice_snr = voice_pow_sum / voice_noise_sum.max(1e-18);
            let voice_mean_bin = voice_pow_sum / voice_bin_count;
            let harmonic_crest = voice_peak_bin / voice_mean_bin.max(1e-20);
            let vocal_body_dominance = voice_pow_sum / (hf_only_pow + 1e-18);

            // Desk thumps are tonal and loud but nearly all bass; a voice always has formant energy.
            let has_formants =
                formant_pow > 0.12 * voice_pow_sum && formant_pow > 5.0 * formant_noise;
            let voiced_frame = has_formants
                && frame_voice_snr > 5.5
                && harmonic_crest > 2.35
                && vocal_body_dominance > 0.30;
            // The onset of a click can look voiced for a frame or two; a vowel lasts longer.
            self.voiced_run = if voiced_frame { self.voiced_run + 1 } else { 0 };
            let is_pitched_vowel = self.voiced_run >= MIN_VOICED_HOPS;

            if is_pitched_vowel {
                self.vowel_hold_hops = self.max_vowel_hold_hops;
            } else if self.vowel_hold_hops > 0 {
                self.vowel_hold_hops -= 1;
            }

            let raw_snr_speech = ((frame_voice_snr - 4.5) / 14.0).clamp(0.0, 1.0);
            let inst_speech = if is_pitched_vowel {
                raw_snr_speech
            } else if self.vowel_hold_hops > 0 {
                let foley_snr_now = foley_pow_sum / foley_noise_sum.max(1e-18);
                let attached_cons = ((foley_snr_now - 3.0) / 10.0).clamp(0.0, 0.92);
                raw_snr_speech.max(attached_cons)
            } else {
                0.0
            };

            if inst_speech > self.speech_prob {
                self.speech_prob += 0.65 * (inst_speech - self.speech_prob);
            } else {
                self.speech_prob += 0.20 * (inst_speech - self.speech_prob);
            }

            let foley_snr = foley_pow_sum / foley_noise_sum.max(1e-18);
            let foley_flux_ratio = foley_flux_sum / foley_noise_sum.max(1e-18);
            let snr_score = ((foley_snr - 3.6) / 8.0).clamp(0.0, 1.0);
            let flux_score = ((foley_flux_ratio - 1.6) / 4.5).clamp(0.0, 1.0);
            let inst_foley = if foley_snr > 3.2 {
                (0.50 * snr_score + 0.50 * flux_score).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if inst_foley > self.foley_prob {
                self.foley_prob += 0.65 * (inst_foley - self.foley_prob);
            } else {
                self.foley_prob += 0.14 * (inst_foley - self.foley_prob);
            }

            // The floor and over-subtraction are time-invariant so the residual room tone keeps a
            // steady level and colour instead of being gated in and out around words.
            const G_FLOOR: f32 = 0.141; // -17 dB
            const OVERSUB: f32 = 1.6;

            let advance_subwin = {
                self.subwin_frame_count += 1;
                if self.subwin_frame_count >= self.subwin_len_frames {
                    self.subwin_frame_count = 0;
                    true
                } else {
                    false
                }
            };

            let mut total_noise_psd = 0.0f64;

            for k in 0..bins {
                let p =
                    (self.fft_re[k] * self.fft_re[k] + self.fft_im[k] * self.fft_im[k]).max(1e-20);
                self.prev_raw_psd[k] = p;
                let s_psd = 0.84 * self.smoothed_psd[k] + 0.16 * p;
                self.smoothed_psd[k] = s_psd;

                if s_psd > 1e-17 && s_psd < self.subwin_cur[k] {
                    self.subwin_cur[k] = s_psd;
                }
                if advance_subwin {
                    self.subwin_min[k][self.subwin_idx] = self.subwin_cur[k];
                    self.subwin_cur[k] = s_psd.max(1e-16);
                }

                let mut min_est = self.subwin_cur[k];
                for &v in &self.subwin_min[k] {
                    if v < min_est {
                        min_est = v;
                    }
                }
                let unbiased_min_psd = min_est * 2.55;

                let mut n_psd = self.noise_psd[k];
                if self.speech_prob < 0.18 && self.foley_prob < 0.18 && p < n_psd * 4.5 {
                    n_psd += 0.10 * (p - n_psd);
                } else if unbiased_min_psd > n_psd {
                    n_psd += 0.04 * (unbiased_min_psd - n_psd);
                } else if unbiased_min_psd < n_psd * 0.65 && min_est > 1e-17 {
                    n_psd += 0.03 * (unbiased_min_psd - n_psd);
                }

                let min_bound = (0.5 * (n as f64) * 1e-10) as f32;
                let max_bound = (0.5 * (n as f64) * 6.3e-4) as f32;
                n_psd = n_psd.clamp(min_bound, max_bound);
                self.noise_psd[k] = n_psd;
                total_noise_psd += if k == 0 || k == bins - 1 {
                    n_psd as f64
                } else {
                    2.0 * (n_psd as f64)
                };

                let delayed_clean = self.clean_history[k][self.hist_idx];
                let rev_psd =
                    self.rev_decay * self.late_rev_psd[k] + (1.0 - self.rev_decay) * delayed_clean;
                self.late_rev_psd[k] = rev_psd;

                let hf_boost = if k > self.voice_bin_hi { 1.20 } else { 1.0 };
                let interference =
                    (OVERSUB * hf_boost * n_psd + self.rev_weight_per_bin[k] * rev_psd).max(1e-20);

                let gamma = p / interference;
                let post_m1 = (gamma - 1.0).max(0.0);
                let xi = 0.92 * (self.prev_clean_psd[k] / interference) + 0.08 * post_m1;

                // Plain Wiener gain, limited (not offset) by the floor: noise-only bins must
                // actually rest on G_FLOOR, otherwise most of the reduction is lost.
                self.raw_gain[k] = (xi / (1.0 + xi)).max(G_FLOOR);
            }

            if advance_subwin {
                self.subwin_idx = (self.subwin_idx + 1) % NUM_MIN_SUBWINDOWS;
            }

            let noise_var = total_noise_psd / (0.5 * (n as f64) * (n as f64));
            self.noise_floor_db = (10.0 * noise_var.max(1e-12).log10()) as f32;

            // Wide 5-bin Gaussian-like spectral smoothing ([0.10, 0.22, 0.36, 0.22, 0.10])
            // completely prevents narrowband twinkling or spectral grain.
            for k in 0..bins {
                let g_m2 = self.raw_gain[k.saturating_sub(2)];
                let g_m1 = self.raw_gain[k.saturating_sub(1)];
                let g_0 = self.raw_gain[k];
                let g_p1 = self.raw_gain[(k + 1).min(bins - 1)];
                let g_p2 = self.raw_gain[(k + 2).min(bins - 1)];
                self.smooth_gain[k] =
                    0.10 * g_m2 + 0.22 * g_m1 + 0.36 * g_0 + 0.22 * g_p1 + 0.10 * g_p2;
            }

            for k in 0..bins {
                let target = self.smooth_gain[k];
                let cur = self.gain_env[k];
                let coef = if target > cur {
                    self.gain_attack
                } else {
                    self.gain_release
                };
                let g = cur + coef * (target - cur);
                self.gain_env[k] = g;

                let p = self.fft_re[k] * self.fft_re[k] + self.fft_im[k] * self.fft_im[k];
                let clean_p = g * g * p;
                self.prev_clean_psd[k] = clean_p;
                self.clean_history[k][self.hist_idx] = clean_p;

                self.apply_gain(k, g);
            }
            self.hist_idx = (self.hist_idx + 1) % LATE_REV_DELAY_HOPS;
        }

        self.fft.inverse(&mut self.fft_re, &mut self.fft_im);
        for i in n - 2 * self.hop..n {
            let idx = (oldest_pos + i) & mask;
            self.ola_ring[idx] += self.synthesis[i] * self.fft_re[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wola_exact_latency_and_unity_reconstruction() {
        let mut dn = SpectralDenoiser::new(48000.0);
        dn.set_unity_test_mode(true);
        let lat = dn.latency_samples();
        assert_eq!(lat, 127);

        let mut out = Vec::with_capacity(1024);
        for i in 0..1024 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            out.push(dn.process_sample(x));
        }
        for (i, &y) in out.iter().enumerate() {
            if i == lat {
                assert!((y - 1.0).abs() < 1e-6, "impulse peak at {i} was {y}");
            } else {
                assert!(y.abs() < 1e-6, "non-zero leakage at {i}: {y}");
            }
        }
    }

    /// Stationary noise must settle at the intended reduction, and stay there.
    #[test]
    fn test_stationary_noise_reduction_is_deep_and_steady() {
        let mut dn = SpectralDenoiser::new(48000.0);
        let mut seed = 1u32;
        let (mut inp, mut levels) = (0.0f64, Vec::new());
        for block in 0..40 {
            let mut out = 0.0f64;
            for _ in 0..4800 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let x = ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * 0.005;
                let y = dn.process_sample(x);
                out += (y * y) as f64;
                if block >= 20 {
                    inp += (x * x) as f64;
                }
            }
            if block >= 20 {
                levels.push(out);
            }
        }
        let mean_in = inp / 20.0;
        for l in levels {
            let nr = 10.0 * (mean_in / l).log10();
            assert!((14.0..19.0).contains(&nr), "noise reduction {nr:.1} dB");
        }
    }

    #[test]
    fn test_desk_thump_is_not_speech() {
        let mut dn = SpectralDenoiser::new(48000.0);
        for i in 0..9600 {
            let t = i as f32 / 48000.0;
            let x = 0.3 * (-t * 25.0).exp() * (2.0 * std::f32::consts::PI * 95.0 * t).sin();
            dn.process_sample(x);
            assert!(dn.frame_info().speech_prob < 0.3, "at {t}s");
        }
    }
}
