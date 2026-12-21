//! Low-latency WOLA STFT Adaptive Spectral Noise & Late-Reverb Suppressor.
//!
//! Uses 75%-overlap periodic root-Hann windowing (exact unity COLA reconstruction,
//! latency = N - 1 samples, ~10.6 ms at 48 kHz) with:
//! - Continuous per-bin MCRA + 4-subwindow minimum-statistics room noise floor estimation
//! - Delayed reverberant tail estimator (200 Hz - 4.8 kHz) for untreated desk/room tightening
//! - Ephraim-Malah decision-directed a-priori SNR Wiener/MMSE gain with formant-preserving
//!   frequency & temporal smoothing (zero watery/musical noise artifacts).

use crate::fft::Radix2Fft;
use std::f64::consts::PI;

const NUM_MIN_SUBWINDOWS: usize = 4;
const LATE_REV_DELAY_HOPS: usize = 12; // ~32 ms early-to-late reverb boundary at 48 kHz

#[derive(Clone, Copy, Debug)]
pub struct SpectralFrameInfo {
    /// Smoothed human vocal-cord speech presence confidence in [0.0, 1.0].
    pub speech_prob: f32,
    /// Smoothed non-stationary tactile studio foley confidence (paper rustle, page turn, keyboard) in [0.0, 1.0].
    pub foley_prob: f32,
    /// Estimated wideband stationary room noise floor in dBFS (e.g. -58.0).
    pub noise_floor_db: f32,
}

#[derive(Clone)]
pub struct SpectralDenoiser {
    fft: Radix2Fft,
    n: usize,
    hop: usize,
    bins: usize,

    // WOLA circular buffers (buffer-size invariant, sample-accurate)
    window: Vec<f32>,
    in_ring: Vec<f32>,
    ola_ring: Vec<f32>,
    ring_pos: usize,
    hop_count: usize,

    // Scratch buffers (pre-allocated, zero heap usage during audio callback)
    fft_re: Vec<f32>,
    fft_im: Vec<f32>,
    raw_gain: Vec<f32>,
    smooth_gain: Vec<f32>,

    // Spectral estimators per bin (0..=N/2)
    init_noise_psd: Vec<f32>,
    noise_psd: Vec<f32>,
    smoothed_psd: Vec<f32>,
    prev_raw_psd: Vec<f32>,
    prev_clean_psd: Vec<f32>,
    gain_env: Vec<f32>,

    // 4-subwindow causal minimum tracker for adapting to rising fan/room noise
    subwin_min: Vec<[f32; NUM_MIN_SUBWINDOWS]>,
    subwin_cur: Vec<f32>,
    subwin_idx: usize,
    subwin_frame_count: usize,
    subwin_len_frames: usize,

    // Late-reverb PSD ring buffer per bin (200 Hz - 4.8 kHz)
    clean_history: Vec<[f32; LATE_REV_DELAY_HOPS]>,
    hist_idx: usize,
    late_rev_psd: Vec<f32>,
    rev_weight_per_bin: Vec<f32>,

    // Time constants & band indices
    voice_bin_lo: usize,
    voice_bin_hi: usize,
    foley_bin_lo: usize,
    foley_bin_hi: usize,
    rev_decay: f32,
    gain_attack: f32,
    gain_release: f32,
    bypass_gains: bool,

    // Exported telemetry
    speech_prob: f32,
    foley_prob: f32,
    vowel_hold_hops: usize,
    max_vowel_hold_hops: usize,
    noise_floor_db: f32,
}

impl SpectralDenoiser {
    /// Selects power-of-two FFT size targeting ~10.67 ms window across any sample rate.
    pub fn choose_fft_size(sample_rate: f64) -> usize {
        let target = (sample_rate * 0.010_67).round() as usize;
        target.next_power_of_two().clamp(128, 2048)
    }

    pub fn new(sample_rate: f64) -> Self {
        let n = Self::choose_fft_size(sample_rate);
        let hop = n / 4;
        let bins = n / 2 + 1;
        let fft = Radix2Fft::new(n);

        // Periodic root-Hann window: sum of w^2 over 4 quarter-shifts == 2.0 identically.
        let mut window = vec![0.0f32; n];
        for (i, w) in window.iter_mut().enumerate() {
            let hann = 0.5 * (1.0 - (2.0 * PI * (i as f64) / (n as f64)).cos());
            *w = hann.max(0.0).sqrt() as f32;
        }

        let bin_hz = sample_rate / (n as f64);
        // Measure speech presence strictly in the human vocal harmonic core (115 Hz - 1550 Hz)
        // where vocal energy exceeds USB electret capsule hiss by >30 dB, avoiding false
        // VAD triggers on high-frequency thermal mic hiss.
        let voice_bin_lo = ((115.0 / bin_hz).round() as usize).clamp(1, bins - 2);
        let voice_bin_hi = ((1550.0 / bin_hz).round() as usize).clamp(voice_bin_lo + 1, bins - 1);
        // Studio foley band (700 Hz - 12 kHz): captures crisp paper rustles, page turns, and tactile transients
        let foley_bin_lo = ((700.0 / bin_hz).round() as usize).clamp(1, bins - 2);
        let foley_bin_hi = ((12000.0 / bin_hz).round() as usize).clamp(foley_bin_lo + 1, bins - 1);

        // Calibrated USB condenser room + capsule thermal noise prior (~ -57 dBFS wideband).
        let base_sigma2 = 10.0_f64.powf(-57.0 / 10.0);
        let half_n = 0.5 * (n as f64);
        let mut init_noise_psd = vec![0.0f32; bins];
        let mut rev_weight_per_bin = vec![0.0f32; bins];

        for k in 0..bins {
            let f = (k as f64) * bin_hz;
            let shape = if f < 100.0 {
                2.2
            } else if f < 5500.0 {
                1.0
            } else {
                (5500.0 / f).powf(0.75).clamp(0.22, 1.0)
            };
            init_noise_psd[k] = (half_n * base_sigma2 * shape) as f32;

            // Late-reverb suppression weight focused on boxy desk/room zone (200 Hz - 4.8 kHz)
            let rw = if (180.0..=5000.0).contains(&f) {
                let bell = if f < 400.0 {
                    (f - 180.0) / 220.0
                } else if f > 2800.0 {
                    (5000.0 - f) / 2200.0
                } else {
                    1.0
                };
                0.18 * bell
            } else {
                0.0
            };
            rev_weight_per_bin[k] = rw as f32;
        }

        let hop_sec = (hop as f64) / sample_rate;
        let subwin_len_frames = ((0.38 / hop_sec).round() as usize).max(16);
        let max_vowel_hold_hops = ((0.18 / hop_sec).round() as usize).max(8); // 180 ms consonant attachment window
        let rev_decay = (-hop_sec / 0.055).exp() as f32; // ~55 ms energy decay (~380 ms RT60)
        let gain_attack = 1.0 - (-hop_sec / 0.0028).exp() as f32; // 2.8 ms fast consonant open
        let gain_release = 1.0 - (-hop_sec / 0.042).exp() as f32; // 42 ms silky decay

        let mut s = Self {
            fft,
            n,
            hop,
            bins,
            window,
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
            foley_bin_lo,
            foley_bin_hi,
            rev_decay,
            gain_attack,
            gain_release,
            bypass_gains: false,
            speech_prob: 0.0,
            foley_prob: 0.0,
            vowel_hold_hops: 0,
            max_vowel_hold_hops,
            noise_floor_db: -60.0,
        };
        s.reset();
        s
    }

    pub fn reset(&mut self) {
        self.in_ring.fill(0.0);
        self.ola_ring.fill(0.0);
        self.ring_pos = 0;
        self.hop_count = 0;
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
        self.vowel_hold_hops = 0;
        self.noise_floor_db = -60.0;
    }

    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.n - 1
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

    /// Sample-accurate streaming WOLA step (completely invariant to host buffer sizes).
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        // Store newest input sample at ring_pos (conceptually index N-1 of sliding window;
        // oldest sample in window is at (ring_pos + 1) & mask).
        let mask = self.n - 1;
        self.in_ring[self.ring_pos] = x;
        self.hop_count += 1;

        let oldest_pos = (self.ring_pos + 1) & mask;

        if self.hop_count == self.hop {
            self.hop_count = 0;
            self.process_stft_hop(oldest_pos, mask);
        }

        // Read fully accumulated sample from oldest_pos, clear slot, and advance ring_pos
        let y = self.ola_ring[oldest_pos];
        self.ola_ring[oldest_pos] = 0.0;
        self.ring_pos = oldest_pos;
        y
    }

    fn process_stft_hop(&mut self, oldest_pos: usize, mask: usize) {
        let n = self.n;
        let bins = self.bins;

        // 1. Window analysis frame in chronological order [oldest_pos .. oldest_pos + N)
        for i in 0..n {
            let idx = (oldest_pos + i) & mask;
            self.fft_re[i] = self.in_ring[idx] * self.window[i];
            self.fft_im[i] = 0.0;
        }

        // 2. Forward FFT
        self.fft.forward(&mut self.fft_re, &mut self.fft_im);

        if !self.bypass_gains {
            // 3A. Compute vocal-core SNR (`speech_prob`) AND non-stationary spectral flux (`foley_prob`)
            // so steady fan/capsule static is stripped while crisp paper rustles & tactile studio foley
            // pass through naturally without watery artifacts or gating chop.
            let mut voice_pow_sum = 0.0f32;
            let mut voice_noise_sum = 0.0f32;
            let mut voice_peak_bin = 0.0f32;
            let voice_bin_count = (self.voice_bin_hi - self.voice_bin_lo + 1).max(1) as f32;
            for k in self.voice_bin_lo..=self.voice_bin_hi {
                let p = self.fft_re[k] * self.fft_re[k] + self.fft_im[k] * self.fft_im[k];
                voice_pow_sum += p;
                voice_noise_sum += self.noise_psd[k];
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
            // Harmonic crest factor in 115-1550 Hz: pitched vocal cords concentrate power into discrete
            // harmonics (crest > 2.4) and carry strong low-mid energy relative to >1.6 kHz hiss/clatter.
            let voice_mean_bin = voice_pow_sum / voice_bin_count;
            let harmonic_crest = voice_peak_bin / voice_mean_bin.max(1e-20);
            let vocal_body_dominance = voice_pow_sum / (hf_only_pow + 1e-18);

            let is_pitched_vowel =
                frame_voice_snr > 5.0 && harmonic_crest > 2.35 && vocal_body_dominance > 0.30;

            if is_pitched_vowel {
                self.vowel_hold_hops = self.max_vowel_hold_hops;
            } else if self.vowel_hold_hops > 0 {
                self.vowel_hold_hops -= 1;
            }

            // Speech confidence is active on pitched vowels AND attached consonants (S/SH/T/K within 180 ms of a vowel),
            // while standalone paper rustling or keyboard typing (low harmonic crest / HF-heavy, no vowel context) stays 0!
            let raw_snr_speech = ((frame_voice_snr - 4.2) / 14.0).clamp(0.0, 1.0);
            let inst_speech = if is_pitched_vowel {
                raw_snr_speech
            } else if self.vowel_hold_hops > 0 {
                // Attached sibilant/consonant within a spoken word
                let foley_snr_now = foley_pow_sum / foley_noise_sum.max(1e-18);
                let attached_cons = ((foley_snr_now - 3.0) / 10.0).clamp(0.0, 0.92);
                raw_snr_speech.max(attached_cons)
            } else {
                0.0
            };

            if inst_speech > self.speech_prob {
                self.speech_prob += 0.65 * (inst_speech - self.speech_prob);
            } else {
                self.speech_prob += 0.22 * (inst_speech - self.speech_prob);
            }

            let foley_snr = foley_pow_sum / foley_noise_sum.max(1e-18);
            let foley_flux_ratio = foley_flux_sum / foley_noise_sum.max(1e-18);
            // Stationary fan/hiss has foley_snr ~ 1.0 and foley_flux_ratio ~ 0.02 (with 4.5x bin gate).
            // Rustling paper / page turns / keyboard foley have foley_snr > 3.8 AND transient flux > 1.8.
            let snr_score = ((foley_snr - 3.6) / 8.0).clamp(0.0, 1.0);
            let flux_score = ((foley_flux_ratio - 1.6) / 4.5).clamp(0.0, 1.0);
            let inst_foley = if foley_snr > 3.2 {
                (0.50 * snr_score + 0.50 * flux_score).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if inst_foley > self.foley_prob {
                self.foley_prob += 0.68 * (inst_foley - self.foley_prob);
            } else {
                self.foley_prob += 0.14 * (inst_foley - self.foley_prob);
            }

            // Combined intentional acoustic activity (voice OR crisp studio foley) protects
            // natural texture from aggressive oversubtraction while pure stationary noise is wiped.
            let active_acoustic = self.speech_prob.max(0.82 * self.foley_prob);
            let g_floor = 0.063 + 0.125 * active_acoustic; // 0.063 (-24.0 dB) .. 0.188 (-14.5 dB)
            let oversub_base = 2.85 - 1.30 * active_acoustic;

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
                let p = (self.fft_re[k] * self.fft_re[k] + self.fft_im[k] * self.fft_im[k]).max(1e-20);
                self.prev_raw_psd[k] = p;
                // Heavy time-smoothing (alpha=0.82) purely for stable Martin minimum-statistics tracking
                let s_psd = 0.82 * self.smoothed_psd[k] + 0.18 * p;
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

                // Unbiased stationary noise update: freeze symmetric fast update during BOTH speech and foley
                let mut n_psd = self.noise_psd[k];
                if self.speech_prob < 0.22 && self.foley_prob < 0.22 && p < n_psd * 5.5 {
                    n_psd += 0.12 * (p - n_psd);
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

                // Extra suppression above 1.6 kHz where USB electret capsules generate white thermal hiss
                let hf_boost = if k > self.voice_bin_hi { 1.45 } else { 1.0 };
                let interference =
                    (oversub_base * hf_boost * n_psd + self.rev_weight_per_bin[k] * rev_psd)
                        .max(1e-20);

                // Ephraim-Malah decision-directed a-priori SNR
                let gamma = p / interference;
                let post_m1 = (gamma - 1.0).max(0.0);
                let xi = 0.88 * (self.prev_clean_psd[k] / interference) + 0.12 * post_m1;

                // Square-root Wiener / MMSE gain curve (natural, transparent vocal timbre)
                let wiener = (xi / (1.0 + xi)).sqrt();
                self.raw_gain[k] = wiener.clamp(g_floor, 1.0);
            }

            if advance_subwin {
                self.subwin_idx = (self.subwin_idx + 1) % NUM_MIN_SUBWINDOWS;
            }

            // Convert total Parseval noise PSD back to wideband RMS dBFS:
            // E[sum_k |X_k|^2] = N * (0.5 * N * sigma^2) => sigma^2 = total_noise_psd / (0.5 * N^2)
            let noise_var = total_noise_psd / (0.5 * (n as f64) * (n as f64));
            self.noise_floor_db = (10.0 * noise_var.max(1e-12).log10()) as f32;

            // 4. 3-bin triangular spectral smoothing to prevent narrowband musical-noise artifacts
            self.smooth_gain[0] = 0.72 * self.raw_gain[0] + 0.28 * self.raw_gain[1];
            for k in 1..(bins - 1) {
                self.smooth_gain[k] = 0.22 * self.raw_gain[k - 1]
                    + 0.56 * self.raw_gain[k]
                    + 0.22 * self.raw_gain[k + 1];
            }
            self.smooth_gain[bins - 1] =
                0.72 * self.raw_gain[bins - 1] + 0.28 * self.raw_gain[bins - 2];

            // 5. Temporal attack/release smoothing & Hermitian spectrum application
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

                self.fft_re[k] *= g;
                self.fft_im[k] *= g;
                if k > 0 && k < bins - 1 {
                    let mirror = n - k;
                    self.fft_re[mirror] *= g;
                    self.fft_im[mirror] *= g;
                }
            }
            self.hist_idx = (self.hist_idx + 1) % LATE_REV_DELAY_HOPS;
        }

        // 6. Inverse FFT and root-Hann synthesis overlap-add (COLA factor = 1/2 for 75% overlap)
        self.fft.inverse(&mut self.fft_re, &mut self.fft_im);
        for i in 0..n {
            let idx = (oldest_pos + i) & mask;
            self.ola_ring[idx] += 0.5 * self.window[i] * self.fft_re[i];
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
        assert_eq!(lat, 511);

        // Impulse test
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

        // Continuous multitone test
        dn.reset();
        let mut input = vec![0.0f32; 4000];
        let mut output = vec![0.0f32; 4000];
        for i in 0..4000 {
            input[i] = 0.5 * ((i as f32) * 0.09).sin() - 0.3 * ((i as f32) * 0.41).cos();
            output[i] = dn.process_sample(input[i]);
        }
        for i in (lat + 512)..4000 {
            assert!(
                (output[i] - input[i - lat]).abs() < 1e-5,
                "WOLA mismatch at {i}: {} vs {}",
                output[i],
                input[i - lat]
            );
        }
    }
}
