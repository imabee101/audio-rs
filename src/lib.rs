//! `apollo-voice`: High-efficiency, zero-knob, real-time & deterministic offline
//! UA Apollo-style Studio Broadcast Vocal Processor.

pub mod biquad;
pub mod clap;
pub mod depth;
pub mod dsp;
pub mod dynamics;
pub mod echo;
pub mod fft;
pub mod ladspa;
pub mod monitor;
pub mod plugin;
pub mod sinc;
pub mod spectral;
pub mod vst3;
pub mod wav;

pub use dsp::{ApolloProcessor, TelemetrySnapshot};

use biquad::Biquad;

#[derive(Clone, Copy, Debug)]
pub struct LoudnessReport {
    pub integrated_lufs: f64,
    pub sample_peak_dbfs: f64,
    pub active_rms_dbfs: f64,
    pub noise_floor_dbfs: f64,
    pub crest_factor_db: f64,
}

/// Computes ITU-R BS.1770-4 gated integrated loudness (LUFS), sample peak,
/// active speech RMS (P80), and ambient noise floor (P10) on a mono buffer.
pub fn analyze_loudness(samples: &[f32], sample_rate: u32) -> LoudnessReport {
    if samples.is_empty() {
        return LoudnessReport {
            integrated_lufs: -120.0,
            sample_peak_dbfs: -120.0,
            active_rms_dbfs: -120.0,
            noise_floor_dbfs: -120.0,
            crest_factor_db: 0.0,
        };
    }

    let sr = sample_rate as f64;
    // ITU-R BS.1770-4 Stage 1 acoustic head high-shelf (+4 dB @ ~1681 Hz) & Stage 2 RLB HPF (38 Hz)
    let mut k_shelf = Biquad::high_shelf(sr, 1_681.974_450_955_533, 0.707_175_236_955_419_6, 3.999_843_853_973_347);
    let mut k_hpf = Biquad::highpass(sr, 38.135_470_876_024_44, 0.500_327_037_323_877_3);

    let mut peak = 0.0f64;
    let mut k_sq = Vec::with_capacity(samples.len());
    for &s in samples {
        let a = (s as f64).abs();
        if a > peak {
            peak = a;
        }
        let kw = k_hpf.process(k_shelf.process(s)) as f64;
        k_sq.push(kw * kw);
    }

    // 400 ms gating blocks with 75% overlap (100 ms step) per BS.1770-4
    let block_len = ((sr * 0.400).round() as usize).max(1);
    let step_len = ((sr * 0.100).round() as usize).max(1);
    let mut block_powers = Vec::new();

    if k_sq.len() >= block_len {
        let mut start = 0usize;
        while start + block_len <= k_sq.len() {
            let sum: f64 = k_sq[start..start + block_len].iter().sum();
            block_powers.push(sum / (block_len as f64));
            start += step_len;
        }
    } else {
        let sum: f64 = k_sq.iter().sum();
        block_powers.push(sum / (k_sq.len() as f64));
    }

    // Absolute gate at -70 LUFS (-0.691 + 10 log10(z) > -70 => z > 10^((-70 + 0.691)/10))
    let abs_gate_z = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
    let abs_passed: Vec<f64> = block_powers
        .iter()
        .copied()
        .filter(|&z| z > abs_gate_z)
        .collect();

    let integrated_lufs = if abs_passed.is_empty() {
        -120.0
    } else {
        let mean_abs = abs_passed.iter().sum::<f64>() / (abs_passed.len() as f64);
        let rel_gate_z = mean_abs * 0.1; // -10 LU relative gate
        let rel_passed: Vec<f64> = abs_passed
            .into_iter()
            .filter(|&z| z > rel_gate_z)
            .collect();
        if rel_passed.is_empty() {
            -0.691 + 10.0 * mean_abs.max(1e-12).log10()
        } else {
            let mean_rel = rel_passed.iter().sum::<f64>() / (rel_passed.len() as f64);
            -0.691 + 10.0 * mean_rel.max(1e-12).log10()
        }
    };

    // 20 ms unweighted frame RMS percentiles
    let frame_20ms = ((sr * 0.020).round() as usize).max(1);
    let mut frame_dbs = Vec::new();
    for chunk in samples.chunks(frame_20ms) {
        let ms = chunk.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (chunk.len() as f64);
        frame_dbs.push(10.0 * ms.max(1e-12).log10());
    }
    frame_dbs.sort_by(|a, b| a.total_cmp(b));

    let p10 = frame_dbs[(frame_dbs.len() * 10 / 100).min(frame_dbs.len() - 1)];
    let p85 = frame_dbs[(frame_dbs.len() * 85 / 100).min(frame_dbs.len() - 1)];
    let peak_db = 20.0 * peak.max(1e-12).log10();

    LoudnessReport {
        integrated_lufs,
        sample_peak_dbfs: peak_db,
        active_rms_dbfs: p85,
        noise_floor_dbfs: p10,
        crest_factor_db: (peak_db - p85).max(0.0),
    }
}
