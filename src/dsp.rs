//! Complete zero-knob UA Apollo-style Studio Broadcast DSP chain.
//!
//! Guarantees:
//! - Zero heap allocations in `process_sample`, `process_mono`, and `process_stereo`
//! - 100% deterministic IEEE-754 output across repeated runs
//! - Strictly invariant to host buffer / quantum size (1 sample vs 64 vs 1024)

use crate::biquad::{ButterworthHp4, DcBlocker};
use crate::dynamics::{
    AdaptiveExpander, AdaptiveToneEngine, Fet1176Compressor, LookaheadLimiter, OptoLa2aLeveler,
    PlosiveGuard, SplitBandDeEsser, StudioSculptEq, UnisonPreamp, VocalRider,
};
use crate::spectral::SpectralDenoiser;

#[derive(Clone, Copy, Debug, Default)]
pub struct TelemetrySnapshot {
    pub noise_floor_db: f32,
    pub speech_prob: f32,
    pub rider_gain_db: f32,
    pub chest_contour_db: f32,
    pub fet_gr_db: f32,
    pub opto_gr_db: f32,
    pub max_plosive_gr_db: f32,
    pub max_deesser_gr_db: f32,
}

#[derive(Clone)]
pub struct ApolloProcessor {
    sample_rate: f64,
    // Stage 1: Subsonic & DC cleanup
    dc_blocker: DcBlocker,
    subsonic_hpf: ButterworthHp4,
    // Stage 2: Low-latency WOLA STFT Adaptive Denoiser & Room De-Reverb
    spectral: SpectralDenoiser,
    // Stage 3: Noise-floor-linked Soft-Knee Downward Expander
    expander: AdaptiveExpander,
    // Stage 4: 115 Hz LR4 Split-Band Plosive Guard
    plosive_guard: PlosiveGuard,
    // Stage 5: VAD-Gated Auto-Calibrating Broadcast Vocal Rider
    rider: VocalRider,
    // Stage 6: Automatic Proximity Contour, Dynamic 305 Hz De-Mud, & 4.38 kHz Bite Tamer
    adaptive_tone: AdaptiveToneEngine,
    // Stage 7: 2x-Oversampled UA Class-A Transformer & Triode Preamp
    preamp: UnisonPreamp,
    // Stage 8: Serial UA 1176LN FET Peak Catcher + Teletronix LA-2A Optical Leveler
    fet_1176: Fet1176Compressor,
    opto_la2a: OptoLa2aLeveler,
    // Stage 9: Neve 1073 Presence, Honk Polish, & Pultec Silky Air EQ
    sculpt_eq: StudioSculptEq,
    // Stage 10: 4.35 kHz LR4 Level-Independent Relative Split-Band De-Esser
    deesser: SplitBandDeEsser,
    // Stage 11: 1.5 ms Lookahead Brickwall Broadcast Limiter (-1.2 dBFS ceiling)
    limiter: LookaheadLimiter,
}

impl ApolloProcessor {
    pub fn new(sample_rate: f64) -> Self {
        let sr = sample_rate.clamp(8000.0, 384_000.0);
        Self {
            sample_rate: sr,
            dc_blocker: DcBlocker::new(sr, 16.0),
            subsonic_hpf: ButterworthHp4::new(sr, 78.0),
            spectral: SpectralDenoiser::new(sr),
            expander: AdaptiveExpander::new(sr),
            plosive_guard: PlosiveGuard::new(sr),
            rider: VocalRider::new(sr),
            adaptive_tone: AdaptiveToneEngine::new(sr),
            preamp: UnisonPreamp::new(sr),
            fet_1176: Fet1176Compressor::new(sr),
            opto_la2a: OptoLa2aLeveler::new(sr),
            sculpt_eq: StudioSculptEq::new(sr),
            deesser: SplitBandDeEsser::new(sr),
            limiter: LookaheadLimiter::new(sr, -1.2),
        }
    }

    pub fn reset(&mut self) {
        self.dc_blocker.reset();
        self.subsonic_hpf.reset();
        self.spectral.reset();
        self.expander.reset();
        self.plosive_guard.reset();
        self.rider.reset();
        self.adaptive_tone.reset();
        self.preamp.reset();
        self.fet_1176.reset();
        self.opto_la2a.reset();
        self.sculpt_eq.reset();
        self.deesser.reset();
        self.limiter.reset();
    }

    #[inline]
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// Exact algorithmic group delay of the linear lookahead stages (WOLA + Lookahead Limiter).
    /// At 48 kHz: 511 + 72 = 583 samples (12.15 ms).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.spectral.latency_samples() + self.limiter.latency_samples()
    }

    pub fn telemetry(&self) -> TelemetrySnapshot {
        let info = self.spectral.frame_info();
        TelemetrySnapshot {
            noise_floor_db: info.noise_floor_db,
            speech_prob: info.speech_prob,
            rider_gain_db: self.rider.current_gain_db(),
            chest_contour_db: self.adaptive_tone.chest_boost_db(),
            fet_gr_db: self.fet_1176.gain_reduction_db(),
            opto_gr_db: self.opto_la2a.gain_reduction_db(),
            max_plosive_gr_db: self.plosive_guard.max_reduction_db(),
            max_deesser_gr_db: self.deesser.max_reduction_db(),
        }
    }

    /// Processes a single mono audio sample in real time (zero allocations).
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        // Sanitize NaN/Inf from buggy upstream drivers
        let x0 = if input.is_finite() {
            input.clamp(-8.0, 8.0)
        } else {
            0.0
        };

        // 1. Subsonic rumble & DC elimination (24 dB/oct < 78 Hz)
        let x1 = self.subsonic_hpf.process(self.dc_blocker.process(x0));

        // 2. Adaptive WOLA spectral noise & room-reflection suppressor
        let x2 = self.spectral.process_sample(x1);
        let info = self.spectral.frame_info();

        // 3. Noise-floor-linked soft-knee downward expander
        let x3 = self.expander.process(x2, info);

        // 4. Dynamic 115 Hz split-band Plosive Guard
        let x4 = self.plosive_guard.process(x3);

        // 5. Intelligent VAD-gated Broadcast Vocal Rider (-20.5 dBFS target)
        let x5 = self.rider.process(x4, info);

        // 6. Adaptive Proximity Compensation + Dynamic 305 Hz De-Mud + 4.38 kHz Bite Tamer
        let x6 = self.adaptive_tone.process(x5, info);
        let chest_db = self.adaptive_tone.chest_boost_db();

        // 7. 2x-Oversampled UA Class-A Transformer & Triode Preamp
        let x7 = self.preamp.process(x6, chest_db);

        // 8. Dual-stage UA 1176LN FET -> Teletronix LA-2A Optical compression
        let x8 = self.opto_la2a.process(self.fet_1176.process(x7));

        // 9. Neve 1073 Presence, Mid Honk Polish, & Pultec Silky Air
        let x9 = self.sculpt_eq.process(x8);

        // 10. Level-independent relative 4.35 kHz Split-Band De-Esser
        let x10 = self.deesser.process(x9);

        // 11. 1.5 ms Lookahead Broadcast Brickwall Limiter (-1.2 dBFS ceiling)
        self.limiter.process(x10)
    }

    /// Processes a mono slice (safe even when `input` and `output` alias via in-place wrapper).
    #[inline]
    pub fn process_mono(&mut self, input: &[f32], output: &mut [f32]) {
        let len = input.len().min(output.len());
        for i in 0..len {
            output[i] = self.process_sample(input[i]);
        }
    }

    /// Processes a single mono microphone source captured over a 2-channel stereo bus
    /// (such as USB mics like the HyperX SoloCast exposing `[FL, FR]` dual-mono),
    /// summing `0.5 * (L + R)` into the studio vocal chain and writing coherent dual-mono output.
    #[inline]
    pub fn process_dual_mono_mic(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let len = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        for i in 0..len {
            let mono = 0.5 * (in_l[i] + in_r[i]);
            let y = self.process_sample(mono);
            out_l[i] = y;
            out_r[i] = y;
        }
    }

    /// Offline file helper: processes an entire mono buffer and automatically compensates
    /// the exact algorithmic latency (`latency_samples()`), returning a `Vec<f32>` of
    /// identical length and sample-accurate time alignment to `input`.
    pub fn process_offline_compensated(&mut self, input: &[f32]) -> Vec<f32> {
        self.reset();
        let lat = self.latency_samples();
        let mut out = Vec::with_capacity(input.len());

        for (i, &x) in input.iter().enumerate() {
            let y = self.process_sample(x);
            if i >= lat {
                out.push(y);
            }
        }
        // Flush lookahead tail with zeros so output length == input length identically
        let remaining = input.len().saturating_sub(out.len());
        for _ in 0..remaining {
            out.push(self.process_sample(0.0));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_bit_exact_determinism_and_buffer_size_invariance() {
        let sr = 48000.0;
        let len = 24000; // 0.5s synthetic speech + noise + sibilant burst
        let mut signal = vec![0.0f32; len];
        for (i, s) in signal.iter_mut().enumerate() {
            let t = (i as f64) / sr;
            // Deterministic pseudo-noise + male harmonic voice + sibilant segment
            let noise = 0.0012 * ((i as f64 * 12.9898).sin() * 43758.5453).fract() as f32;
            let voice = if t > 0.08 && t < 0.42 {
                0.04 * (2.0 * PI * 145.0 * t).sin() as f32
                    + 0.03 * (2.0 * PI * 290.0 * t).sin() as f32
                    + 0.015 * (2.0 * PI * 1160.0 * t).sin() as f32
            } else {
                0.0
            };
            let sib = if t > 0.30 && t < 0.36 {
                0.035 * (2.0 * PI * 5800.0 * t).sin() as f32
            } else {
                0.0
            };
            *s = noise + voice + sib;
        }

        // Run 1: 1024-sample blocks
        let mut p1 = ApolloProcessor::new(sr);
        let mut out1 = vec![0.0f32; len];
        for (in_chunk, out_chunk) in signal.chunks(1024).zip(out1.chunks_mut(1024)) {
            p1.process_mono(in_chunk, out_chunk);
        }

        // Run 2: 64-sample blocks
        let mut p2 = ApolloProcessor::new(sr);
        let mut out2 = vec![0.0f32; len];
        for (in_chunk, out_chunk) in signal.chunks(64).zip(out2.chunks_mut(64)) {
            p2.process_mono(in_chunk, out_chunk);
        }

        // Run 3: Irregular prime-sized blocks (1, 13, 257)
        let mut p3 = ApolloProcessor::new(sr);
        let mut out3 = vec![0.0f32; len];
        let mut idx = 0usize;
        let sizes = [1usize, 13, 257, 79, 509];
        let mut s_idx = 0usize;
        while idx < len {
            let step = sizes[s_idx % sizes.len()].min(len - idx);
            p3.process_mono(&signal[idx..idx + step], &mut out3[idx..idx + step]);
            idx += step;
            s_idx += 1;
        }

        // Verify 100% bit-for-bit equality (to_bits) across all three runs!
        for i in 0..len {
            assert_eq!(
                out1[i].to_bits(),
                out2[i].to_bits(),
                "Bit mismatch between 1024-block and 64-block at sample {i}"
            );
            assert_eq!(
                out1[i].to_bits(),
                out3[i].to_bits(),
                "Bit mismatch between 1024-block and irregular blocks at sample {i}"
            );
            assert!(out1[i].is_finite());
            assert!(out1[i].abs() <= 0.872, "Limiter ceiling exceeded: {}", out1[i]);
        }
    }
}
