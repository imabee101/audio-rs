//! Complete zero-knob UA Apollo-style Studio Broadcast DSP chain.
//!
//! Guarantees:
//! - Zero heap allocations in `process_sample`, `process_mono`, and `process_stereo`
//! - 100% deterministic IEEE-754 output across repeated runs
//! - Strictly invariant to host buffer / quantum size (1 sample vs 64 vs 1024)

use crate::biquad::{BroadcastPhaseRotator, ButterworthHp4, DcBlocker};
use crate::depth::VoiceDepth;
use crate::dynamics::{
    AdaptiveExpander, AdaptiveToneEngine, Fet1176Compressor, FoleyTransientCushion,
    LookaheadLimiter, OptoLa2aLeveler, PlosiveGuard, SplitBandDeEsser, StudioSculptEq,
    UnisonPreamp, VocalRider,
};
use crate::spectral::SpectralDenoiser;

#[derive(Clone, Copy, Debug, Default)]
pub struct TelemetrySnapshot {
    pub noise_floor_db: f32,
    pub speech_prob: f32,
    pub foley_prob: f32,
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
    // Stage 1: Subsonic, DC cleanup, & 2-stage 175 Hz Broadcast Phase Rotator
    dc_blocker: DcBlocker,
    subsonic_hpf: ButterworthHp4,
    phase_rotator: BroadcastPhaseRotator,
    // Stage 2: Low-latency WOLA STFT Adaptive Denoiser, Foley Detector & Room De-Reverb
    spectral: SpectralDenoiser,
    // Stage 3: Foley-aware Soft-Knee Downward Expander & De-Breath
    expander: AdaptiveExpander,
    // Stage 4: 142 Hz LR4 Split-Band Plosive Guard & Keyboard "Clack-to-Thock" Transient Cushion
    plosive_guard: PlosiveGuard,
    foley_cushion: FoleyTransientCushion,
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
    // Between stages 10 and 11: subtle pitch + formant lowering
    depth: VoiceDepth,
}

impl ApolloProcessor {
    pub fn new(sample_rate: f64) -> Self {
        let sr = sample_rate.clamp(8000.0, 384_000.0);
        Self {
            sample_rate: sr,
            dc_blocker: DcBlocker::new(sr, 16.0),
            subsonic_hpf: ButterworthHp4::new(sr, 78.0),
            phase_rotator: BroadcastPhaseRotator::new(sr, 175.0),
            spectral: SpectralDenoiser::new(sr),
            expander: AdaptiveExpander::new(sr),
            plosive_guard: PlosiveGuard::new(sr),
            foley_cushion: FoleyTransientCushion::new(sr),
            rider: VocalRider::new(sr),
            adaptive_tone: AdaptiveToneEngine::new(sr),
            preamp: UnisonPreamp::new(sr),
            fet_1176: Fet1176Compressor::new(sr),
            opto_la2a: OptoLa2aLeveler::new(sr),
            sculpt_eq: StudioSculptEq::new(sr),
            deesser: SplitBandDeEsser::new(sr),
            limiter: LookaheadLimiter::new(sr, -1.2),
            depth: VoiceDepth::new(sr),
        }
    }

    pub fn reset(&mut self) {
        self.dc_blocker.reset();
        self.subsonic_hpf.reset();
        self.phase_rotator.reset();
        self.spectral.reset();
        self.expander.reset();
        self.plosive_guard.reset();
        self.foley_cushion.reset();
        self.rider.reset();
        self.adaptive_tone.reset();
        self.preamp.reset();
        self.fet_1176.reset();
        self.opto_la2a.reset();
        self.sculpt_eq.reset();
        self.deesser.reset();
        self.limiter.reset();
        self.depth.reset();
    }

    #[inline]
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// Nominal algorithmic delay: WOLA + voice depth + lookahead limiter.
    /// At 48 kHz: 511 + 496 + 72 = 1079 samples (22.5 ms). The voice-depth part varies by a few ms.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.spectral.latency_samples()
            + self.depth.latency_samples()
            + self.limiter.latency_samples()
    }

    pub fn telemetry(&self) -> TelemetrySnapshot {
        let info = self.spectral.frame_info();
        TelemetrySnapshot {
            noise_floor_db: info.noise_floor_db,
            speech_prob: info.speech_prob,
            foley_prob: info.foley_prob,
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

        // 1. Subsonic rumble & DC elimination (24 dB/oct < 78 Hz) + 175 Hz Broadcast Phase Rotator
        let x1 = self
            .phase_rotator
            .process(self.subsonic_hpf.process(self.dc_blocker.process(x0)));

        // 2. Adaptive WOLA spectral noise, foley detector & room-reflection suppressor
        let x2 = self.spectral.process_sample(x1);
        let info = self.spectral.frame_info();

        // 3. Foley-preserving soft-knee downward expander & breath tamer
        let x3 = self.expander.process(x2, info);

        // 4. Dynamic 142 Hz split-band Plosive Guard
        let x4 = self.plosive_guard.process(x3);

        // 5. VAD-gated Vocal Rider (-20.5 dBFS target, locked during typing/paper)
        let x5 = self.rider.process(x4, info);

        // 6. Adaptive Proximity Compensation + Dynamic 310 Hz De-Mud + 4.45 kHz Bite Tamer
        let x6 = self.adaptive_tone.process(x5, info);
        let chest_db = self.adaptive_tone.chest_boost_db();

        // 7. 2x-Oversampled UA Class-A Transformer & Triode Preamp
        let x7 = self.preamp.process(x6, chest_db);

        // 8. Dual-stage UA 1176LN FET -> Teletronix LA-2A Optical compression
        let x8 = self.opto_la2a.process(self.fet_1176.process(x7));

        // 9. Neve 1073 Presence, Mid Honk Polish, & Pultec Silky Air
        let x9 = self.sculpt_eq.process(x8);

        // 10. Keyboard "Clack-to-Thock" Transient Cushion + Speech-Gated 4.7 kHz Split-Band De-Esser
        let x10 = self
            .deesser
            .process(self.foley_cushion.process(x9, info), info);

        // 11. 1.5 ms Lookahead Broadcast Brickwall Limiter (-1.2 dBFS ceiling)
        self.limiter.process(self.depth.process(x10))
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

    #[test]
    fn test_phase_rotator_flat_magnitude_and_peak_reduction() {
        let sr = 48000.0;
        let mut rot = BroadcastPhaseRotator::new(sr, 175.0);
        for &freq in &[70.0, 150.0, 500.0, 2500.0, 12000.0] {
            rot.reset();
            let mut in_sq = 0.0f64;
            let mut out_sq = 0.0f64;
            for n in 0..4800 {
                let x = (2.0 * PI * freq * (n as f64) / sr).sin() as f32;
                let y = rot.process(x);
                if n >= 2400 {
                    in_sq += (x as f64) * (x as f64);
                    out_sq += (y as f64) * (y as f64);
                }
            }
            let gain = (out_sq / in_sq).sqrt();
            assert!((gain - 1.0).abs() < 1e-4, "Phase rotator not flat at {freq}: {gain}");
        }

        // Asymmetric male glottal pulse train (harmonics 1..8 all cosine-aligned -> high +peak)
        rot.reset();
        let mut in_peak = 0.0f32;
        let mut out_peak = 0.0f32;
        for n in 0..4800 {
            let t = (n as f64) / sr;
            let mut x = 0.0f64;
            for h in 1..=8 {
                x += (1.0 / (h as f64)) * (2.0 * PI * 140.0 * (h as f64) * t).cos();
            }
            let xf = (x * 0.25) as f32;
            let yf = rot.process(xf);
            if n >= 2400 {
                in_peak = in_peak.max(xf.abs());
                out_peak = out_peak.max(yf.abs());
            }
        }
        assert!(
            out_peak < in_peak * 0.86,
            "Expected phase rotator to symmetrize glottal crest: in={in_peak}, out={out_peak}"
        );
    }

    #[test]
    fn test_studio_foley_preservation_and_rider_lock() {
        let sr = 48000.0;
        let mut proc = ApolloProcessor::new(sr);

        // 1. Feed 0.4s of normal male voice at -32 dBFS so rider locks onto speech
        for n in 0..19200 {
            let t = (n as f64) / sr;
            let v = 0.022 * (2.0 * PI * 145.0 * t).sin() as f32
                + 0.016 * (2.0 * PI * 290.0 * t).sin() as f32
                + 0.008 * (2.0 * PI * 870.0 * t).sin() as f32;
            let _ = proc.process_sample(v);
        }
        let locked_rider_db = proc.telemetry().rider_gain_db;
        assert!(locked_rider_db > 8.0);

        // 2. Feed 0.25s of stationary room hiss (-60 dBFS)
        for n in 0..12000 {
            let noise = 0.0009 * (((n as f64) * 12.9898).sin() * 43758.5453).fract() as f32;
            let _ = proc.process_sample(noise);
        }

        // 3. Reset de-esser max tracker test: feed modulated high-freq paper rustle foley (1.2 - 11 kHz)
        let mut proc_foley = proc.clone();
        let mut max_foley_prob = 0.0f32;
        for n in 0..14000usize {
            let t = (n as f64) / sr;
            // Amplitude-modulated broadband crisp paper rustle bursts
            let env = ((2.0 * PI * 19.0 * t).sin().abs().powf(2.2)) as f32;
            let white = (((n as f64) * 78.233).sin() * 43758.5453).fract() as f32 - 0.5;
            // High-frequency crisp texture (diff of white noise emphasizes >2 kHz)
            let prev_white = ((((n.saturating_sub(1)) as f64) * 78.233).sin() * 43758.5453).fract() as f32 - 0.5;
            let paper = 0.025 * env * (white - prev_white);
            let _ = proc_foley.process_sample(paper);
            max_foley_prob = max_foley_prob.max(proc_foley.telemetry().foley_prob);
        }

        let after_foley_rider_db = proc_foley.telemetry().rider_gain_db;
        assert!(
            max_foley_prob > 0.35,
            "Expected foley detector to recognize paper rustle: max_foley_prob={max_foley_prob}"
        );
        assert!(
            (after_foley_rider_db - locked_rider_db).abs() < 0.8,
            "Vocal rider drifted during non-vocal foley: before={locked_rider_db}, after={after_foley_rider_db}"
        );
        assert!(
            proc_foley.telemetry().max_deesser_gr_db < 0.5,
            "De-esser should not dull non-vocal paper rustling: gr={}",
            proc_foley.telemetry().max_deesser_gr_db
        );
    }
}
