//! Broadcast dynamics and tone stages.
//!
//! Design rule: background sound must keep a steady level. Nothing here gates, and no
//! non-speech event may change the gain applied to what follows it.

use crate::biquad::{Biquad, DcBlocker, Lr4Crossover, Oversampler2x};
use crate::spectral::SpectralFrameInfo;

#[inline]
fn fast_log2(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) as i32) - 127;
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let log2_m = 2.885_390_08 * u * (1.0 + u2 * (0.333_333_34 + 0.200_5 * u2));
    (exp as f32) + log2_m
}

#[inline]
fn fast_exp2(p: f32) -> f32 {
    let clamped = p.clamp(-125.0, 125.0);
    let i = clamped.floor() as i32;
    let f = clamped - (i as f32);
    let poly = 1.0
        + f * (0.693_032_1
            + f * (0.241_379_77 + f * (0.052_032_36 + f * 0.013_555_76)));
    let scale = f32::from_bits(((i + 127) as u32) << 23);
    scale * poly
}

#[inline]
pub fn db_to_lin(db: f32) -> f32 {
    fast_exp2(db * 0.166_096_4)
}

#[inline]
pub fn lin_to_db(lin: f32) -> f32 {
    6.020_6 * fast_log2(lin.max(1e-12))
}

#[inline]
pub fn pow_to_db(pow: f32) -> f32 {
    3.010_3 * fast_log2(pow.max(1e-24))
}

#[inline]
pub fn time_coeff(sample_rate: f64, time_ms: f64) -> f32 {
    if time_ms <= 0.0 {
        1.0
    } else {
        (1.0 - (-1.0 / (sample_rate * time_ms * 0.001)).exp()) as f32
    }
}

#[inline]
pub fn soft_knee_gr_db(level_db: f32, threshold_db: f32, ratio: f32, knee_db: f32) -> f32 {
    let over = level_db - threshold_db;
    let slope = 1.0 - 1.0 / ratio.max(1.001);
    if knee_db <= 0.05 {
        return if over > 0.0 { slope * over } else { 0.0 };
    }
    let half_k = 0.5 * knee_db;
    if over <= -half_k {
        0.0
    } else if over >= half_k {
        slope * over
    } else {
        let t = over + half_k;
        slope * (t * t) / (2.0 * knee_db)
    }
}

/// Resting level of non-speech material relative to speech.
const CONTOUR_DB: f32 = -4.5;

/// Ambience contour: a fixed 4.5 dB offset for everything that is not speech, with a fast open,
/// 200 ms hold and 380 ms close. It roughly cancels the compressors' release, so the room tone
/// stays level between words.
#[derive(Clone, Debug)]
pub struct AdaptiveExpander {
    env_pow: f32,
    env_atk: f32,
    env_rel: f32,
    gain_db: f32,
    gain_open_coef: f32,
    gain_close_coef: f32,
    hold_samples: usize,
    hold_counter: usize,
}

impl AdaptiveExpander {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            env_pow: 0.0,
            env_atk: time_coeff(sample_rate, 3.0),
            env_rel: time_coeff(sample_rate, 65.0),
            gain_db: CONTOUR_DB,
            gain_open_coef: time_coeff(sample_rate, 4.0),
            gain_close_coef: time_coeff(sample_rate, 380.0), // Ultra-smooth 380 ms release: zero gating chop
            hold_samples: (sample_rate * 0.200).round() as usize,
            hold_counter: 0,
        }
    }

    pub fn reset(&mut self) {
        self.env_pow = 0.0;
        self.gain_db = CONTOUR_DB;
        self.hold_counter = 0;
    }

    #[inline]
    pub fn process(&mut self, x: f32, info: SpectralFrameInfo) -> f32 {
        let p = x * x;
        let c = if p > self.env_pow {
            self.env_atk
        } else {
            self.env_rel
        };
        self.env_pow += c * (p - self.env_pow);
        if self.env_pow < 1e-24 {
            self.env_pow = 0.0;
        }
        let lvl_db = pow_to_db(self.env_pow);

        // Driven by speech only. Pauses, typing and paper all sit at the same constant offset,
        // so a key press never lifts the room tone with it.
        let thresh_db = (info.noise_floor_db + 4.0).clamp(-64.0, -30.0);
        let target_db = if info.speech_prob > 0.30 && lvl_db >= thresh_db - 6.0 {
            self.hold_counter = self.hold_samples;
            0.0
        } else if self.hold_counter > 0 {
            self.hold_counter -= 1;
            0.0
        } else {
            CONTOUR_DB
        };

        let gc = if target_db > self.gain_db {
            self.gain_open_coef
        } else {
            self.gain_close_coef
        };
        self.gain_db += gc * (target_db - self.gain_db);
        x * db_to_lin(self.gain_db)
    }
}

/// 142 Hz LR4 Split-Band Transient-Aware Plosive Guard.
#[derive(Clone, Debug)]
pub struct PlosiveGuard {
    xover: Lr4Crossover,
    low_fast: f32,
    low_slow: f32,
    high_fast: f32,
    fast_atk: f32,
    fast_rel: f32,
    slow_coef: f32,
    gain_db: f32,
    atk_coef: f32,
    rel_coef: f32,
    max_gr_db: f32,
}

impl PlosiveGuard {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            xover: Lr4Crossover::new(sample_rate, 142.0),
            low_fast: 0.0,
            low_slow: 0.0,
            high_fast: 0.0,
            fast_atk: time_coeff(sample_rate, 1.5),
            fast_rel: time_coeff(sample_rate, 22.0),
            slow_coef: time_coeff(sample_rate, 75.0),
            gain_db: 0.0,
            atk_coef: time_coeff(sample_rate, 0.7),
            rel_coef: time_coeff(sample_rate, 50.0),
            max_gr_db: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.xover.reset();
        self.low_fast = 0.0;
        self.low_slow = 0.0;
        self.high_fast = 0.0;
        self.gain_db = 0.0;
        self.max_gr_db = 0.0;
    }

    #[inline]
    pub fn max_reduction_db(&self) -> f32 {
        self.max_gr_db
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let (low, high) = self.xover.split(x);
        let lp = low * low;
        let hp = high * high;

        let lc = if lp > self.low_fast {
            self.fast_atk
        } else {
            self.fast_rel
        };
        let hc = if hp > self.high_fast {
            self.fast_atk
        } else {
            self.fast_rel
        };
        self.low_fast += lc * (lp - self.low_fast);
        self.low_slow += self.slow_coef * (lp - self.low_slow);
        self.high_fast += hc * (hp - self.high_fast);

        let low_db = pow_to_db(self.low_fast);
        let high_db = pow_to_db(self.high_fast);
        let ratio_db = low_db - high_db;
        let surge_db = (low_db - pow_to_db(self.low_slow)).max(0.0);

        let composite = ratio_db + 0.45 * surge_db;
        let target_db = if low_db > -50.0 && composite > -4.2 {
            let excess = composite - (-4.2);
            (-2.0 * excess).clamp(-14.5, 0.0)
        } else {
            0.0
        };

        let gc = if target_db < self.gain_db {
            self.atk_coef
        } else {
            self.rel_coef
        };
        self.gain_db += gc * (target_db - self.gain_db);
        if -self.gain_db > self.max_gr_db {
            self.max_gr_db = -self.gain_db;
        }

        low * db_to_lin(self.gain_db) + high
    }
}

/// Clean Subtractive Transient Cushion for Non-Vocal Percussive Impacts (Keyboards / Desk Taps).
///
/// Purely subtractive (ZERO artificial 190 Hz bass synthesis that caused loud desk keyboards to boom!).
/// When a sharp <12ms non-vocal impact occurs (keyboard switch hit), gently absorbs both the
/// piercing 3.8 kHz plastic click edge AND the 145 Hz desk thud spike, turning loud desk typing
/// into a smooth, tight, unobtrusive studio tap while leaving human speech 100% untouched.
#[derive(Clone, Debug)]
pub struct FoleyTransientCushion {
    bp_click: Biquad, // Wide 3850 Hz plastic click band
    bp_thud: Biquad,  // 145 Hz hollow desk impact band
    fast_pow: f32,
    slow_pow: f32,
    fast_atk: f32,
    fast_rel: f32,
    slow_atk: f32,
    slow_rel: f32,
    cushion_amt: f32,
    amt_atk: f32,
    amt_rel: f32,
}

impl FoleyTransientCushion {
    pub fn new(sample_rate: f64) -> Self {
        let click_hz = (3850.0_f64).min(sample_rate * 0.38);
        Self {
            bp_click: Biquad::bandpass(sample_rate, click_hz, 0.55),
            bp_thud: Biquad::bandpass(sample_rate, 145.0, 0.85),
            fast_pow: 0.0,
            slow_pow: 1e-8,
            fast_atk: time_coeff(sample_rate, 0.12),
            fast_rel: time_coeff(sample_rate, 6.0),
            slow_atk: time_coeff(sample_rate, 180.0),
            slow_rel: time_coeff(sample_rate, 40.0),
            cushion_amt: 0.0,
            amt_atk: time_coeff(sample_rate, 0.10),
            amt_rel: time_coeff(sample_rate, 22.0),
        }
    }

    pub fn reset(&mut self) {
        self.bp_click.reset();
        self.bp_thud.reset();
        self.fast_pow = 0.0;
        self.slow_pow = 1e-8;
        self.cushion_amt = 0.0;
    }

    #[inline]
    pub fn process(&mut self, x: f32, info: SpectralFrameInfo) -> f32 {
        let click_band = self.bp_click.process(x);
        let thud_band = self.bp_thud.process(x);
        // Detect sharp percussive spikes across either plastic click or desk thump
        let p = click_band * click_band + 0.35 * thud_band * thud_band;

        let fc = if p > self.fast_pow {
            self.fast_atk
        } else {
            self.fast_rel
        };
        let sc = if p > self.slow_pow {
            self.slow_atk
        } else {
            self.slow_rel
        };
        self.fast_pow += fc * (p - self.fast_pow);
        self.slow_pow += sc * (p - self.slow_pow);

        let fast_db = pow_to_db(self.fast_pow);
        let slow_db = pow_to_db(self.slow_pow);
        let spike_db = fast_db - slow_db;

        let non_vocal_weight = (1.0 - (info.speech_prob * 2.2).clamp(0.0, 1.0)).max(0.0);
        let target_amt = if non_vocal_weight > 0.05 && fast_db > -36.0 && spike_db > 5.5 {
            let excess = (spike_db - 5.5) * 0.10;
            (excess * non_vocal_weight).clamp(0.0, 0.72)
        } else {
            0.0
        };

        let ac = if target_amt > self.cushion_amt {
            self.amt_atk
        } else {
            self.amt_rel
        };
        self.cushion_amt += ac * (target_amt - self.cushion_amt);

        // Purely subtractive velvet cushion: tames sharp plastic clack AND booming desk thud simultaneously!
        x - self.cushion_amt * click_band - (0.65 * self.cushion_amt) * thud_band
    }
}

const DEFAULT_TRIM_DB: f32 = 10.0;
const MAX_TRIM_DB: f32 = 15.0;

/// Grounded Studio Console Vocal Trim (Zero-Pumping Auto-Calibration).
///
/// Unlike aggressive vocal riders that crank +23 dB on off-axis mumbles or distant room voices
/// (causing massive room hiss surges), this operates like a real studio engineer setting a
/// clean preamp trim:
/// - Starts at a typical USB condenser trim, so the first word causes little gain change
/// - Adapts only on clear on-mic speech, ignoring distant voices, paper and typing
/// - Loud hits are caught by a separate fast guard that recovers by itself
#[derive(Clone, Debug)]
pub struct VocalRider {
    rms_fast_pow: f32,
    rms_fast_coef: f32,
    speech_lvl_db: f32,
    seeded: bool,
    voiced_samples: usize,
    fast_acquire_samples: usize,
    acq_coef: f32,
    track_up_coef: f32,
    track_down_coef: f32,
    gain_db: f32,
    gain_smooth_up: f32,
    gain_smooth_down: f32,
    guard_db: f32,
    guard_atk: f32,
    guard_rel: f32,
    target_rms_db: f32,
}

impl VocalRider {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            rms_fast_pow: 0.0,
            rms_fast_coef: time_coeff(sample_rate, 35.0),
            speech_lvl_db: -28.0,
            seeded: false,
            voiced_samples: 0,
            fast_acquire_samples: (sample_rate * 0.30).round() as usize,
            acq_coef: time_coeff(sample_rate, 45.0),
            track_up_coef: time_coeff(sample_rate, 600.0),
            track_down_coef: time_coeff(sample_rate, 1800.0), // Slow 1.8s upward glide: zero breathing/pumping
            gain_db: DEFAULT_TRIM_DB,
            gain_smooth_up: time_coeff(sample_rate, 240.0),
            gain_smooth_down: time_coeff(sample_rate, 55.0),
            guard_db: 0.0,
            guard_atk: time_coeff(sample_rate, 0.5),
            guard_rel: time_coeff(sample_rate, 70.0),
            target_rms_db: -20.5,
        }
    }

    pub fn reset(&mut self) {
        self.rms_fast_pow = 0.0;
        self.speech_lvl_db = -28.0;
        self.seeded = false;
        self.voiced_samples = 0;
        self.gain_db = DEFAULT_TRIM_DB;
        self.guard_db = 0.0;
    }

    #[inline]
    pub fn current_gain_db(&self) -> f32 {
        self.gain_db
    }

    #[inline]
    pub fn process(&mut self, x: f32, info: SpectralFrameInfo) -> f32 {
        self.rms_fast_pow += self.rms_fast_coef * (x * x - self.rms_fast_pow);
        let st_db = pow_to_db(self.rms_fast_pow);

        // Require direct on-mic speech well above room noise (`noise_floor + 12 dB`),
        // so distant voices across the room (-43 dBFS) never pull gain up!
        let min_direct_speech_db = (info.noise_floor_db + 12.0).max(-44.0);
        if info.speech_prob > 0.60 && st_db > min_direct_speech_db && st_db < -3.0 {
            if !self.seeded {
                self.speech_lvl_db = st_db.clamp(-34.0, -8.0);
                self.seeded = true;
                self.gain_db = (self.target_rms_db - self.speech_lvl_db).clamp(-12.0, MAX_TRIM_DB);
            } else if self.voiced_samples < self.fast_acquire_samples {
                self.voiced_samples += 1;
                self.speech_lvl_db += self.acq_coef * (st_db - self.speech_lvl_db);
            } else {
                let c = if st_db > self.speech_lvl_db {
                    self.track_up_coef
                } else {
                    self.track_down_coef
                };
                self.speech_lvl_db += c * (st_db - self.speech_lvl_db);
            }
        }

        let desired_gain_db = if self.seeded {
            (self.target_rms_db - self.speech_lvl_db).clamp(-12.0, MAX_TRIM_DB)
        } else {
            DEFAULT_TRIM_DB
        };
        let sc = if desired_gain_db <= self.gain_db {
            self.gain_smooth_down
        } else if info.speech_prob > 0.55 {
            self.gain_smooth_up
        } else {
            0.0
        };
        self.gain_db += sc * (desired_gain_db - self.gain_db);

        // Peak guard is a separate, self-recovering gain. It must never touch the trim itself:
        // a desk hit would otherwise leave the whole channel turned down until the next word.
        let over_db = (lin_to_db(x.abs()) + self.gain_db + 2.5).max(0.0);
        let gc = if over_db > self.guard_db {
            self.guard_atk
        } else {
            self.guard_rel
        };
        self.guard_db += gc * (over_db - self.guard_db);

        x * db_to_lin(self.gain_db - self.guard_db)
    }
}

/// Automatic Proximity Balance & Desk Anti-Mud Sculptor (320 Hz Desk Cut & 3.5 kHz Electret Glare Tamer).
#[derive(Clone, Debug)]
pub struct AdaptiveToneEngine {
    sample_rate: f64,
    bp_chest: Biquad, // 125 Hz
    bp_mud: Biquad,   // 320 Hz
    bp_mid: Biquad,   // 1000 Hz
    bp_glare: Biquad, // 3600 Hz

    chest_pow: f32,
    mid_pow: f32,
    slow_tone_coef: f32,
    mud_pow: f32,
    mid_fast_pow: f32,
    glare_pow: f32,
    fast_atk: f32,
    fast_rel: f32,

    eq_chest: Biquad,
    eq_mud: Biquad,
    eq_box: Biquad,
    eq_glare: Biquad,
    chest_gain_db: f32,
    mud_gain_db: f32,
    glare_gain_db: f32,
    applied_chest_db: f32,
    applied_mud_db: f32,
    applied_glare_db: f32,
    update_counter: u32,
}

impl AdaptiveToneEngine {
    pub fn new(sample_rate: f64) -> Self {
        let mut s = Self {
            sample_rate,
            bp_chest: Biquad::bandpass(sample_rate, 125.0, 1.20),
            bp_mud: Biquad::bandpass(sample_rate, 320.0, 1.10),
            bp_mid: Biquad::bandpass(sample_rate, 1000.0, 0.72),
            bp_glare: Biquad::bandpass(sample_rate, 3600.0, 1.40),
            chest_pow: 1.2e-5,
            mid_pow: 2.8e-5,
            slow_tone_coef: time_coeff(sample_rate, 750.0),
            mud_pow: 0.0,
            mid_fast_pow: 0.0,
            glare_pow: 0.0,
            fast_atk: time_coeff(sample_rate, 3.0),
            fast_rel: time_coeff(sample_rate, 60.0),
            eq_chest: Biquad::low_shelf(sample_rate, 128.0, 0.72, 3.0),
            eq_mud: Biquad::peaking(sample_rate, 325.0, 1.00, -3.6),
            eq_box: Biquad::peaking(sample_rate, 540.0, 1.30, -1.4),
            eq_glare: Biquad::peaking(sample_rate, 3550.0, 1.35, -1.2),
            chest_gain_db: 3.0,
            mud_gain_db: -3.6,
            glare_gain_db: -1.2,
            applied_chest_db: f32::NAN,
            applied_mud_db: f32::NAN,
            applied_glare_db: f32::NAN,
            update_counter: 0,
        };
        s.refresh_filters();
        s
    }

    pub fn reset(&mut self) {
        self.bp_chest.reset();
        self.bp_mud.reset();
        self.bp_mid.reset();
        self.bp_glare.reset();
        self.eq_chest.reset();
        self.eq_mud.reset();
        self.eq_box.reset();
        self.eq_glare.reset();
        self.chest_pow = 1.2e-5;
        self.mid_pow = 2.8e-5;
        self.mud_pow = 0.0;
        self.mid_fast_pow = 0.0;
        self.glare_pow = 0.0;
        self.chest_gain_db = 3.0;
        self.mud_gain_db = -3.6;
        self.glare_gain_db = -1.2;
        self.applied_chest_db = f32::NAN;
        self.applied_mud_db = f32::NAN;
        self.applied_glare_db = f32::NAN;
        self.update_counter = 0;
        self.refresh_filters();
    }

    #[inline]
    fn refresh_filters(&mut self) {
        if (self.chest_gain_db - self.applied_chest_db).abs().is_nan()
            || (self.chest_gain_db - self.applied_chest_db).abs() >= 0.03
        {
            self.eq_chest
                .set_low_shelf(self.sample_rate, 128.0, 0.72, self.chest_gain_db as f64);
            self.applied_chest_db = self.chest_gain_db;
        }
        if (self.mud_gain_db - self.applied_mud_db).abs().is_nan()
            || (self.mud_gain_db - self.applied_mud_db).abs() >= 0.03
        {
            self.eq_mud
                .set_peaking(self.sample_rate, 325.0, 1.00, self.mud_gain_db as f64);
            self.applied_mud_db = self.mud_gain_db;
        }
        if (self.glare_gain_db - self.applied_glare_db).abs().is_nan()
            || (self.glare_gain_db - self.applied_glare_db).abs() >= 0.03
        {
            self.eq_glare
                .set_peaking(self.sample_rate, 3550.0, 1.35, self.glare_gain_db as f64);
            self.applied_glare_db = self.glare_gain_db;
        }
    }

    #[inline]
    pub fn chest_boost_db(&self) -> f32 {
        self.chest_gain_db
    }

    #[inline]
    pub fn process(&mut self, x: f32, info: SpectralFrameInfo) -> f32 {
        let c_sig = self.bp_chest.process(x);
        let m_sig = self.bp_mud.process(x);
        let mid_sig = self.bp_mid.process(x);
        let g_sig = self.bp_glare.process(x);

        let cp = c_sig * c_sig;
        let mp = m_sig * m_sig;
        let midp = mid_sig * mid_sig;
        let gp = g_sig * g_sig;

        let mc = if mp > self.mud_pow {
            self.fast_atk
        } else {
            self.fast_rel
        };
        let midc = if midp > self.mid_fast_pow {
            self.fast_atk
        } else {
            self.fast_rel
        };
        let gc = if gp > self.glare_pow {
            self.fast_atk
        } else {
            self.fast_rel
        };
        self.mud_pow += mc * (mp - self.mud_pow);
        self.mid_fast_pow += midc * (midp - self.mid_fast_pow);
        self.glare_pow += gc * (gp - self.glare_pow);

        if info.speech_prob > 0.65 && midp > 1e-6 && gp < midp * 0.45 {
            self.chest_pow += self.slow_tone_coef * (cp - self.chest_pow);
            self.mid_pow += self.slow_tone_coef * (midp - self.mid_pow);
        }

        self.update_counter = (self.update_counter + 1) & 31;
        if self.update_counter == 0 {
            let chest_vs_mid_db = pow_to_db(self.chest_pow) - pow_to_db(self.mid_pow);
            let target_chest = (0.2 - chest_vs_mid_db) * 0.70;
            let clamped_chest = target_chest.clamp(-3.5, 4.2);
            self.chest_gain_db += 0.06 * (clamped_chest - self.chest_gain_db);

            let mud_db = pow_to_db(self.mud_pow);
            let mid_f_db = pow_to_db(self.mid_fast_pow);
            let mud_excess = (mud_db - (mid_f_db - 2.0)).max(0.0);
            let target_mud = if mud_db > -46.0 {
                (-3.5 - 0.55 * mud_excess).clamp(-6.8, -3.2)
            } else {
                -3.5
            };
            self.mud_gain_db += 0.20 * (target_mud - self.mud_gain_db);

            // Smooth out 3.55 kHz USB electret glare (-1.2 dB base, dipping to -3.8 dB on harsh consonants)
            let glare_db = pow_to_db(self.glare_pow);
            let glare_excess = (glare_db - (mid_f_db - 6.0)).max(0.0);
            let target_glare = if glare_db > -48.0 {
                (-1.2 - 0.45 * glare_excess).clamp(-3.8, -1.2)
            } else {
                -1.2
            };
            self.glare_gain_db += 0.25 * (target_glare - self.glare_gain_db);

            self.refresh_filters();
        }

        let y1 = self.eq_chest.process(x);
        let y2 = self.eq_mud.process(y1);
        let y3 = self.eq_box.process(y2);
        self.eq_glare.process(y3)
    }
}

/// Ultra-Clean UA Class-A Preamp (2x Oversampled, ~0.4% pure 2nd-harmonic transformer sheen, zero grit).
#[derive(Clone, Debug)]
pub struct UnisonPreamp {
    pre_deemph: Biquad,
    post_emph: Biquad,
    oversampler: Oversampler2x,
    sat_dc_block: DcBlocker,
}

impl UnisonPreamp {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            pre_deemph: Biquad::high_shelf(sample_rate, 3000.0, 0.707, -3.5),
            post_emph: Biquad::high_shelf(sample_rate, 3000.0, 0.707, 3.5),
            oversampler: Oversampler2x::new(),
            sat_dc_block: DcBlocker::new(sample_rate, 18.0),
        }
    }

    pub fn reset(&mut self) {
        self.pre_deemph.reset();
        self.post_emph.reset();
        self.oversampler.reset();
        self.sat_dc_block.reset();
    }

    /// Subtle, clean Class-A triode/transformer linearity (~0.4% 2nd harmonic, zero audible distortion).
    #[inline]
    fn saturate_class_a_clean(v: f32) -> f32 {
        let drive = 0.82f32;
        let x = (v * drive).clamp(-3.0, 3.0);
        let x2 = x * x;
        let asym = x + 0.045 * x2 / (1.0 + x2);
        let soft = asym / (1.0 + 0.08 * asym * asym).sqrt();
        soft / drive
    }

    #[inline]
    pub fn process(&mut self, x: f32, _chest_boost_db: f32) -> f32 {
        let pre = self.pre_deemph.process(x);
        let (u0, u1) = self.oversampler.upsample(pre);
        let s0 = Self::saturate_class_a_clean(u0);
        let s1 = Self::saturate_class_a_clean(u1);
        let dn = self.oversampler.downsample(s0, s1);
        let clean_dc = self.sat_dc_block.process(dn);
        self.post_emph.process(clean_dc)
    }
}

/// Transparent Studio 1176LN Peak Tamer (only kisses loud peaks by 1-3 dB, preserving open vocal dynamics).
#[derive(Clone, Debug)]
pub struct Fet1176Compressor {
    sc_hpf: Biquad,
    env_db: f32,
    atk_coef: f32,
    rel_coef: f32,
    threshold_db: f32,
    ratio: f32,
    knee_db: f32,
    makeup_lin: f32,
    last_gr_db: f32,
}

impl Fet1176Compressor {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            sc_hpf: Biquad::highpass(sample_rate, 145.0, 0.707),
            env_db: 0.0,
            atk_coef: time_coeff(sample_rate, 1.4), // Lets crisp natural vocal consonant transient breathe
            rel_coef: time_coeff(sample_rate, 58.0),
            threshold_db: -14.0,
            ratio: 3.5,
            knee_db: 5.0,
            makeup_lin: db_to_lin(1.0),
            last_gr_db: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.sc_hpf.reset();
        self.env_db = 0.0;
        self.last_gr_db = 0.0;
    }

    #[inline]
    pub fn gain_reduction_db(&self) -> f32 {
        self.last_gr_db
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let sc = self.sc_hpf.process(x).abs();
        let sc_db = lin_to_db(sc);
        let raw_gr = soft_knee_gr_db(sc_db, self.threshold_db, self.ratio, self.knee_db);

        let c = if raw_gr > self.env_db {
            self.atk_coef
        } else {
            self.rel_coef
        };
        self.env_db += c * (raw_gr - self.env_db);
        self.last_gr_db = self.env_db;

        x * db_to_lin(-self.env_db) * self.makeup_lin
    }
}

/// Velvet Teletronix LA-2A Optical Leveler (gentle 2.2:1 optical cushion, +8.5 dB clean output gain).
#[derive(Clone, Debug)]
pub struct OptoLa2aLeveler {
    sc_hpf: Biquad,
    fast_gr_db: f32,
    slow_gr_db: f32,
    atk_coef: f32,
    rel_fast_coef: f32,
    rel_slow_coef: f32,
    threshold_db: f32,
    ratio: f32,
    knee_db: f32,
    makeup_lin: f32,
    last_gr_db: f32,
}

impl OptoLa2aLeveler {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            sc_hpf: Biquad::highpass(sample_rate, 130.0, 0.707),
            fast_gr_db: 0.0,
            slow_gr_db: 0.0,
            atk_coef: time_coeff(sample_rate, 14.0),
            rel_fast_coef: time_coeff(sample_rate, 75.0),
            rel_slow_coef: time_coeff(sample_rate, 480.0),
            threshold_db: -25.0,
            ratio: 2.2,
            knee_db: 9.0,
            makeup_lin: db_to_lin(8.5),
            last_gr_db: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.sc_hpf.reset();
        self.fast_gr_db = 0.0;
        self.slow_gr_db = 0.0;
        self.last_gr_db = 0.0;
    }

    #[inline]
    pub fn gain_reduction_db(&self) -> f32 {
        self.last_gr_db
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let sc = self.sc_hpf.process(x).abs();
        let sc_db = lin_to_db(sc);
        let raw_gr = soft_knee_gr_db(sc_db, self.threshold_db, self.ratio, self.knee_db);

        let cf = if raw_gr > self.fast_gr_db {
            self.atk_coef
        } else {
            self.rel_fast_coef
        };
        let cs = if raw_gr > self.slow_gr_db {
            self.atk_coef * 0.45
        } else {
            self.rel_slow_coef
        };
        self.fast_gr_db += cf * (raw_gr - self.fast_gr_db);
        self.slow_gr_db += cs * (raw_gr - self.slow_gr_db);

        let gr_db = 0.65 * self.fast_gr_db + 0.35 * self.slow_gr_db;
        self.last_gr_db = gr_db;

        x * db_to_lin(-gr_db) * self.makeup_lin
    }
}

/// Expensive Large-Diaphragm Studio Condenser Voicing (U87 / C800G + Pultec EQP-1A):
/// - Subtle -1.4 dB @ 1.22 kHz small-capsule honk cleanup
/// - Broad +3.2 dB @ 2.6 kHz vocal articulation
/// - Wide +5 dB @ 9 kHz Pultec condenser air shelf
/// - Smooth 18.8 kHz transformer ultrasonic filter
#[derive(Clone, Debug)]
pub struct StudioSculptEq {
    honk_cut: Biquad,
    articulation_lift: Biquad,
    air_shelf: Biquad,
    ultrasonic_lp: Biquad,
}

impl StudioSculptEq {
    pub fn new(sample_rate: f64) -> Self {
        let lp_hz = (18800.0_f64).min(sample_rate * 0.46);
        let air_hz = (9000.0_f64).min(sample_rate * 0.39);
        Self {
            honk_cut: Biquad::peaking(sample_rate, 1220.0, 1.70, -1.4),
            articulation_lift: Biquad::peaking(sample_rate, 2600.0, 0.70, 3.2),
            air_shelf: Biquad::high_shelf(sample_rate, air_hz, 0.58, 5.0),
            ultrasonic_lp: Biquad::lowpass(sample_rate, lp_hz, 0.707),
        }
    }

    pub fn reset(&mut self) {
        self.honk_cut.reset();
        self.articulation_lift.reset();
        self.air_shelf.reset();
        self.ultrasonic_lp.reset();
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y1 = self.honk_cut.process(x);
        let y2 = self.articulation_lift.process(y1);
        let y3 = self.air_shelf.process(y2);
        self.ultrasonic_lp.process(y3)
    }
}

/// Speech-Gated Relative 4.8 kHz LR4 Split-Band De-Esser.
#[derive(Clone, Debug)]
pub struct SplitBandDeEsser {
    xover: Lr4Crossover,
    sib_focus_bp: Biquad,
    sib_env: f32,
    body_env: f32,
    env_atk: f32,
    env_rel: f32,
    gain_db: f32,
    atk_coef: f32,
    rel_coef: f32,
    max_gr_db: f32,
}

impl SplitBandDeEsser {
    pub fn new(sample_rate: f64) -> Self {
        let xover_hz = (4800.0_f64).min(sample_rate * 0.36);
        let focus_hz = (6500.0_f64).min(sample_rate * 0.40);
        Self {
            xover: Lr4Crossover::new(sample_rate, xover_hz),
            sib_focus_bp: Biquad::bandpass(sample_rate, focus_hz, 0.90),
            sib_env: 0.0,
            body_env: 0.0,
            env_atk: time_coeff(sample_rate, 0.8),
            env_rel: time_coeff(sample_rate, 18.0),
            gain_db: 0.0,
            atk_coef: time_coeff(sample_rate, 0.55),
            rel_coef: time_coeff(sample_rate, 30.0),
            max_gr_db: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.xover.reset();
        self.sib_focus_bp.reset();
        self.sib_env = 0.0;
        self.body_env = 0.0;
        self.gain_db = 0.0;
        self.max_gr_db = 0.0;
    }

    #[inline]
    pub fn max_reduction_db(&self) -> f32 {
        self.max_gr_db
    }

    #[inline]
    pub fn process(&mut self, x: f32, info: SpectralFrameInfo) -> f32 {
        let (body, high) = self.xover.split(x);
        let sib_det = self.sib_focus_bp.process(high);

        let sp = sib_det * sib_det;
        let bp = body * body;

        let sc = if sp > self.sib_env {
            self.env_atk
        } else {
            self.env_rel
        };
        let bc = if bp > self.body_env {
            self.env_atk
        } else {
            self.env_rel
        };
        self.sib_env += sc * (sp - self.sib_env);
        self.body_env += bc * (bp - self.body_env);

        let sib_db = pow_to_db(self.sib_env);
        let body_db = pow_to_db(self.body_env);
        let rel_db = sib_db - body_db;

        let speech_gate = ((info.speech_prob - 0.16) / 0.34).clamp(0.0, 1.0);
        let target_db = if speech_gate > 0.01 && sib_db > -44.0 && rel_db > -3.5 {
            let excess = rel_db - (-3.5);
            (-0.65 * excess * speech_gate).clamp(-7.5, 0.0)
        } else {
            0.0
        };

        let gc = if target_db < self.gain_db {
            self.atk_coef
        } else {
            self.rel_coef
        };
        self.gain_db += gc * (target_db - self.gain_db);
        if -self.gain_db > self.max_gr_db {
            self.max_gr_db = -self.gain_db;
        }

        body + high * db_to_lin(self.gain_db)
    }
}

/// Sample-Accurate 1.5 ms O(1) Lookahead Broadcast Brickwall Limiter (-1.2 dBFS ceiling).
#[derive(Clone, Debug)]
pub struct LookaheadLimiter {
    delay_buf: Vec<f32>,
    gain_req_buf: Vec<f32>,
    pos: usize,
    lookahead: usize,
    ceiling: f32,
    current_gain: f32,
    cached_min_req: f32,
    release_coef: f32,
}

impl LookaheadLimiter {
    pub fn new(sample_rate: f64, ceiling_db: f32) -> Self {
        let lookahead = ((sample_rate * 0.0015).round() as usize).max(8);
        Self {
            delay_buf: vec![0.0; lookahead],
            gain_req_buf: vec![1.0; lookahead],
            pos: 0,
            lookahead,
            ceiling: db_to_lin(ceiling_db),
            current_gain: 1.0,
            cached_min_req: 1.0,
            release_coef: time_coeff(sample_rate, 55.0),
        }
    }

    pub fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.gain_req_buf.fill(1.0);
        self.pos = 0;
        self.current_gain = 1.0;
        self.cached_min_req = 1.0;
    }

    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.lookahead
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let peak = x.abs() * 1.015;
        let req_gain = if peak > self.ceiling {
            self.ceiling / peak
        } else {
            1.0
        };

        let delayed_x = self.delay_buf[self.pos];
        let evicted_req = self.gain_req_buf[self.pos];
        self.delay_buf[self.pos] = x;
        self.gain_req_buf[self.pos] = req_gain;
        self.pos += 1;
        if self.pos >= self.lookahead {
            self.pos = 0;
        }

        let min_req = if req_gain <= self.cached_min_req {
            self.cached_min_req = req_gain;
            req_gain
        } else if evicted_req <= self.cached_min_req && self.cached_min_req < 1.0 {
            let mut m = 1.0f32;
            for &g in &self.gain_req_buf {
                if g < m {
                    m = g;
                }
            }
            self.cached_min_req = m;
            m
        } else {
            self.cached_min_req
        };

        if min_req < self.current_gain {
            let step = (self.current_gain - min_req) / (self.lookahead as f32);
            self.current_gain = (self.current_gain - step * 1.6).max(min_req);
        } else {
            self.current_gain += self.release_coef * (min_req - self.current_gain);
        }

        let out_abs = delayed_x.abs();
        if out_abs * self.current_gain > self.ceiling {
            self.current_gain = self.ceiling / out_abs;
        }

        (delayed_x * self.current_gain).clamp(-self.ceiling, self.ceiling)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fast_db_lin_accuracy() {
        for i in -96..=24 {
            let db = i as f32 * 0.75;
            let exact = 10.0_f32.powf(db * 0.05);
            let fast = db_to_lin(db);
            let rel_err = ((fast - exact) / exact).abs();
            assert!(rel_err < 1e-4, "db_to_lin error at {db} dB: {fast} vs {exact}");

            let back_db = lin_to_db(exact);
            assert!(
                (back_db - db).abs() < 0.002,
                "lin_to_db error at {db} dB: {back_db}"
            );
        }
    }

    /// A loud desk hit must not leave the channel turned down afterwards.
    #[test]
    fn test_rider_recovers_after_desk_hit() {
        let mut rider = VocalRider::new(48000.0);
        let quiet = SpectralFrameInfo {
            speech_prob: 0.0,
            foley_prob: 0.0,
            noise_floor_db: -50.0,
        };
        let before = rider.process(0.001, quiet);
        for _ in 0..480 {
            rider.process(1.0, quiet);
        }
        assert!(rider.process(0.001, quiet) < before * 0.5);
        for _ in 0..24000 {
            rider.process(0.001, quiet);
        }
        let after = rider.process(0.001, quiet);
        assert!((after / before - 1.0).abs() < 0.02, "{before} vs {after}");
    }
}
