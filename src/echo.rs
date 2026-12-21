//! Tells speakers from headphones by listening, and removes speaker sound from the microphone.
//!
//! Detection takes two steps. First, playback is correlated with the microphone at every delay up
//! to 170 ms, which can pick out speaker sound far quieter than the room and suggests a delay.
//! Then an adaptive filter focused on that delay has to predict each microphone block from the
//! playback before the block arrives. Only if those predictions keep coming true is it called
//! speakers. Music can fool a correlation, but nothing unrelated can be predicted in advance.
//!
//! On headphones, samples pass through bit for bit. On speakers the prediction is subtracted.
//! The filter is a partitioned-block frequency-domain Kalman filter, which slows itself down
//! while the user talks, so it does not learn the voice.

use crate::fft::Radix2Fft;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Listening {
    /// Nothing has played long enough to tell.
    Unknown,
    Headphones,
    Speakers,
}

/// Automatic, or a fixed answer from the user.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    Headphones,
    Speakers,
}

/// Longest speaker-to-microphone path covered, device delays included.
const SPAN_SECONDS: f64 = 0.17;
/// Playback quieter than this carries no evidence.
const ACTIVE_POWER: f32 = 1e-6; // -60 dBFS
const EVIDENCE_SECONDS: f32 = 2.0;
/// Correlation peak that is worth a closer look, in standard deviations.
const PEAK_SUGGESTS: f32 = 7.0;
/// A peak this strong without proof means "not sure", never "headphones".
const PEAK_UNEXPLAINED: f32 = 14.0;
const SUGGEST_AFTER: f32 = 0.4;
/// Prediction score, in standard deviations.
const PROVEN: f32 = 8.0;
const DISPROVEN: f32 = 4.0;
const SPEAKERS_AFTER: f32 = 0.3;
/// Slower than the other way round: absence takes longer to prove than presence.
const HEADPHONES_AFTER: f32 = 8.0;

/// Starting uncertainty while the delay is unknown.
const INITIAL_VARIANCE: f32 = 3e-3;
/// Starting uncertainty at a measured delay; smaller, so that faint paths are not overshot.
/// It fades over later partitions like a room does.
const FOCUSED_VARIANCE: f32 = 6e-4;
const MIN_VARIANCE: f32 = 1e-8;
/// Until speakers are found, stay ready to learn a path at any delay.
const SEARCH_VARIANCE: f32 = 1e-5;
/// Speaker sound quieter than this in the microphone is not worth touching the signal for.
const AUDIBLE_POWER: f32 = 1e-8; // -80 dBFS
const PATH_LOST_AFTER: f32 = 0.3;
const FORGET: f32 = 2e-4;

pub struct EchoCanceller {
    fft: Radix2Fft,
    block: usize,
    bins: usize,
    parts: usize,
    head: usize,
    /// Spectra and filters, `[channel][partition * bins + bin]`, split into re/im.
    x_re: [Vec<f32>; 2],
    x_im: [Vec<f32>; 2],
    w_re: [Vec<f32>; 2],
    w_im: [Vec<f32>; 2],
    var: [Vec<f32>; 2],
    constrain_next: usize,

    /// Whitened cross-spectrum of microphone and playback for each partition of delay.
    cross_re: Vec<f32>,
    cross_im: Vec<f32>,
    /// Whitened playback spectra, same layout as `x_re`.
    white_re: Vec<f32>,
    white_im: Vec<f32>,
    ref_psd: Vec<f32>,
    inspect_next: usize,
    /// Per partition: strongest correlation, its delay, and the typical magnitude.
    peaks: Vec<(f32, usize, f32)>,
    scratch: Vec<f32>,
    delay: usize,
    peak: f32,
    suggested: usize,
    suggest_time: f32,
    mean: f32,
    square: f32,

    ref_prev: [Vec<f32>; 2],
    ref_cur: [Vec<f32>; 2],
    mic: Vec<f32>,
    echo: Vec<f32>,
    pos: usize,
    err_psd: Vec<f32>,
    mic_psd: Vec<f32>,
    buf_re: Vec<f32>,
    buf_im: Vec<f32>,
    denom: Vec<f32>,
    err_re: Vec<f32>,
    err_im: Vec<f32>,

    lo: usize,
    hi: usize,
    block_seconds: f32,
    ref_power: f32,
    echo_power: f32,
    mic_power: f32,
    err_power: f32,
    speaker_time: f32,
    headphone_time: f32,
    lost_time: f32,
    mode: Mode,
    state: Listening,
    mic_short: f32,
    err_short: f32,
    gate: f32,
    gate_target: f32,
}

impl EchoCanceller {
    pub fn new(sample_rate: f64) -> Self {
        let block = ((sample_rate * 0.005_33).round() as usize)
            .next_power_of_two()
            .clamp(64, 2048);
        let n = 2 * block;
        let bins = block + 1;
        let parts = (SPAN_SECONDS * sample_rate / block as f64).ceil() as usize;
        let hz = |f: f64| ((f * n as f64 / sample_rate).round() as usize).clamp(1, block);
        let pair = |len: usize, v: f32| [vec![v; len], vec![v; len]];
        Self {
            fft: Radix2Fft::new(n),
            block,
            bins,
            parts,
            head: 0,
            x_re: pair(parts * bins, 0.0),
            x_im: pair(parts * bins, 0.0),
            w_re: pair(parts * bins, 0.0),
            w_im: pair(parts * bins, 0.0),
            var: pair(parts * bins, INITIAL_VARIANCE),
            constrain_next: 0,
            cross_re: vec![0.0; parts * bins],
            cross_im: vec![0.0; parts * bins],
            white_re: vec![0.0; parts * bins],
            white_im: vec![0.0; parts * bins],
            ref_psd: vec![1e-6; bins],
            inspect_next: 0,
            peaks: vec![(0.0, 0, 0.0); parts],
            scratch: vec![0.0; block],
            delay: 0,
            peak: 0.0,
            suggested: 0,
            suggest_time: 0.0,
            mean: 0.0,
            square: 1.0,
            ref_prev: pair(block, 0.0),
            ref_cur: pair(block, 0.0),
            mic: vec![0.0; block],
            echo: vec![0.0; block],
            pos: 0,
            err_psd: vec![1e-6; bins],
            mic_psd: vec![1e-6; bins],
            buf_re: vec![0.0; n],
            buf_im: vec![0.0; n],
            denom: vec![0.0; bins],
            err_re: vec![0.0; bins],
            err_im: vec![0.0; bins],
            lo: hz(200.0),
            hi: hz(7000.0),
            block_seconds: (block as f64 / sample_rate) as f32,
            ref_power: 0.0,
            echo_power: 0.0,
            mic_power: 0.0,
            err_power: 0.0,
            speaker_time: 0.0,
            headphone_time: 0.0,
            lost_time: 0.0,
            mode: Mode::Auto,
            state: Listening::Unknown,
            mic_short: 0.0,
            err_short: 0.0,
            gate: 0.0,
            gate_target: 0.0,
        }
    }

    /// The manual setting if there is one, otherwise what was detected.
    pub fn listening(&self) -> Listening {
        match self.mode {
            Mode::Auto => self.state,
            Mode::Headphones => Listening::Headphones,
            Mode::Speakers => Listening::Speakers,
        }
    }

    pub fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
    }

    /// How well playback predicts the microphone, in standard deviations.
    pub fn evidence(&self) -> f32 {
        let a = self.block_seconds / EVIDENCE_SECONDS;
        self.mean / (self.square * a * 0.5).sqrt().max(1e-6)
    }

    /// Correlation peak between playback and microphone, in standard deviations.
    pub fn correlation(&self) -> f32 {
        self.peak
    }

    /// Delay from playback to microphone, in samples, valid once speakers are found.
    pub fn delay_samples(&self) -> usize {
        self.delay
    }

    /// Level of the speaker sound found in the microphone, in dBFS.
    pub fn echo_db(&self) -> f32 {
        10.0 * self.echo_power.max(1e-12).log10()
    }

    /// Recent playback level, in dBFS.
    pub fn playback_db(&self) -> f32 {
        10.0 * self.ref_power.max(1e-12).log10()
    }

    /// How much of the microphone's power during playback the subtraction takes away, in dB.
    pub fn removed_db(&self) -> f32 {
        10.0 * (self.mic_power.max(1e-12) / self.err_power.max(1e-12)).log10()
    }

    /// Processes one microphone sample. `left` and `right` are what is being played.
    #[inline]
    pub fn process(&mut self, mic: f32, left: f32, right: f32) -> f32 {
        let mic = if mic.is_finite() { mic.clamp(-8.0, 8.0) } else { 0.0 };
        let i = self.pos;
        self.mic[i] = mic;
        self.ref_cur[0][i] = left;
        self.ref_cur[1][i] = right;
        let out = if self.gate == 0.0 && self.gate_target == 0.0 {
            mic
        } else {
            let t = (i + 1) as f32 / self.block as f32;
            mic - (self.gate + (self.gate_target - self.gate) * t) * self.echo[i]
        };
        self.pos += 1;
        if self.pos == self.block {
            self.pos = 0;
            self.finish_block();
        }
        out
    }

    fn finish_block(&mut self) {
        self.gate = self.gate_target;
        let active = self.ref_power > ACTIVE_POWER;
        let (mut ref_sum, mut mic_sum, mut echo_sum, mut err_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..self.block {
            let e = self.mic[i] - self.echo[i];
            mic_sum += self.mic[i] * self.mic[i];
            echo_sum += self.echo[i] * self.echo[i];
            err_sum += e * e;
            ref_sum += self.ref_cur[0][i].powi(2) + self.ref_cur[1][i].powi(2);
        }
        let scale = 1.0 / self.block as f32;
        // Fast attack, 150 ms release: covers the time sound spends in the air and the drivers.
        self.ref_power = (0.5 * ref_sum * scale)
            .max(self.ref_power * (1.0 - (self.block_seconds / 0.15).min(1.0)));

        if self.mode == Mode::Headphones {
            self.gate_target = 0.0;
            return;
        }
        if active {
            self.analyze();
            self.learn();
            let a = (self.block_seconds / 0.5).min(1.0);
            self.mic_power += a * (mic_sum * scale - self.mic_power);
            self.echo_power += a * (echo_sum * scale - self.echo_power);
            self.err_power += a * (err_sum * scale - self.err_power);
            self.decide();
        }
        // Subtracting must never make things worse. The short average reacts within ~20 ms, for the
        // moment headphones are plugged in and the predicted echo is suddenly not there.
        self.mic_short += 0.2 * (mic_sum - self.mic_short);
        self.err_short += 0.2 * (err_sum - self.err_short);
        // (The filter still has to earn it when speakers are set by hand.)
        let helps = self.err_power < self.mic_power && self.err_short < 1.5 * self.mic_short;
        self.gate_target = if self.listening() == Listening::Speakers && helps { 1.0 } else { 0.0 };
        self.take_playback();
        self.predict();
    }

    /// Splits the block into error and microphone spectra, and updates the correlation.
    fn analyze(&mut self) {
        let (b, n, bins) = (self.block, 2 * self.block, self.bins);
        // Two real transforms in one: error in the real part, microphone in the imaginary part.
        self.buf_re[..b].fill(0.0);
        self.buf_im[..b].fill(0.0);
        for i in 0..b {
            self.buf_re[b + i] = self.mic[i] - self.echo[i];
            self.buf_im[b + i] = self.mic[i];
        }
        self.fft.forward(&mut self.buf_re, &mut self.buf_im);
        let mut score = 0.0;
        for k in 0..bins {
            let m = (n - k) % n;
            let (ar, ai, br, bi) = (self.buf_re[k], self.buf_im[k], self.buf_re[m], self.buf_im[m]);
            let (er, ei) = (0.5 * (ar + br), 0.5 * (ai - bi));
            let (dr, di) = (0.5 * (ai + bi), 0.5 * (br - ar));
            let (ep, dp) = (er * er + ei * ei, dr * dr + di * di);
            if (self.lo..self.hi).contains(&k) {
                // Phase agreement between the prediction and what the microphone then heard.
                // Unrelated sound averages exactly zero, however rough the prediction is.
                let (yr, yi) = (dr - er, di - ei);
                let size = (dp * (yr * yr + yi * yi)).sqrt();
                score += (dr * yr + di * yi) / (size + 1e-12);
            }
            self.err_psd[k] += 0.15 * (ep - self.err_psd[k]);
            self.mic_psd[k] += 0.02 * (dp - self.mic_psd[k]);
            self.denom[k] = self.err_psd[k].max(0.3 * ep) + 1e-9;
            self.err_re[k] = er;
            self.err_im[k] = ei;
            // Whitened, with loud moments limited so a cough or key press cannot dominate.
            let g = if (self.lo..self.hi).contains(&k) {
                1.0 / self.mic_psd[k].max(dp).max(1e-12).sqrt()
            } else {
                0.0
            };
            self.buf_re[k] = dr * g;
            self.buf_im[k] = di * g;
        }
        score /= (self.hi - self.lo) as f32;
        let a = self.block_seconds / EVIDENCE_SECONDS;
        self.mean += a * (score - self.mean);
        self.square += a * (score * score - self.square);
        for p in 0..self.parts {
            let (s, w) = (self.slot(p) * bins, p * bins);
            let (xr, xi) = (&self.white_re[s..s + bins], &self.white_im[s..s + bins]);
            let (dr, di) = (&self.buf_re[..bins], &self.buf_im[..bins]);
            let cr = &mut self.cross_re[w..w + bins];
            let ci = &mut self.cross_im[w..w + bins];
            for k in 0..bins {
                cr[k] += a * (dr[k] * xr[k] + di[k] * xi[k] - cr[k]);
                ci[k] += a * (di[k] * xr[k] - dr[k] * xi[k] - ci[k]);
            }
        }
        for _ in 0..2 {
            self.inspect(self.inspect_next);
            self.inspect_next = (self.inspect_next + 1) % self.parts;
        }
    }

    /// Finds the strongest correlation within one partition of delays.
    fn inspect(&mut self, p: usize) {
        let w = p * self.bins;
        self.unpack_to_time(|s, k| (s.cross_re[w + k], s.cross_im[w + k], 0.0, 0.0));
        let (mut best, mut at) = (0.0f32, 0);
        for i in 0..self.block {
            let v = self.buf_re[i].abs();
            self.scratch[i] = v;
            if v > best {
                (best, at) = (v, i);
            }
        }
        let mid = self.block / 2;
        let typical = *self.scratch.select_nth_unstable_by(mid, f32::total_cmp).1;
        self.peaks[p] = (best, w / self.bins * self.block + at, typical / 0.6745);
    }

    /// Updates the filter from the error of the finished prediction.
    fn learn(&mut self) {
        let bins = self.bins;
        let floor = if self.listening() == Listening::Speakers { MIN_VARIANCE } else { SEARCH_VARIANCE };
        for c in 0..2 {
            for (p, x) in self.var[c].chunks_exact(bins).enumerate() {
                let s = self.slot(p) * bins;
                let (xr, xi) = (&self.x_re[c][s..s + bins], &self.x_im[c][s..s + bins]);
                for k in 0..bins {
                    self.denom[k] += 0.5 * x[k] * (xr[k] * xr[k] + xi[k] * xi[k]);
                }
            }
        }
        for d in &mut self.denom {
            *d = 1.0 / *d;
        }
        for c in 0..2 {
            for p in 0..self.parts {
                let (s, w) = (self.slot(p) * bins, p * bins);
                let (xr, xi) = (&self.x_re[c][s..s + bins], &self.x_im[c][s..s + bins]);
                let wr = &mut self.w_re[c][w..w + bins];
                let wi = &mut self.w_im[c][w..w + bins];
                let var = &mut self.var[c][w..w + bins];
                let (er, ei) = (&self.err_re[..bins], &self.err_im[..bins]);
                let denom = &self.denom[..bins];
                for k in 0..bins {
                    let mu = var[k] * denom[k];
                    wr[k] += mu * (xr[k] * er[k] + xi[k] * ei[k]);
                    wi[k] += mu * (xr[k] * ei[k] - xi[k] * er[k]);
                    let shrink = 1.0 - 0.5 * mu * (xr[k] * xr[k] + xi[k] * xi[k]);
                    var[k] = (var[k] * shrink + FORGET * (wr[k] * wr[k] + wi[k] * wi[k]))
                        .clamp(floor, INITIAL_VARIANCE);
                }
            }
        }
        // Keeping each partition one block long is what makes the filter a true time response.
        // Doing a few per block is enough and keeps the cost flat.
        for _ in 0..4 {
            self.constrain(self.constrain_next);
            self.constrain_next = (self.constrain_next + 1) % self.parts;
        }
    }

    #[inline]
    fn slot(&self, partition: usize) -> usize {
        (self.head + partition) % self.parts
    }

    /// Both channels share one complex transform.
    fn constrain(&mut self, p: usize) {
        let (b, n, bins) = (self.block, 2 * self.block, self.bins);
        let w = p * bins;
        self.unpack_to_time(|s, k| {
            (s.w_re[0][w + k], s.w_im[0][w + k], s.w_re[1][w + k], s.w_im[1][w + k])
        });
        self.buf_re[b..].fill(0.0);
        self.buf_im[b..].fill(0.0);
        self.fft.forward(&mut self.buf_re, &mut self.buf_im);
        for k in 0..bins {
            let m = (n - k) % n;
            let (ar, ai, br, bi) = (self.buf_re[k], self.buf_im[k], self.buf_re[m], self.buf_im[m]);
            self.w_re[0][w + k] = 0.5 * (ar + br);
            self.w_im[0][w + k] = 0.5 * (ai - bi);
            self.w_re[1][w + k] = 0.5 * (ai + bi);
            self.w_im[1][w + k] = 0.5 * (br - ar);
        }
    }

    /// Inverse transform of two half spectra (A, B) into `buf_re` and `buf_im`.
    fn unpack_to_time(&mut self, get: impl Fn(&Self, usize) -> (f32, f32, f32, f32)) {
        let (b, n) = (self.block, 2 * self.block);
        for k in 0..=b {
            let (ar, mut ai, br, mut bi) = get(self, k);
            if k == 0 || k == b {
                (ai, bi) = (0.0, 0.0);
            }
            self.buf_re[k] = ar - bi;
            self.buf_im[k] = ai + br;
            if k > 0 && k < b {
                self.buf_re[n - k] = ar + bi;
                self.buf_im[n - k] = br - ai;
            }
        }
        self.fft.inverse(&mut self.buf_re, &mut self.buf_im);
    }

    /// Takes in the newest block of playback.
    fn take_playback(&mut self) {
        let (b, n, bins) = (self.block, 2 * self.block, self.bins);
        self.buf_re[..b].copy_from_slice(&self.ref_prev[0]);
        self.buf_re[b..].copy_from_slice(&self.ref_cur[0]);
        self.buf_im[..b].copy_from_slice(&self.ref_prev[1]);
        self.buf_im[b..].copy_from_slice(&self.ref_cur[1]);
        self.fft.forward(&mut self.buf_re, &mut self.buf_im);
        for c in 0..2 {
            let (prev, cur) = (&mut self.ref_prev[c], &self.ref_cur[c]);
            prev.copy_from_slice(cur);
        }
        self.head = (self.head + self.parts - 1) % self.parts;
        let s = self.head * bins;
        for k in 0..bins {
            let m = (n - k) % n;
            let (ar, ai, br, bi) = (self.buf_re[k], self.buf_im[k], self.buf_re[m], self.buf_im[m]);
            self.x_re[0][s + k] = 0.5 * (ar + br);
            self.x_im[0][s + k] = 0.5 * (ai - bi);
            self.x_re[1][s + k] = 0.5 * (ai + bi);
            self.x_im[1][s + k] = 0.5 * (br - ar);
            let (r, i) = (self.x_re[0][s + k] + self.x_re[1][s + k], self.x_im[0][s + k] + self.x_im[1][s + k]);
            let p = r * r + i * i;
            if p > self.ref_psd[k] {
                self.ref_psd[k] += 0.05 * (p - self.ref_psd[k]);
            } else {
                self.ref_psd[k] += 0.005 * (p - self.ref_psd[k]);
            }
            let g = 1.0 / self.ref_psd[k].max(0.25 * p).max(1e-9).sqrt();
            self.white_re[s + k] = r * g;
            self.white_im[s + k] = i * g;
        }
    }

    /// Predicts the speaker sound in the next microphone block.
    fn predict(&mut self) {
        let (b, n, bins) = (self.block, 2 * self.block, self.bins);
        self.buf_re[..bins].fill(0.0);
        self.buf_im[..bins].fill(0.0);
        for c in 0..2 {
            for p in 0..self.parts {
                let (s, w) = (self.slot(p) * bins, p * bins);
                let (xr, xi) = (&self.x_re[c][s..s + bins], &self.x_im[c][s..s + bins]);
                let (wr, wi) = (&self.w_re[c][w..w + bins], &self.w_im[c][w..w + bins]);
                let (yr, yi) = (&mut self.buf_re[..bins], &mut self.buf_im[..bins]);
                for k in 0..bins {
                    yr[k] += xr[k] * wr[k] - xi[k] * wi[k];
                    yi[k] += xr[k] * wi[k] + xi[k] * wr[k];
                }
            }
        }
        self.buf_im[0] = 0.0;
        self.buf_im[b] = 0.0;
        for k in 1..b {
            self.buf_re[n - k] = self.buf_re[k];
            self.buf_im[n - k] = -self.buf_im[k];
        }
        self.fft.inverse(&mut self.buf_re, &mut self.buf_im);
        self.echo.copy_from_slice(&self.buf_re[b..]);
    }

    fn decide(&mut self) {
        let dt = self.block_seconds;
        let (mut best, mut at, mut sigma) = (0.0f32, 0, 0.0f32);
        for &(v, lag, typical) in &self.peaks {
            sigma += typical;
            if v > best {
                (best, at) = (v, lag);
            }
        }
        self.peak = best / (sigma / self.parts as f32).max(1e-9);

        // A peak that stays put suggests a path. Focus the filter there.
        let steady = self.peak > PEAK_SUGGESTS && at.abs_diff(self.suggested) <= self.block / 8;
        self.suggest_time = if steady { self.suggest_time + dt } else { 0.0 };
        self.suggested = at;
        let z = self.evidence();
        // Once proven, only move if the path lies outside what the filter is focused on;
        // a room has several strong reflections, and hopping between them would undo learning.
        let new_delay = if z < PROVEN {
            at.abs_diff(self.delay) > self.block / 2
        } else {
            at + self.block < self.delay || at > self.delay + 8 * self.block
        };
        if self.suggest_time > SUGGEST_AFTER && new_delay {
            self.delay = at;
            self.relearn();
        }
        // Playback got louder or quieter, the microphone moved, or the device delay shifted.
        let lost = self.err_short > 1.2 * self.mic_short;
        self.lost_time = if lost { self.lost_time + dt } else { 0.0 };
        if self.lost_time > PATH_LOST_AFTER && self.listening() == Listening::Speakers {
            self.lost_time = 0.0;
            self.relearn();
        }

        let reaches = z > PROVEN && self.echo_power > AUDIBLE_POWER;
        self.speaker_time = if reaches { self.speaker_time + dt } else { 0.0 };
        let absent = z < DISPROVEN && self.peak < PEAK_UNEXPLAINED;
        self.headphone_time = if absent { self.headphone_time + dt } else { 0.0 };
        if self.speaker_time > SPEAKERS_AFTER {
            if self.state == Listening::Headphones {
                // The filter had settled on "nothing there"; let it learn quickly again.
                if self.peak > PEAK_SUGGESTS {
                    self.delay = at;
                }
                self.relearn();
            }
            self.state = Listening::Speakers;
        } else if self.headphone_time > HEADPHONES_AFTER {
            self.state = Listening::Headphones;
        }
    }

    /// Restores uncertainty from the measured delay onwards, where the room can answer.
    fn relearn(&mut self) {
        if self.delay == 0 {
            // Nothing measured yet: any delay is possible.
            self.var.iter_mut().flatten().for_each(|v| *v = INITIAL_VARIANCE);
            return;
        }
        let first = (self.delay / self.block).saturating_sub(1);
        let fade = (-self.block_seconds / 0.03).exp();
        for var in &mut self.var {
            for (p, v) in var.chunks_exact_mut(self.bins).enumerate() {
                let prior = if p < first {
                    MIN_VARIANCE
                } else {
                    FOCUSED_VARIANCE * fade.powi((p as i32 - first as i32 - 2).max(0))
                };
                v.fill(prior);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: usize = 48_000;

    fn noise(seed: u32) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / 8_388_608.0 - 1.0
        }
    }

    /// Speech-like bursts: a buzzing pitch with noise, switched on and off.
    fn talker(seed: u32, pitch: f32, seconds: usize) -> Vec<f32> {
        let mut n = noise(seed);
        let mut lp = 0.0;
        (0..seconds * SR)
            .map(|i| {
                let t = i as f32 / SR as f32;
                let on = (t * 2.3 + seed as f32).sin().max(0.0);
                let f = pitch * (1.0 + 0.1 * (t * 3.1).sin());
                lp += 0.4 * (n() + 2.0 * ((t * f).fract() - 0.5) - lp);
                0.12 * on * lp
            })
            .collect()
    }

    /// Two reflections and a short tail, 45 ms away.
    fn through_room(x: &[f32]) -> Vec<f32> {
        let mut n = noise(77);
        let tail: Vec<f32> = (0..600).map(|i| 0.05 * n() * (-(i as f32) / 200.0).exp()).collect();
        (0..x.len())
            .map(|i| {
                let at = |d: usize| if i >= d { x[i - d] } else { 0.0 };
                let mut y = 0.3 * at(2160) + 0.15 * at(2400);
                for (d, g) in tail.iter().enumerate() {
                    y += g * at(2420 + d);
                }
                y
            })
            .collect()
    }

    fn power(x: impl Iterator<Item = f32>) -> f32 {
        x.map(|v| v * v).sum()
    }

    #[test]
    fn test_headphones_are_recognized_and_untouched() {
        let (me, played) = (talker(1, 120.0, 14), talker(2, 190.0, 14));
        let mut e = EchoCanceller::new(SR as f64);
        for (&m, &p) in me.iter().zip(&played) {
            assert_eq!(e.process(m, p, p).to_bits(), m.to_bits());
            assert_ne!(e.listening(), Listening::Speakers);
        }
        assert_eq!(e.listening(), Listening::Headphones);
    }

    #[test]
    fn test_speakers_are_recognized_and_removed() {
        let (me, played) = (talker(1, 120.0, 14), talker(2, 190.0, 14));
        let echo = through_room(&played);
        let mut e = EchoCanceller::new(SR as f64);
        let left: Vec<f32> = (0..me.len())
            .map(|i| e.process(me[i] + echo[i], played[i], played[i]) - me[i])
            .collect();
        assert_eq!(e.listening(), Listening::Speakers);
        let from = 9 * SR;
        let removed = power(echo[from..].iter().copied()) / power(left[from..].iter().copied());
        assert!(removed > 30.0, "removed only {:.1} dB", 10.0 * removed.log10());
    }

    #[test]
    fn test_manual_setting_wins() {
        let (me, played) = (talker(1, 120.0, 8), talker(2, 190.0, 8));
        let echo = through_room(&played);
        let mut e = EchoCanceller::new(SR as f64);
        e.set_mode(Mode::Headphones);
        for i in 0..me.len() {
            let mic = me[i] + echo[i];
            assert_eq!(e.process(mic, played[i], played[i]).to_bits(), mic.to_bits());
        }
        assert_eq!(e.listening(), Listening::Headphones);
        e.set_mode(Mode::Speakers);
        assert_eq!(e.listening(), Listening::Speakers);
    }

    #[test]
    fn test_silence_gives_no_verdict() {
        let me = talker(1, 120.0, 12);
        let mut e = EchoCanceller::new(SR as f64);
        for &m in &me {
            assert_eq!(e.process(m, 0.0, 0.0).to_bits(), m.to_bits());
        }
        assert_eq!(e.listening(), Listening::Unknown);
    }
}
