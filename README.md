# audio-rs (`apollo-voice`)

**Turn a USB condenser microphone into a zero-knob studio broadcast vocal chain.**

`apollo-voice` is a pure-Rust, zero-dependency real-time DSP plugin (LADSPA 1.1 for PipeWire and Linux DAWs) and deterministic offline CLI processor. It takes an everyday USB desk microphone—originally calibrated on a **HyperX SoloCast** in an untreated room—and delivers the warm chest authority, velvet background silence, and effortless dynamic consistency of a studio broadcast chain (Neve-style preamp warmth, serial `1176` FET + `LA-2A` optical leveling, Pultec air, and split-band de-essing) **with zero knobs to tweak**.

Pass your live voice through PipeWire or run pre-recorded files through the CLI: the causal streaming engine is **100% deterministic and buffer-size invariant**, producing bit-for-bit identical floating-point output every time.

![Apollo Studio Broadcast Vocal Pipeline](docs/signal-chain.svg)

---

## Why Static EQ and Simple Noise Gates Fail on USB Microphones

Putting a static bass boost, treble boost, and compressor on a desk USB mic usually makes things *worse*:

1. **Compression magnifies room & capsule hiss**: Adding `+18 dB` of broadcast compression turns a `-58 dBFS` room/capsule noise floor into audible `-40 dBFS` background static—and makes a simple noise gate audibly pump hiss behind every word and magnify inhale breaths into loud gasps.
2. **Desk reflections masquerade as "warmth"**: An untreated desk creates a `+6 to +9 dB` boxy resonance around `280–350 Hz` while small electret capsules roll off true male chest fundamentals (`110–160 Hz`). Boosting broad "bass" just makes the mic muddy.
3. **Mic distance changes constantly**: Leaning in 3 inches causes massive proximity bass boom; leaning back 14 inches thins out your voice and drops level by `12+ dB`.
4. **Electret sibilance bite**: Small USB condenser capsules dip around `2.5–3.5 kHz` (making vowels sound recessed) yet spike `+12 dB` at `4.5–8.5 kHz` on `S`, `SH`, `CH`, and `T` consonants. Static high-frequency EQ makes sibilants piercing.
5. **Plosive air blasts**: Without a large broadcast windscreen, `"P"` and `"B"` transients slam `100%` of signal energy below `140 Hz`, overloading downstream compressors.

`apollo-voice` solves each of these **adaptively in real time**, doing the right thing automatically whether you whisper at `-47 LUFS`, project like a live announcer at `-14 LUFS`, lean right onto the capsule, shuffle papers on your desk, type on a mechanical keyboard, or process a pre-recorded `.wav` / `.mp3` track.

---

## Designed to Replace Discord "Voice Isolation" (Krisp) Completely

Neural "voice isolation" filters (Discord Krisp, RNNoise) treat every non-vocal sound as garbage and run at narrow VoIP bandwidth—deleting natural studio foley (turning script pages, rustling paper) while chewing up high-end vocal air into watery artifacts.

`apollo-voice` separates **stationary noise** from **intentional studio foley** so you can turn **every Discord audio filter OFF** (`Noise Suppression: None`, `AGC: Off`, `Input Sensitivity: -80 dB`):

- **Fan whir, AC rumble & USB static hiss** → stripped down to **`-66 to -70 dBFS` velvet-black silence**.
- **Rustling papers & turning pages** → recognized by the STFT spectral-flux foley detector (`foley_prob`) while harmonic-pitch tracking keeps the vocal de-esser wide open (`0.0 dB` cut), letting paper foley breathe through the **2x-oversampled Class-A triode preamp and `10.8 kHz` Pultec air shelf** like a real studio condenser mic.
- **Mechanical keyboards ("Clack-to-Thock" Analog Cushion)** → sub-`80 Hz` hollow desk thumps are cut `-16 dB`, the Vocal Rider locks its gain so typing pauses never boost keyboard volume, and a phase-exact `3.85 kHz` percussive transient absorber shaves **`-12 dB` off brittle plastic keycap clacks** while reinforcing warm `190 Hz` switch body—turning harsh desk clatter into subtle, non-fatiguing studio **"thock"** underneath your voice.

---

## Quick Start

Requires Linux with Rust (`cargo`) and PipeWire (for live virtual microphone mode). **Zero external Rust crates** are downloaded—the entire FFT, WOLA denoiser, oversampler, dynamics engine, LADSPA C ABI, and WAV codec compile in ~3 seconds from stdlib alone.

### 1. Build & Activate Live PipeWire Virtual Microphone

```bash
git clone https://github.com/imabee101/audio-rs.git
cd audio-rs
cargo build --release
./target/release/apollo-voice install-pipewire
```

`install-pipewire` automatically detects your connected USB/ALSA hardware microphone (or accepts an explicit PipeWire node name), installs `libapollo_voice.so` into `~/.local/lib/ladspa/`, registers a user systemd service (`apollo-voice.service`), and exposes **`Apollo Studio Broadcast Mic (HyperX)`** (`effect_output.apollo_broadcast`) to Discord, OBS, Zoom, Chrome/Brave, and any desktop app.

- **Algorithmic Latency**: `12.15 ms` (`583` samples @ `48 kHz`)
- **Active CPU Load**: `~1.8%` of a single core (`~55x` faster than real-time)
- **Idle CPU Load**: `0.0%` (`node.passive = true` suspends processing whenever no app is recording)

To install the CLI binary onto your `$PATH` or remove the virtual mic later:

```bash
cp target/release/apollo-voice ~/.local/bin/
apollo-voice status              # inspect active PipeWire sources & filter chain
apollo-voice uninstall-pipewire  # cleanly remove virtual mic service & config
```

### 2. Process Pre-Recorded Audio Files (100% Deterministic)

Pass any `.wav` (8/16/24/32-bit PCM or 32/64-bit IEEE float) or `.mp3`, `.flac`, `.m4a`, `.ogg`, `.opus` (via `ffmpeg`) through the exact same DSP engine. Latency is automatically sample-compensated so output files have **exact sample alignment and identical length** to the input:

```bash
apollo-voice raw_recording.wav studio_master.wav
```

Example output on a raw HyperX SoloCast desk recording:

```text
Apollo Studio Broadcast Chain — Offline Render Complete
  Input       : raw_recording.wav (14.95s, 48000 Hz, 2 ch)
  Output      : studio_master.wav (2 ch, Pcm24)
  Input Meter : -35.40 LUFS | Active RMS -32.19 dBFS | Peak -15.60 dBFS | Floor -59.95 dBFS
  Studio Out  : -17.55 LUFS | Active RMS -14.69 dBFS | Peak  -1.20 dBFS | Floor -51.73 dBFS
  Auto Chain  : Rider +14.4 dB | Chest +4.2 dB | Plosive -15.5 dB | De-Ess -7.9 dB
  Performance : 55.1x real-time (DSP 271.21 ms, Total 306.64 ms) | Deterministic ID f11ab81f4ac79d03
```

Additional CLI tools:

```bash
apollo-voice process input.mp3 output.wav --pcm24   # --pcm16 | --pcm24 | --float32 | --mono
apollo-voice analyze output.wav                     # ITU-R BS.1770-4 gated LUFS, RMS, peak & floor
apollo-voice benchmark                              # 30s throughput + chunk-invariance hash test
```

---

## Automatic Adaptation Across Real-World Scenarios

Without changing a single setting, `apollo-voice` adapts to dramatically different recordings:

| Input Scenario | Input Loudness | Automatic Chain Response | Studio Output |
| :--- | :--- | :--- | :--- |
| **Normal USB Mic on Desk** *(48 kHz)* | `-35.40 LUFS` (`-15.6 dBFS` pk) | Rider `+14.4 dB`, Chest `+4.2 dB`, Plosive `-15.5 dB`, De-Ess `-7.9 dB` | **`-17.55 LUFS`** (`-1.20 dBFS` pk) |
| **Distant / Quiet Talker** *(48 kHz)* | `-47.27 LUFS` (`-27.6 dBFS` pk) | Rider `+23.5 dB`, Chest `+4.5 dB`, Noise Floor held at `-60 dBFS` | **`-18.80 LUFS`** (`-1.20 dBFS` pk) |
| **Already-Hot Master** *(44.1 kHz, 0 dBFS)* | `-16.25 LUFS` (`0.00 dBFS` pk) | Rider **`-3.8 dB` pullback**, Floor *reduced* `-6.1 dB`, zero clipping | **`-17.21 LUFS`** (`-1.20 dBFS` pk) |
| **Close-Talked Boomy Mic** *(+11 dB @ 120 Hz)* | `-17.97 LUFS` (`-0.74 dBFS` pk) | Proximity balancer pulls Chest from `+4.2 dB` down to **`-0.1 dB`** | **`-17.56 LUFS`** (`-1.20 dBFS` pk) |

---

## Inside the Zero-Knob DSP Engine

Every stage runs in strict streaming causal order (`src/dsp.rs`) using `f64`-state biquads (zero low-frequency quantization noise or denormal stalls) and zero heap allocations on the audio thread:

1. **Subsonic Guard & 175 Hz Broadcast Phase Rotator (`src/biquad.rs`)**: `16 Hz` DC blocker + 4th-order Butterworth high-pass at `78 Hz` (`24 dB/oct`), followed by a **2-stage `175 Hz` Orban-style all-pass phase rotator** (`0.000 dB` flat magnitude response) that symmetrizes lopsided male glottal pulses—dropping raw vocal crest factor by `~2–3 dB` for smoother FM-radio chest density and cleaner analog compression.
2. **Low-Latency WOLA Spectral Denoiser, Foley Detector & Room De-Reverb (`src/spectral.rs`)**: 75%-overlap periodic root-Hann Weighted Overlap-Add (`512`-sample window @ `48 kHz`, exact unity COLA reconstruction) combining:
   - Unbiased symmetric silence tracking + 4-subwindow Martin minimum-statistics noise floor estimation (adapts to rising fan noise or ultra-clean `-80 dBFS` studio tracks automatically).
   - **Harmonic-pitch vs. Studio-Foley discriminator**: tracks discrete vocal harmonic crest (`115–1550 Hz` + `180 ms` consonant attachment hold) separately from non-stationary `700 Hz – 12 kHz` spectral flux (`foley_prob`), cleanly separating human voice, tactile studio foley, and steady thermal hiss.
   - Delayed reverberant decay estimator (`200 Hz – 4.8 kHz`) tightening untreated desk and wall reflections.
   - Ephraim-Malah decision-directed Wiener filtering with 3-tap spectral smoothing to prevent musical noise.
3. **Foley-Preserving De-Breath & Downward Expander (`src/dynamics.rs`)**: Stays `100%` open (`0.0 dB`) during speech, opens smoothly without gating chop on crisp paper/desk foley, naturally tucks compressor-magnified unvoiced inhale gasps by `~10 dB`, and drops stationary pauses into `-66 dBFS` velvet studio silence.
4. **142 Hz LR4 Split-Band Plosive Guard**: Phase-coherent 4th-order Linkwitz-Riley crossover (`LP4 + HP4 == 0.000 dB` flat all-pass) detecting transient low-end air blasts and absorbing up to `-15.5 dB` below `142 Hz` in `0.7 ms` without thinning normal vowels.
5. **Fast-Seeding VAD-Gated Vocal Rider**: Seeds immediately on the first voiced syllable (zero slow fade-in on word one), rides active speech smoothly into the `-19.5 dBFS` preamp sweet spot, freezes gain during pauses so room tone never pumps, and includes an instantaneous `-3.2 dBFS` peak headroom guard.
6. **Adaptive Proximity & Dynamic Desk Anti-Mud Engine**: Measures voiced `130 Hz` chest-to-`1050 Hz` midrange balance to steer automatic proximity compensation (`-4.0 dB` to `+5.4 dB`), paired with a dynamic `310 Hz` desk-bounce suppressor (up to `-8.0 dB`), `530 Hz` room de-boxer, and dynamic `4.45 kHz` electret bite tamer.
7. **2x-Oversampled Class-A Preamp**: Steep 8th-order polyphase half-band IIR 2x oversampler (`~80 dB` stopband rejection) wrapping an asymmetric Class-A triode/transformer transfer curve (with `3.2 kHz` high-frequency pre/de-emphasis so sibilants never intermodulate) plus parallel fundamental iron harmonic enrichment.
8. **Serial Dual-Stage Compression (`1176` FET → `LA-2A` Optical)**:
   - **FET Peak Tamer**: `4.5:1` soft-knee, `0.75 ms` attack, `62 ms` release, `135 Hz` sidechain HPF to catch fast consonant transients without pumping on deep chest notes.
   - **Electro-Optical Leveler**: `2.8:1` wide `9 dB` optical knee, `11.5 ms` attack, and dual-time-constant T4B release (`68 ms` fast + `440 ms` slow memory cell) for effortless front-of-speaker broadcast density.
9. **Studio Presence & Pultec Air EQ**: `-1.8 dB` @ `1.24 kHz` electret capsule honk polish, `+4.6 dB` @ `3.15 kHz` forward presence lift, `+4.4 dB` @ `10.8 kHz` silky condenser air shelf, and `18.6 kHz` analog ultrasonic roll-off.
10. **Keyboard "Clack-to-Thock" Transient Cushion & Speech-Gated 4.7 kHz LR4 De-Esser**:
    - **Clack-to-Thock Cushion**: `0.10 ms` non-vocal percussive spike detector absorbing brittle `2.1–6.8 kHz` plastic keycap clacks (`-12 dB` clack-to-thock tilt shift) while enriching warm `190 Hz` switch body—zero effect on spoken consonants or continuous paper rustling.
    - **Speech-Gated Relative Split-Band De-Esser**: De-esses whispers and loud vocal projection identically during speech (`speech_prob`), while staying `100%` open (`0.0 dB`) on non-vocal paper foley so pages keep full `10.8 kHz` condenser air.
11. **1.5 ms O(1) Lookahead Brickwall Limiter**: Amortized `O(1)` sliding-minimum lookahead limiter enforcing a strict `-1.20 dBFS` ceiling around `-17.5 LUFS` integrated broadcast loudness.

---

## Determinism & DAW Host Compatibility

- **Bit-Exact Reproducibility**: Zero PRNG dither, zero `HashMap` ordering, zero `libm` platform drift in hot dynamics loops (custom IEEE-754 minimax `log2`/`exp2` accurate to `< 0.0002 dB`), and sample-by-sample circular WOLA buffering. Running `1`-sample, `64`-sample, `256`-sample, or `1024`-sample host buffers yields **identical `f32::to_bits()` output** (verified by `cargo test` and `apollo-voice benchmark`).
- **Standard LADSPA 1.1 Plugin (`libapollo_voice.so`)**: Exports both `apollo_broadcast_stereo` (UniqueID `0x41504C32`, dual-mono USB mic bus) and `apollo_broadcast_mono` (UniqueID `0x41504C31`) for direct use in PipeWire `filter-chain`, OBS Studio, Ardour, Reaper, Carla, and Audacity.

## License

[MIT](LICENSE)
