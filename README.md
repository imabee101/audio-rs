# audio-rs (`apollo-voice`)

**Makes a USB desk microphone sound like a broadcast vocal chain. No knobs.**

`apollo-voice` cleans up background noise, evens out your level, and adds weight and clarity to your voice. It was tuned on a HyperX SoloCast in an untreated room. It is pure Rust with no external crates.

| | Linux x64 | macOS (Apple Silicon) | Windows x64 |
| :--- | :---: | :---: | :---: |
| Live microphone for Discord, Zoom, OBS | yes, built in | `live` + virtual cable | `live` + virtual cable |
| Speaker or headphone detection | yes | | |
| CLAP and VST3 plugin for DAWs | yes | yes | yes |
| LADSPA plugin | yes | | |
| File processing | yes | yes | yes |

Have a HyperX SoloCast? [solocast-unlocked](https://github.com/imabee101/solocast-unlocked) adds custom firmware for it and runs this processing inside the microphone's own Linux audio node.

Linux is what it is developed and used on. The macOS and Windows versions compile, but have not yet been tried on real machines.

![Apollo Studio Broadcast Vocal Pipeline](docs/signal-chain.svg)

## What It Does

- **Steady background.** Fans, hum and hiss drop by 17 dB and stay there. Nothing gates in and out around your words.
- **Even level.** It follows your voice as you lean in, lean back, whisper or project.
- **Soft keyboards.** Typing and desk thuds are cushioned, and a loud hit does not leave your voice turned down.
- **Natural paper and page sounds.** They are kept, not chewed up.
- **Slightly deeper voice.** Pitch and resonance drop together by 0.8 semitone.
- **No speaker echo.** On Linux it notices when your microphone can hear your speakers, and removes that sound.

In Discord, turn off noise suppression, echo cancellation and automatic gain control, so that they do not process your voice a second time.

## Quick Start

You need [Rust](https://rustup.rs). Nothing else is downloaded: the FFT, denoiser, dynamics, plugin interfaces, audio I/O and WAV codec are all in this repository.

```bash
git clone https://github.com/imabee101/audio-rs.git
cd audio-rs
cargo build --release
```

The program is `target/release/apollo-voice`. Copy it to a folder on your `PATH` to run it as `apollo-voice`, as shown below.

### 1a. Use It as a Plugin (All Systems)

```bash
./target/release/apollo-voice install-plugins
```

This installs CLAP and VST3 for the current user. Rescan plugins in your audio app and add **Apollo Voice** to your voice track. There is nothing to adjust. Logic and GarageBand only load Audio Units, which are not provided.

### 1b. Use It Live on Linux

```bash
./target/release/apollo-voice install-pipewire
```

This finds your microphone, registers a user service, and adds **Apollo Studio Broadcast Mic (HyperX)** as a microphone in every app. `apollo-voice status` inspects it and `apollo-voice uninstall-pipewire` removes it.

Install `rtkit` too, if your system does not have it. It gives audio realtime priority; without it, sound can crackle when the computer is busy.

#### Speakers or Headphones

This is automatic. It compares what the computer is playing with what the microphone hears:

- **Headphones:** the microphone cannot hear the playback, so this stage passes your voice through bit for bit.
- **Speakers:** it learns the path from speaker to microphone and subtracts that sound, with no added delay.

It listens instead of trusting the device name, so speakers on a headphone jack are still recognized. It needs something playing to decide. Speakers usually take about 2 seconds, or around 20 if the microphone barely hears them. Headphones take 8 seconds or more. Until it is sure, it leaves the sound alone.

To decide yourself:

```bash
apollo-voice listening              # show what it thinks
apollo-voice listening speakers     # always remove speaker sound
apollo-voice listening headphones   # never touch it
apollo-voice listening auto         # back to automatic
```

The setting applies at once and is remembered. Detection follows the default output device, so sound sent to another output is not seen. It is not available in DAW plugins or in `live` on macOS and Windows, because they do not receive what the computer is playing.

### 1c. Use It Live on macOS and Windows

Discord, Zoom and similar apps cannot load plugins, and a new system microphone needs a driver. Install a virtual cable once ([BlackHole](https://existential.audio/blackhole/) on macOS, [VB-CABLE](https://vb-audio.com/Cable/) on Windows), then run:

```bash
apollo-voice live
```

Choose the cable as the microphone in your app (`BlackHole 2ch`, or `CABLE Output`). The default microphone and the cable are picked automatically. To choose yourself, run `apollo-voice devices`, then `apollo-voice live --input "SoloCast" --output "Headphones"`. macOS asks once for microphone access.

The chain itself adds about 9 ms of delay at 48 kHz. On macOS and Windows, device buffers add to that.

### 2. Process a Recording

WAV files work directly. MP3, FLAC, M4A, OGG and Opus need `ffmpeg` installed. The output has the same length as the input and lines up with it exactly.

```bash
apollo-voice raw_recording.wav studio_master.wav
```

More commands:

```bash
apollo-voice process input.mp3 output.wav --pcm24   # --pcm16 | --pcm24 | --float32 | --mono
apollo-voice analyze output.wav                     # ITU-R BS.1770-4 gated LUFS, RMS, peak & floor
apollo-voice benchmark                              # 30s throughput + chunk-invariance hash test
```

## How It Works

Everything runs in one pass, with no memory allocation on the audio thread:

1. **Low Cut and Phase Rotator (`src/biquad.rs`)**: a 78 Hz high-pass at 24 dB per octave, then an all-pass stage that evens out lopsided voice peaks so compression works more gently.
2. **Spectral Noise Reduction (`src/spectral.rs`)**: a 512-sample overlap-add Wiener filter with a fixed 17 dB floor and a short output window (2.7 ms of delay), so the leftover room tone stays even. It tracks the noise floor continuously and tells pitched speech from paper, keys and desk thumps.
3. **Ambience Contour (`src/dynamics.rs`)**: a fixed 4.5 dB offset on everything that is not speech, with a slow close. There is no gate.
4. **Plosive Guard**: a 142 Hz split-band stage that catches P and B blasts and leaves normal vowels alone.
5. **Vocal Rider**: sets level from clear on-mic speech only. A separate fast guard handles loud hits and recovers by itself.
6. **Adaptive Tone**: balances chest against midrange as you move, and dips desk mud (325 Hz) and capsule glare (3.5 kHz).
7. **Class-A Preamp**: gentle 2x-oversampled harmonic saturation.
8. **Two-Stage Compression**: a fast FET-style stage into a slow optical-style leveler.
9. **Studio EQ**: honk cut at 1.2 kHz, presence at 2.6 kHz, and an air shelf from 9 kHz.
10. **Keyboard Cushion and De-Esser**: softens clicks and thuds outside speech, and sibilance only during speech.
11. **Voice Depth (`src/depth.rs`)**: lowers pitch and resonance together by 0.8 semitone, splicing on whole vocal cycles so it stays natural.
12. **Lookahead Limiter**: 1.5 ms, with a -1.2 dBFS ceiling.

On Linux, **Speaker Removal (`src/echo.rs`)** runs before all of this. A correlation over every delay up to 170 ms suggests where speaker sound might be, and an adaptive filter then has to predict the microphone from the playback before it is believed.

## Repeatable Output

- The same build gives bit-identical output for the same file.
- Output does not depend on block size: 1, 64, 511 or 1024 samples give identical bits. Different operating systems or compilers may differ in the last bits.
- One library contains the LADSPA, CLAP and VST3 plugins. `cargo test` loads it as a host would and checks that both CLAP and VST3 match the core bit for bit.

## License

[MIT](LICENSE)

VST is a trademark of Steinberg Media Technologies GmbH. This project is not affiliated with Steinberg, Universal Audio, or the makers of any hardware mentioned.
