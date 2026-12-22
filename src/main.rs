//! `apollo-voice` CLI: deterministic offline studio broadcast processor,
//! ITU-R BS.1770-4 loudness analyzer, real-time throughput benchmarker,
//! and one-command PipeWire virtual microphone installer.

use apollo_voice::monitor;
use apollo_voice::wav::{read_audio_file, write_audio_file, AudioBuffer, WavBitDepth};
use apollo_voice::{analyze_loudness, ApolloProcessor};
mod install;
mod live;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "\
apollo-voice v1.2.0 — Zero-Knob Studio Broadcast Vocal Processor

USAGE:
  apollo-voice process <input> <output> [--pcm24 | --pcm16 | --float32] [--mono]
  apollo-voice <input> <output>           (shorthand for `process`)
  apollo-voice analyze <file>             (ITU-R BS.1770-4 LUFS, noise floor & peak analysis)
  apollo-voice benchmark                  (CPU throughput & bit-exact determinism verification)
  apollo-voice install-plugins            (install CLAP + VST3 plugins for DAWs, all systems)

 macOS and Windows:
  apollo-voice live [--input <mic>] [--output <device>]
                                          (microphone -> virtual cable, for Discord, Zoom, etc.)
  apollo-voice devices                    (list audio devices)

 Linux:
  apollo-voice install-pipewire [source]  (install & activate live PipeWire studio virtual mic)
  apollo-voice uninstall-pipewire         (remove PipeWire virtual mic service & config)
  apollo-voice listening [auto | headphones | speakers]
                                          (show or set how you listen; default auto)
  apollo-voice status                     (inspect live PipeWire sources & virtual mic)

SUPPORTED FORMATS:
  Native deterministic WAV (8/16/24/32-bit PCM, 32/64-bit IEEE Float)
  + MP3 / FLAC / M4A / OGG / OPUS / AAC via ffmpeg when installed.
"
    );
}

fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn fnv1a_64_floats(samples: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &s in samples {
        for b in s.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn mix_to_mono(buf: &AudioBuffer) -> Vec<f32> {
    if buf.channels.is_empty() {
        return Vec::new();
    }
    if buf.channels.len() == 1 {
        return buf.channels[0].clone();
    }
    let n = buf.channels[0].len();
    let ch_cnt = buf.channels.len() as f32;
    let mut mono = vec![0.0f32; n];
    for ch in &buf.channels {
        for (i, &v) in ch.iter().enumerate() {
            mono[i] += v;
        }
    }
    let inv = 1.0 / ch_cnt;
    for v in &mut mono {
        *v *= inv;
    }
    mono
}

fn channels_are_identical(a: &[f32], b: &[f32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= 1e-6)
}

fn cmd_process(args: &[String]) -> Result<(), String> {
    let mut positional = Vec::new();
    let mut bit_depth = WavBitDepth::Pcm24;
    let mut force_mono = false;

    for arg in args {
        match arg.as_str() {
            "--pcm16" => bit_depth = WavBitDepth::Pcm16,
            "--pcm24" => bit_depth = WavBitDepth::Pcm24,
            "--float32" | "--f32" => bit_depth = WavBitDepth::Float32,
            "--mono" => force_mono = true,
            other if other.starts_with('-') => {
                return Err(format!("Unknown flag: {other}"));
            }
            _ => positional.push(arg.clone()),
        }
    }

    if positional.len() != 2 {
        print_usage();
        return Err("Expected `<input> <output>` paths.".into());
    }

    let in_path = PathBuf::from(&positional[0]);
    let out_path = PathBuf::from(&positional[1]);

    let t0 = Instant::now();
    let in_buf = read_audio_file(&in_path)?;
    if in_buf.channels.is_empty() || in_buf.channels[0].is_empty() {
        return Err("Input audio contains 0 samples.".into());
    }

    let sr = in_buf.sample_rate;
    let num_samples = in_buf.channels[0].len();
    let duration_sec = (num_samples as f64) / (sr as f64);

    let in_mono = mix_to_mono(&in_buf);
    let in_report = analyze_loudness(&in_mono, sr);

    let dsp_start = Instant::now();
    let mut dsp = ApolloProcessor::new(sr as f64);

    let out_channels = if force_mono || in_buf.channels.len() == 1 {
        vec![dsp.process_offline_compensated(&in_mono)]
    } else if in_buf.channels.len() == 2
        && channels_are_identical(&in_buf.channels[0], &in_buf.channels[1])
    {
        let processed = dsp.process_offline_compensated(&in_buf.channels[0]);
        vec![processed.clone(), processed]
    } else {
        let mut outs = Vec::with_capacity(in_buf.channels.len());
        for ch in &in_buf.channels {
            let mut ch_dsp = ApolloProcessor::new(sr as f64);
            outs.push(ch_dsp.process_offline_compensated(ch));
        }
        dsp = ApolloProcessor::new(sr as f64);
        let _ = dsp.process_offline_compensated(&in_mono);
        outs
    };
    let dsp_elapsed = dsp_start.elapsed().as_secs_f64();
    let telem = dsp.telemetry();

    let out_buf = AudioBuffer {
        sample_rate: sr,
        channels: out_channels,
    };
    let out_mono = mix_to_mono(&out_buf);
    let out_report = analyze_loudness(&out_mono, sr);
    let stream_hash = fnv1a_64_floats(&out_mono);

    write_audio_file(&out_path, &out_buf, bit_depth)?;
    let file_hash = fs::read(&out_path)
        .map(|b| fnv1a_64_bytes(&b))
        .unwrap_or(stream_hash);
    let total_elapsed = t0.elapsed().as_secs_f64();
    let realtime_x = duration_sec / dsp_elapsed.max(1e-9);

    println!("Apollo Studio Broadcast Chain — Offline Render Complete");
    println!(
        "  Input       : {} ({:.2}s, {} Hz, {} ch)",
        in_path.display(),
        duration_sec,
        sr,
        in_buf.channels.len()
    );
    println!(
        "  Output      : {} ({} ch, {:?})",
        out_path.display(),
        out_buf.channels.len(),
        bit_depth
    );
    println!(
        "  Input Meter : {:6.2} LUFS | Active RMS {:6.2} dBFS | Peak {:6.2} dBFS | Floor {:6.2} dBFS",
        in_report.integrated_lufs,
        in_report.active_rms_dbfs,
        in_report.sample_peak_dbfs,
        in_report.noise_floor_dbfs
    );
    println!(
        "  Studio Out  : {:6.2} LUFS | Active RMS {:6.2} dBFS | Peak {:6.2} dBFS | Floor {:6.2} dBFS",
        out_report.integrated_lufs,
        out_report.active_rms_dbfs,
        out_report.sample_peak_dbfs,
        out_report.noise_floor_dbfs
    );
    println!(
        "  Auto Chain  : Rider {:+5.1} dB | Chest {:+4.1} dB | Plosive -{:.1} dB | De-Ess -{:.1} dB",
        telem.rider_gain_db,
        telem.chest_contour_db,
        telem.max_plosive_gr_db,
        telem.max_deesser_gr_db
    );
    println!(
        "  Performance : {:.1}x real-time (DSP {:.2} ms, Total {:.2} ms) | Deterministic ID {:016x}",
        realtime_x,
        dsp_elapsed * 1000.0,
        total_elapsed * 1000.0,
        file_hash
    );

    Ok(())
}

fn cmd_analyze(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err("Usage: apollo-voice analyze <file>".into());
    }
    let path = Path::new(&args[0]);
    let buf = read_audio_file(path)?;
    let mono = mix_to_mono(&buf);
    let rep = analyze_loudness(&mono, buf.sample_rate);
    let dur = (mono.len() as f64) / (buf.sample_rate as f64);

    println!("Audio Analysis: {}", path.display());
    println!(
        "  Format          : {} Hz, {} channel(s), {:.2}s ({} samples)",
        buf.sample_rate,
        buf.channels.len(),
        dur,
        mono.len()
    );
    println!(
        "  Integrated LUFS : {:6.2} LUFS (ITU-R BS.1770-4)",
        rep.integrated_lufs
    );
    println!(
        "  Active Speech   : {:6.2} dBFS (P85 20ms RMS)",
        rep.active_rms_dbfs
    );
    println!("  Sample Peak     : {:6.2} dBFS", rep.sample_peak_dbfs);
    println!(
        "  Noise Floor     : {:6.2} dBFS (P10 20ms RMS)",
        rep.noise_floor_dbfs
    );
    println!("  Crest Factor    : {:6.2} dB", rep.crest_factor_db);
    Ok(())
}

fn cmd_benchmark() -> Result<(), String> {
    let sr = 48000usize;
    let duration_sec = 30usize;
    let total_samples = sr * duration_sec;

    let mut input = vec![0.0f32; total_samples];
    for (i, v) in input.iter_mut().enumerate() {
        let t = (i as f64) / (sr as f64);
        let noise = 0.001 * (((i as f64) * 12.9898).sin() * 43758.5453).fract() as f32;
        let gate = if (t * 1.4).sin() > -0.25 { 1.0f32 } else { 0.0f32 };
        let f0 = 145.0 + 18.0 * (t * 2.3).sin();
        let voice = (0.035 * (2.0 * std::f64::consts::PI * f0 * t).sin()
            + 0.028 * (2.0 * std::f64::consts::PI * 2.0 * f0 * t).sin()
            + 0.014 * (2.0 * std::f64::consts::PI * 315.0 * t).sin()
            + 0.008 * (2.0 * std::f64::consts::PI * 5400.0 * t).sin()) as f32;
        *v = noise + gate * voice;
    }

    let mut dsp_a = ApolloProcessor::new(sr as f64);
    let mut out_a = vec![0.0f32; total_samples];

    let t0 = Instant::now();
    for (ic, oc) in input.chunks(256).zip(out_a.chunks_mut(256)) {
        dsp_a.process_mono(ic, oc);
    }
    let elapsed = t0.elapsed().as_secs_f64();

    let mut dsp_b = ApolloProcessor::new(sr as f64);
    let mut out_b = vec![0.0f32; total_samples];
    for (ic, oc) in input.chunks(1024).zip(out_b.chunks_mut(1024)) {
        dsp_b.process_mono(ic, oc);
    }

    let hash_a = fnv1a_64_floats(&out_a);
    let hash_b = fnv1a_64_floats(&out_b);
    if hash_a != hash_b {
        return Err(format!(
            "Determinism check FAILED: {hash_a:016x} != {hash_b:016x}"
        ));
    }

    let rt_factor = (duration_sec as f64) / elapsed.max(1e-9);
    let cpu_pct = 100.0 / rt_factor;
    let lat_samples = dsp_a.latency_samples();
    let lat_ms = (lat_samples as f64) * 1000.0 / (sr as f64);

    println!("Apollo Studio Broadcast DSP — Benchmark & Determinism Verification");
    println!("  Sample Rate         : {} Hz", sr);
    println!(
        "  Algorithmic Latency : {} samples ({:.2} ms)",
        lat_samples, lat_ms
    );
    println!(
        "  Throughput          : {:.1}x real-time ({:.2} ms for {}s audio)",
        rt_factor,
        elapsed * 1000.0,
        duration_sec
    );
    println!("  Estimated Live CPU  : {:.3}% of one CPU core", cpu_pct);
    println!(
        "  Bit-Exact Hash      : {:016x} (256-sample == 1024-sample VERIFIED)",
        hash_a
    );

    Ok(())
}

/// Auto-discovers a connected hardware ALSA/USB microphone node in PipeWire
/// (preferring HyperX / USB microphones, ignoring monitors and virtual `effect_output.*` nodes).
fn detect_hardware_mic_node() -> Option<String> {
    if let Ok(out) = Command::new("pactl")
        .args(["list", "sources", "short"])
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut candidates = Vec::new();
            for line in text.lines() {
                let mut cols = line.split_whitespace();
                let _id = cols.next();
                if let Some(name) = cols.next() {
                    if name.ends_with(".monitor") || name.starts_with("effect_") {
                        continue;
                    }
                    if name.starts_with("alsa_input.") {
                        candidates.push(name.to_string());
                    }
                }
            }
            if let Some(hyperx) = candidates
                .iter()
                .find(|n| n.to_ascii_lowercase().contains("hyperx"))
            {
                return Some(hyperx.clone());
            }
            if let Some(usb) = candidates
                .iter()
                .find(|n| n.to_ascii_lowercase().contains("usb"))
            {
                return Some(usb.clone());
            }
            if let Some(first) = candidates.into_iter().next() {
                return Some(first);
            }
        }
    }
    None
}

fn cmd_install_pipewire(args: &[String]) -> Result<(), String> {
    let target_source = if let Some(node) = args.first() {
        node.clone()
    } else if let Some(detected) = detect_hardware_mic_node() {
        detected
    } else {
        "alsa_input.usb-HP__Inc_HyperX_SoloCast-00.analog-stereo".to_string()
    };

    let home = env::var("HOME").map_err(|_| "HOME not set".to_string())?;
    let ladspa_dir = PathBuf::from(&home).join(".local/lib/ladspa");
    fs::create_dir_all(&ladspa_dir).map_err(|e| e.to_string())?;
    let plugin_so = ladspa_dir.join("libapollo_voice.so");

    if let Ok(built_so) = install::find_library() {
        // Rename into place: overwriting a library the live service has mapped can crash it.
        let tmp = plugin_so.with_extension("new");
        fs::copy(&built_so, &tmp)
            .and_then(|_| fs::rename(&tmp, &plugin_so))
            .map_err(|e| format!("Failed to install {}: {e}", plugin_so.display()))?;
    }

    if !plugin_so.exists() {
        return Err(format!(
            "Plugin library not found at {}. Run `cargo build --release` first.",
            plugin_so.display()
        ));
    }

    let pw_dir = PathBuf::from(&home).join(".config/pipewire");
    fs::create_dir_all(&pw_dir).map_err(|e| e.to_string())?;
    let pw_conf_path = pw_dir.join("apollo-voice.conf");

    let conf = format!(
        r#"# Apollo Studio Broadcast Mic — Automatic Zero-Knob PipeWire Filter Chain
context.properties = {{
    log.level = 0
}}

context.spa-libs = {{
    audio.convert.* = audioconvert/libspa-audioconvert
    support.*       = support/libspa-support
}}

context.modules = [
    # Asks rtkit directly: the desktop portal can hand out a stale limit of zero.
    {{ name = libpipewire-module-rt
        args = {{ rt.prio = 83 rtportal.enabled = false }}
        flags = [ ifexists nofail ]
    }}
    {{ name = libpipewire-module-protocol-native }}
    {{ name = libpipewire-module-client-node }}
    {{ name = libpipewire-module-adapter }}
    {{ name = libpipewire-module-filter-chain
        args = {{
            node.description = "Apollo Studio Broadcast Mic (HyperX)"
            media.name       = "Apollo Studio Broadcast Mic (HyperX)"
            filter.graph = {{
                nodes = [
                    {{
                        type   = ladspa
                        name   = apollo
                        plugin = "{}"
                        label  = apollo_broadcast_stereo
                    }}
                ]
                inputs  = [ "apollo:Input L" "apollo:Input R" ]
                outputs = [ "apollo:Output L" "apollo:Output R" ]
            }}
            capture.props = {{
                node.name      = "effect_input.apollo_broadcast"
                node.passive   = true
                node.group     = "apollo-voice"
                target.object  = "{}"
                audio.position = [ FL FR ]
            }}
            playback.props = {{
                node.name        = "effect_output.apollo_broadcast"
                media.class      = "Audio/Source"
                audio.position   = [ FL FR ]
                node.group       = "apollo-voice"
                priority.session = 2500
            }}
        }}
    }}
    # Hears what the default output plays, to detect speakers and remove them from the mic.
    {{ name = libpipewire-module-filter-chain
        args = {{
            node.description = "Apollo Playback Reference"
            media.name       = "Apollo Playback Reference"
            filter.graph = {{
                nodes = [
                    {{
                        type   = ladspa
                        name   = reference
                        plugin = "{}"
                        label  = apollo_reference
                    }}
                ]
                inputs  = [ "reference:Playback L" "reference:Playback R" ]
                outputs = [ "reference:Silence L" "reference:Silence R" ]
            }}
            capture.props = {{
                node.name           = "effect_input.apollo_reference"
                node.passive        = true
                node.group          = "apollo-voice"
                stream.capture.sink = true
                stream.monitor      = true
                audio.position      = [ FL FR ]
            }}
            playback.props = {{
                node.name        = "effect_output.apollo_reference"
                node.passive     = true
                node.autoconnect = false
                node.group       = "apollo-voice"
                audio.position   = [ FL FR ]
            }}
        }}
    }}
]
"#,
        plugin_so.display(),
        target_source,
        plugin_so.display()
    );

    fs::write(&pw_conf_path, conf).map_err(|e| e.to_string())?;

    let systemd_dir = PathBuf::from(&home).join(".config/systemd/user");
    fs::create_dir_all(&systemd_dir).map_err(|e| e.to_string())?;
    let service_path = systemd_dir.join("apollo-voice.service");
    let service = format!(
        r#"[Unit]
Description=Apollo Studio Broadcast Virtual Microphone (PipeWire Filter-Chain)
After=pipewire.service wireplumber.service
Requires=pipewire.service

[Service]
Type=simple
Environment="LADSPA_PATH={}"
ExecStart=/usr/bin/pipewire -c {}
Restart=on-failure
RestartSec=1

[Install]
WantedBy=default.target
"#,
        ladspa_dir.display(),
        pw_conf_path.display()
    );
    fs::write(&service_path, service).map_err(|e| e.to_string())?;

    let _ = Command::new("systemctl")
        .args(["--user", "daemon-reload"])
        .status();
    let status = Command::new("systemctl")
        .args(["--user", "enable", "--now", "apollo-voice.service"])
        .status()
        .map_err(|e| format!("Failed to start systemd service: {e}"))?;
    if !status.success() {
        return Err("systemctl --user enable --now apollo-voice.service failed".into());
    }
    let _ = Command::new("systemctl")
        .args(["--user", "restart", "apollo-voice.service"])
        .status();

    println!("Installed & activated live PipeWire virtual microphone:");
    println!("  Plugin  : {}", plugin_so.display());
    println!("  Config  : {}", pw_conf_path.display());
    println!("  Service : {}", service_path.display());
    println!("  Target  : {}", target_source);
    println!("  Source  : Apollo Studio Broadcast Mic (HyperX) [effect_output.apollo_broadcast]");
    let rtkit = Command::new("systemctl").args(["cat", "rtkit-daemon"]).output();
    if !rtkit.is_ok_and(|o| o.status.success()) {
        println!("\nTip: install `rtkit`. Without it, audio has no realtime priority and can crackle when the computer is busy.");
    }
    Ok(())
}

fn cmd_uninstall_pipewire() -> Result<(), String> {
    let home = env::var("HOME").map_err(|_| "HOME not set".to_string())?;
    let _ = Command::new("systemctl")
        .args(["--user", "disable", "--now", "apollo-voice.service"])
        .status();

    let service_path = PathBuf::from(&home).join(".config/systemd/user/apollo-voice.service");
    let pw_conf_path = PathBuf::from(&home).join(".config/pipewire/apollo-voice.conf");
    let _ = fs::remove_file(&service_path);
    let _ = fs::remove_file(&pw_conf_path);
    let _ = Command::new("systemctl")
        .args(["--user", "daemon-reload"])
        .status();

    println!("Removed PipeWire virtual microphone service and config.");
    Ok(())
}

fn cmd_status() -> Result<(), String> {
    let out = Command::new("wpctl")
        .arg("status")
        .output()
        .map_err(|e| format!("Failed to run wpctl: {e}"))?;
    println!("Listening on: {}\n", monitor::describe());
    let text = String::from_utf8_lossy(&out.stdout);
    println!("PipeWire Audio Sources & Apollo Virtual Microphone:");
    for line in text.lines() {
        if line.contains("apollo")
            || line.contains("Apollo")
            || line.contains("HyperX")
            || line.contains("Sources:")
            || line.contains("Filters:")
        {
            println!("  {}", line.trim());
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        std::process::exit(1);
    }

    let res = match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "process" => cmd_process(&args[1..]),
        "analyze" => cmd_analyze(&args[1..]),
        "benchmark" | "bench" => cmd_benchmark(),
        "install-plugins" => install::install(),
        "live" => live::run(&args[1..]),
        "devices" => live::list(),
        "install-pipewire" | "uninstall-pipewire" | "status" | "listening" if !cfg!(target_os = "linux") => Err(
            "PipeWire is Linux-only. Use `apollo-voice live` or `install-plugins` here.".into(),
        ),
        "install-pipewire" => cmd_install_pipewire(&args[1..]),
        "uninstall-pipewire" => cmd_uninstall_pipewire(),
        "status" => cmd_status(),
        "listening" => match args.get(1) {
            Some(mode) => monitor::set_listening(mode),
            None => Ok(()),
        }
        .map(|()| println!("Listening on: {}", monitor::describe())),
        _ if args.len() >= 2 => cmd_process(&args),
        other => {
            print_usage();
            Err(format!("Unrecognized command: {other}"))
        }
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
