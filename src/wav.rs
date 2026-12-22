//! Pure-Rust WAV (PCM 8/16/24/32-bit & IEEE Float 32/64-bit, including WAVE_FORMAT_EXTENSIBLE)
//! reader & deterministic writer, with seamless `ffmpeg` fallback for MP3/FLAC/M4A/OGG/OPUS.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Clone, Debug)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WavBitDepth {
    Pcm16,
    Pcm24,
    Float32,
}

pub fn read_audio_file(path: &Path) -> Result<AudioBuffer, String> {
    if !path.exists() {
        return Err(format!("Input file does not exist: {}", path.display()));
    }

    // Check if file starts with RIFF....WAVE
    let mut header = [0u8; 12];
    {
        let mut f = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
        if f.read(&mut header).unwrap_or(0) == 12
            && &header[0..4] == b"RIFF"
            && &header[8..12] == b"WAVE"
        {
            if let Ok(buf) = read_wav_native(path) {
                return Ok(buf);
            }
        }
    }

    // Fallback to ffmpeg for MP3, FLAC, M4A, OGG, OPUS, AAC, MP4, RF64, etc.
    decode_with_ffmpeg(path)
}

pub fn read_wav_native(path: &Path) -> Result<AudioBuffer, String> {
    let f = File::open(path).map_err(|e| format!("Open error: {e}"))?;
    let mut r = BufReader::new(f);
    let mut data = Vec::new();
    r.read_to_end(&mut data).map_err(|e| format!("Read error: {e}"))?;

    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("Not a standard RIFF WAVE file".into());
    }

    let mut pos = 12usize;
    let mut fmt_tag: u16 = 0;
    let mut num_channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let chunk_start = pos + 8;
        let chunk_end = (chunk_start + chunk_size).min(data.len());

        if chunk_id == b"fmt " && chunk_size >= 16 {
            let fmt = &data[chunk_start..chunk_end];
            fmt_tag = u16::from_le_bytes(fmt[0..2].try_into().unwrap());
            num_channels = u16::from_le_bytes(fmt[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(fmt[14..16].try_into().unwrap());

            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): subformat GUID starts at offset 24
            if fmt_tag == 0xFFFE && fmt.len() >= 26 {
                fmt_tag = u16::from_le_bytes(fmt[24..26].try_into().unwrap());
            }
        } else if chunk_id == b"data" {
            data_slice = Some(&data[chunk_start..chunk_end]);
            break;
        }

        // RIFF chunks are word-aligned (padded to even byte boundary)
        pos = chunk_start + chunk_size + (chunk_size & 1);
    }

    let raw = data_slice.ok_or_else(|| "Missing 'data' chunk in WAV".to_string())?;
    if num_channels == 0 || sample_rate == 0 {
        return Err("Invalid WAV fmt parameters".into());
    }

    let ch = num_channels as usize;
    let bytes_per_sample = (bits_per_sample as usize) / 8;
    if bytes_per_sample == 0 {
        return Err(format!("Unsupported bits_per_sample: {bits_per_sample}"));
    }
    let frame_bytes = ch * bytes_per_sample;
    let num_frames = raw.len() / frame_bytes;
    let mut channels = vec![Vec::with_capacity(num_frames); ch];

    match (fmt_tag, bits_per_sample) {
        (1, 8) => {
            for frame in raw.chunks_exact(frame_bytes) {
                for (c, channel) in channels.iter_mut().enumerate().take(ch) {
                    let u = frame[c];
                    channel.push(((u as f32) - 128.0) / 128.0);
                }
            }
        }
        (1, 16) => {
            let scale = 1.0 / 32768.0f32;
            for frame in raw.chunks_exact(frame_bytes) {
                for (c, channel) in channels.iter_mut().enumerate().take(ch) {
                    let off = c * 2;
                    let s = i16::from_le_bytes([frame[off], frame[off + 1]]);
                    channel.push((s as f32) * scale);
                }
            }
        }
        (1, 24) => {
            let scale = 1.0 / 8_388_608.0f32;
            for frame in raw.chunks_exact(frame_bytes) {
                for (c, channel) in channels.iter_mut().enumerate().take(ch) {
                    let off = c * 3;
                    let b0 = frame[off] as i32;
                    let b1 = (frame[off + 1] as i32) << 8;
                    let b2 = ((frame[off + 2] as i8) as i32) << 16;
                    let s = b0 | b1 | b2;
                    channel.push((s as f32) * scale);
                }
            }
        }
        (1, 32) => {
            let scale = 1.0 / 2_147_483_648.0f64;
            for frame in raw.chunks_exact(frame_bytes) {
                for (c, channel) in channels.iter_mut().enumerate().take(ch) {
                    let off = c * 4;
                    let s = i32::from_le_bytes(frame[off..off + 4].try_into().unwrap());
                    channel.push(((s as f64) * scale) as f32);
                }
            }
        }
        (3, 32) => {
            for frame in raw.chunks_exact(frame_bytes) {
                for (c, channel) in channels.iter_mut().enumerate().take(ch) {
                    let off = c * 4;
                    let v = f32::from_le_bytes(frame[off..off + 4].try_into().unwrap());
                    channel.push(if v.is_finite() { v } else { 0.0 });
                }
            }
        }
        (3, 64) => {
            for frame in raw.chunks_exact(frame_bytes) {
                for (c, channel) in channels.iter_mut().enumerate().take(ch) {
                    let off = c * 8;
                    let v = f64::from_le_bytes(frame[off..off + 8].try_into().unwrap());
                    channel.push(if v.is_finite() { v as f32 } else { 0.0 });
                }
            }
        }
        _ => {
            return Err(format!(
                "Unsupported WAV encoding (tag={fmt_tag}, bits={bits_per_sample})"
            ));
        }
    }

    Ok(AudioBuffer {
        sample_rate,
        channels,
    })
}

fn decode_with_ffmpeg(path: &Path) -> Result<AudioBuffer, String> {
    // Probe sample rate & channel count via ffprobe (or default 48000 Hz stereo via ffmpeg WAV pipe)
    let out = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
        ])
        .arg(path)
        .args(["-f", "wav", "-c:a", "pcm_f32le", "pipe:1"])
        .output()
        .map_err(|e| format!("Failed to invoke ffmpeg to decode {}: {e}", path.display()))?;

    if !out.status.success() {
        return Err(format!(
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }

    parse_wav_bytes_stream(&out.stdout)
}

fn parse_wav_bytes_stream(data: &[u8]) -> Result<AudioBuffer, String> {
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("Decoded stream is not RIFF WAVE".into());
    }
    let mut pos = 12usize;
    let mut num_channels: usize = 0;
    let mut sample_rate: u32 = 0;
    let mut raw_data: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let sz = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 8;
        if id == b"fmt " && start + 16 <= data.len() {
            num_channels = u16::from_le_bytes(data[start + 2..start + 4].try_into().unwrap()) as usize;
            sample_rate = u32::from_le_bytes(data[start + 4..start + 8].try_into().unwrap());
        } else if id == b"data" {
            // Piped ffmpeg WAV sets data size to 0xFFFFFFFF; read until EOF
            let end = if sz == 0xFFFF_FFFF || start + sz > data.len() {
                data.len()
            } else {
                start + sz
            };
            raw_data = Some(&data[start..end]);
            break;
        }
        pos = start + sz + (sz & 1);
    }

    let raw = raw_data.ok_or_else(|| "No PCM data from ffmpeg".to_string())?;
    if num_channels == 0 || sample_rate == 0 {
        return Err("Invalid PCM metadata from ffmpeg".into());
    }
    let frame_bytes = num_channels * 4;
    let frames = raw.len() / frame_bytes;
    let mut channels = vec![Vec::with_capacity(frames); num_channels];
    for frame in raw.chunks_exact(frame_bytes) {
        for (c, channel) in channels.iter_mut().enumerate().take(num_channels) {
            let off = c * 4;
            let v = f32::from_le_bytes(frame[off..off + 4].try_into().unwrap());
            channel.push(if v.is_finite() { v } else { 0.0 });
        }
    }

    Ok(AudioBuffer {
        sample_rate,
        channels,
    })
}

pub fn write_audio_file(
    path: &Path,
    buf: &AudioBuffer,
    bit_depth: WavBitDepth,
) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("wav")
        .to_ascii_lowercase();

    if ext == "wav" {
        write_wav_native(path, buf, bit_depth)
    } else {
        encode_with_ffmpeg(path, buf, &ext)
    }
}

/// Deterministic RIFF WAVE writer (zero random dither so repeated runs are 100% bit-identical).
pub fn write_wav_native(
    path: &Path,
    buf: &AudioBuffer,
    bit_depth: WavBitDepth,
) -> Result<(), String> {
    if buf.channels.is_empty() {
        return Err("Cannot write empty channel list".into());
    }
    let num_channels = buf.channels.len() as u16;
    let num_frames = buf.channels[0].len();
    for ch in &buf.channels {
        if ch.len() != num_frames {
            return Err("Channel length mismatch".into());
        }
    }

    let (fmt_tag, bits_per_sample): (u16, u16) = match bit_depth {
        WavBitDepth::Pcm16 => (1, 16),
        WavBitDepth::Pcm24 => (1, 24),
        WavBitDepth::Float32 => (3, 32),
    };

    let bytes_per_sample = bits_per_sample / 8;
    let block_align = num_channels * bytes_per_sample;
    let byte_rate = buf.sample_rate * (block_align as u32);
    let data_bytes = (num_frames as u64) * (block_align as u64);
    if data_bytes > (u32::MAX as u64) - 44 {
        return Err("WAV exceeds 4 GB RIFF limit".into());
    }
    let data_size = data_bytes as u32;
    let riff_size = 36 + data_size;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
        }
    }

    let f = File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(65536, f);

    w.write_all(b"RIFF").map_err(|e| e.to_string())?;
    w.write_all(&riff_size.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(b"WAVE").map_err(|e| e.to_string())?;

    // fmt chunk
    w.write_all(b"fmt ").map_err(|e| e.to_string())?;
    w.write_all(&16u32.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&fmt_tag.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&num_channels.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&buf.sample_rate.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&byte_rate.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&block_align.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&bits_per_sample.to_le_bytes()).map_err(|e| e.to_string())?;

    // data chunk
    w.write_all(b"data").map_err(|e| e.to_string())?;
    w.write_all(&data_size.to_le_bytes()).map_err(|e| e.to_string())?;

    match bit_depth {
        WavBitDepth::Pcm16 => {
            for i in 0..num_frames {
                for ch in &buf.channels {
                    let s = (ch[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    w.write_all(&s.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
        }
        WavBitDepth::Pcm24 => {
            for i in 0..num_frames {
                for ch in &buf.channels {
                    let s = (ch[i].clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
                    let bytes = s.to_le_bytes();
                    w.write_all(&bytes[0..3]).map_err(|e| e.to_string())?;
                }
            }
        }
        WavBitDepth::Float32 => {
            for i in 0..num_frames {
                for ch in &buf.channels {
                    w.write_all(&ch[i].to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
        }
    }

    w.flush().map_err(|e| e.to_string())
}

fn encode_with_ffmpeg(path: &Path, buf: &AudioBuffer, ext: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }

    let ch_str = buf.channels.len().to_string();
    let sr_str = buf.sample_rate.to_string();
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        &sr_str,
        "-ac",
        &ch_str,
        "-i",
        "pipe:0",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
    ]);
    if ext == "mp3" {
        cmd.args(["-b:a", "320k"]);
    } else if ext == "m4a" || ext == "aac" {
        cmd.args(["-b:a", "256k"]);
    }
    cmd.arg(path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn ffmpeg encoder: {e}"))?;

    {
        let stdin = child.stdin.as_mut().ok_or("Failed to open ffmpeg stdin")?;
        let mut w = BufWriter::with_capacity(65536, stdin);
        let frames = buf.channels[0].len();
        for i in 0..frames {
            for ch in &buf.channels {
                w.write_all(&ch[i].to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg encode failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}
