//! Audio input: decode files (WAV, MP3, FLAC, OGG) and record live input.

use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow};

/// A mono audio clip, ready for analysis.
#[derive(Clone, Debug)]
pub struct AudioClip {
    pub name: String,
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Channel count of the source before the mono mixdown.
    pub source_channels: usize,
}

impl AudioClip {
    pub fn duration(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate as f32
    }
}

/// Decode an audio file and mix it down to mono.
pub fn load_file(path: &Path) -> Result<AudioClip> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| anyhow!("unsupported audio format: {e}"))?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| anyhow!("file has no audio track"))?;
    let track_id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| anyhow!("audio track has no codec parameters"))?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(|e| anyhow!("no decoder for this file: {e}"))?;

    let mut mono = Vec::new();
    let mut interleaved: Vec<f32> = Vec::new();
    let mut sample_rate = 0u32;
    let mut channels = 0usize;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Error::IoError(_)) => break, // truncated file: keep what we have
            Err(e) => return Err(anyhow!("read error: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let spec = buf.spec();
                sample_rate = spec.rate();
                channels = spec.channels().count().max(1);
                interleaved.resize(buf.samples_interleaved(), 0.0);
                buf.copy_to_slice_interleaved(&mut interleaved);
                mix_to_mono(&interleaved, channels, &mut mono);
            }
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(anyhow!("decode error: {e}")),
        }
    }

    if mono.is_empty() || sample_rate == 0 {
        return Err(anyhow!("file contains no audio"));
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".into());
    Ok(AudioClip {
        name,
        samples: mono,
        sample_rate,
        source_channels: channels,
    })
}

fn mix_to_mono(interleaved: &[f32], channels: usize, out: &mut Vec<f32>) {
    let scale = 1.0 / channels as f32;
    out.extend(
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() * scale),
    );
}

/// A device the app can record from.
#[derive(Clone)]
pub struct InputChoice {
    pub label: String,
    device: cpal::Device,
    /// Record what an output device plays (Windows WASAPI loopback).
    loopback: bool,
}

/// All recording sources: on Windows, each output device as "system audio"
/// loopback first (default output on top), then the input devices (default
/// input on top).
pub fn list_inputs() -> Vec<InputChoice> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = cpal::default_host();
    let name = |d: &cpal::Device| {
        d.description()
            .map(|desc| desc.name().to_string())
            .or_else(|_| d.id().map(|id| id.to_string()))
            .unwrap_or_else(|_| "unknown device".into())
    };
    let default_name = host.default_input_device().map(|d| name(&d));
    let mut out = Vec::new();
    if let Ok(devs) = host.input_devices() {
        for d in devs {
            let n = name(&d);
            let label = if Some(&n) == default_name.as_ref() {
                format!("{n} (default)")
            } else {
                n
            };
            out.push(InputChoice { label, device: d, loopback: false });
        }
    }
    out.sort_by_key(|c| !c.label.ends_with("(default)"));
    if cfg!(target_os = "windows")
        && let Ok(devs) = host.output_devices()
    {
        // What the speakers play right now goes first: the usual way to
        // capture a song from a music app.
        let default_out = host.default_output_device().map(|d| name(&d));
        let mut sys: Vec<InputChoice> = devs
            .map(|d| {
                let n = name(&d);
                let tag = if Some(&n) == default_out.as_ref() { "default output, loopback" } else { "loopback" };
                InputChoice { label: format!("System audio: {n} ({tag})"), device: d, loopback: true }
            })
            .collect();
        sys.sort_by_key(|c| !c.label.contains("default output"));
        out.splice(0..0, sys);
    }
    out
}

/// Records an input device (mic, line-in) or system audio into memory.
pub struct LiveRecorder {
    stream: cpal::Stream,
    buffer: Arc<Mutex<Vec<f32>>>,
    pub sample_rate: u32,
    pub device_name: String,
}

impl LiveRecorder {
    pub fn start(choice: &InputChoice) -> Result<Self> {
        use cpal::SampleFormat;
        use cpal::traits::{DeviceTrait, StreamTrait};

        let device = &choice.device;
        let device_name = choice.label.clone();
        let supported = if choice.loopback {
            device.default_output_config()
        } else {
            device.default_input_config()
        }
        .map_err(|e| anyhow!("{device_name} has no usable config: {e}"))?;
        let sample_rate = supported.sample_rate();
        let channels = supported.channels() as usize;
        let format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();
        let buffer = Arc::new(Mutex::new(Vec::with_capacity(sample_rate as usize * 60)));

        let stream = match format {
            SampleFormat::F32 => build_stream::<f32>(device, &config, buffer.clone(), channels)?,
            SampleFormat::I16 => build_stream::<i16>(device, &config, buffer.clone(), channels)?,
            SampleFormat::I32 => build_stream::<i32>(device, &config, buffer.clone(), channels)?,
            SampleFormat::U16 => build_stream::<u16>(device, &config, buffer.clone(), channels)?,
            SampleFormat::I8 => build_stream::<i8>(device, &config, buffer.clone(), channels)?,
            other => return Err(anyhow!("unsupported input sample format {other}")),
        };
        stream.play().map_err(|e| anyhow!("cannot start input: {e}"))?;
        Ok(Self {
            stream,
            buffer,
            sample_rate,
            device_name,
        })
    }

    /// Throw away what was recorded so far and keep recording.
    pub fn reset(&self) {
        if let Ok(mut b) = self.buffer.lock() {
            b.clear();
        }
    }

    /// Seconds recorded so far.
    pub fn seconds(&self) -> f32 {
        self.buffer.lock().map(|b| b.len()).unwrap_or(0) as f32 / self.sample_rate as f32
    }

    /// Copy of the last `seconds` of audio, for a live waveform view.
    pub fn tail(&self, seconds: f32) -> Vec<f32> {
        let n = (seconds * self.sample_rate as f32) as usize;
        match self.buffer.lock() {
            Ok(b) => b[b.len().saturating_sub(n)..].to_vec(),
            Err(_) => Vec::new(),
        }
    }

    /// Stop recording and return the clip.
    pub fn stop(self) -> AudioClip {
        drop(self.stream);
        let samples = std::mem::take(&mut *self.buffer.lock().unwrap_or_else(|e| e.into_inner()));
        AudioClip {
            name: format!("Live: {}", self.device_name),
            samples,
            sample_rate: self.sample_rate,
            source_channels: 1,
        }
    }
}

fn build_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    buffer: Arc<Mutex<Vec<f32>>>,
    channels: usize,
) -> Result<cpal::Stream>
where
    T: cpal::SizedSample,
    f32: cpal::FromSample<T>,
{
    use cpal::traits::DeviceTrait;

    let channels = channels.max(1);
    let scale = 1.0 / channels as f32;
    device
        .build_input_stream(
            config.clone(),
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                if let Ok(mut b) = buffer.lock() {
                    b.extend(data.chunks_exact(channels).map(|frame| {
                        frame.iter().map(|s| s.to_sample::<f32>()).sum::<f32>() * scale
                    }));
                }
            },
            |err| eprintln!("audio input error: {err}"),
            None,
        )
        .map_err(|e| anyhow!("cannot open input stream: {e}"))
}
