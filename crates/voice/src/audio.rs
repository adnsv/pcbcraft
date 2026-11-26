//! Microphone capture and 16 kHz conversion.

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::{Error, RATE};

/// Captured mono samples at the device rate, shared between the audio callback and readers.
#[derive(Clone)]
pub(crate) struct Tape {
    samples: Arc<Mutex<Vec<f32>>>,
    rate: u32,
}

impl Tape {
    /// Lock the samples; a panic in the audio callback leaves them usable.
    fn lock(&self) -> MutexGuard<'_, Vec<f32>> {
        self.samples.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Everything captured so far, resampled to 16 kHz.
    pub(crate) fn snapshot(&self) -> Vec<f32> {
        resample(&self.lock(), self.rate)
    }

    /// Root-mean-square level of the last 50 ms, for a level meter; 0 before any audio.
    pub(crate) fn level(&self) -> f32 {
        let samples = self.lock();
        let tail = &samples[samples.len().saturating_sub(self.rate as usize / 20)..];
        if tail.is_empty() { 0.0 } else { (tail.iter().map(|s| s * s).sum::<f32>() / tail.len() as f32).sqrt() }
    }
}

/// A recording from the default input device; capture stops when it is dropped.
pub(crate) struct Recorder {
    _stream: cpal::Stream,
    pub(crate) tape: Tape,
    /// Device name, rate and channel count, for the log.
    pub(crate) device: String,
}

impl Recorder {
    /// Open the default input device and start capturing, mixing channels to mono.
    /// Fails when there is no input device or it delivers neither F32 nor I16 samples.
    pub(crate) fn start() -> Result<Self, Error> {
        let device = cpal::default_host().default_input_device().ok_or("no input device")?;
        let supported = device.default_input_config()?;
        let config = supported.config();
        let channels = config.channels as usize;
        let tape = Tape { samples: Arc::new(Mutex::new(Vec::new())), rate: config.sample_rate };
        let sink = tape.clone();
        let push = move |data: &mut dyn Iterator<Item = f32>| {
            let mut out = sink.lock();
            let mut frame = Vec::with_capacity(channels);
            for s in data {
                frame.push(s);
                if frame.len() == channels {
                    out.push(frame.iter().sum::<f32>() / channels as f32);
                    frame.clear();
                }
            }
        };
        let err = |e| log_error(&format!("microphone stream error: {e}"));
        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(config, move |d: &[f32], _: &_| push(&mut d.iter().copied()), err, None)?,
            cpal::SampleFormat::I16 => {
                device.build_input_stream(config, move |d: &[i16], _: &_| push(&mut d.iter().map(|&s| s as f32 / 32768.0)), err, None)?
            }
            other => return Err(format!("unsupported sample format {other:?}").into()),
        };
        stream.play()?;
        let name = device.description().map(|d| d.name().to_owned()).unwrap_or_default();
        Ok(Self { _stream: stream, device: format!("{name}, {} Hz, {channels} ch", tape.rate), tape })
    }
}

fn log_error(message: &str) {
    eprintln!("pcbcraft-voice: {message}");
}

/// Linear resampling to 16 kHz; adequate for speech.
pub(crate) fn resample(input: &[f32], from: u32) -> Vec<f32> {
    if from == RATE || input.is_empty() {
        return input.to_vec();
    }
    let ratio = from as f64 / RATE as f64;
    let len = (input.len() as f64 / ratio) as usize;
    (0..len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let j = pos as usize;
            let frac = (pos - j as f64) as f32;
            let a = input[j];
            let b = *input.get(j + 1).unwrap_or(&a);
            a + (b - a) * frac
        })
        .collect()
}

/// Save 16 kHz mono samples as a 16-bit WAV.
pub(crate) fn write_wav(path: &Path, audio: &[f32]) -> Result<(), Error> {
    let spec = hound::WavSpec { channels: 1, sample_rate: RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in audio {
        writer.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}
