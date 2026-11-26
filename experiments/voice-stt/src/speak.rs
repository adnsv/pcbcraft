//! Spoken replies: Kokoro-82M through sherpa-onnx (no espeak-ng since sherpa-onnx 2.0),
//! played on the default output device. Sentences are synthesized one after another on
//! a background thread while earlier ones play, so the first words come out quickly.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use sherpa_onnx::{GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig, OfflineTtsModelConfig};

use crate::Error;

/// English Kokoro v1.0 voices by speaker id (the pack's table follows the official
/// voices directory in alphabetical order; ids 28+ are other languages).
pub const VOICES: [&str; 28] = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah",
    "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
];

/// `af_heart`, the best-rated Kokoro voice.
pub const DEFAULT_VOICE: i32 = 3;

/// `%LOCALAPPDATA%\pcbcraft-voice\kokoro-int8-multi-lang-v1_0`, the sherpa-onnx Kokoro pack.
pub fn default_tts_dir() -> PathBuf {
    crate::default_model().with_file_name("kokoro-int8-multi-lang-v1_0")
}

/// Load Kokoro from a sherpa-onnx pack with the US English lexicon (misaki-derived).
fn load(dir: &Path) -> Result<OfflineTts, Error> {
    let file = |name: &str| Some(dir.join(name).to_string_lossy().into_owned());
    let config = OfflineTtsConfig {
        model: OfflineTtsModelConfig {
            kokoro: OfflineTtsKokoroModelConfig {
                model: file("model.int8.onnx"),
                voices: file("voices.bin"),
                tokens: file("tokens.txt"),
                // The lexicon picks the language; sherpa-onnx 2.x ignores `lang`.
                lexicon: file("lexicon-us-en.txt"),
                ..Default::default()
            },
            num_threads: 4,
            ..Default::default()
        },
        max_num_sentences: 1,
        ..Default::default()
    };
    OfflineTts::create(&config).ok_or_else(|| format!("cannot load Kokoro from {}", dir.display()).into())
}

/// Text-to-speech with a playback queue. Dropping it ends the worker thread once the
/// current text is done.
pub struct Speaker {
    tx: Sender<String>,
    /// Bumped by `stop`; text and audio from an older generation are dropped.
    generation: Arc<AtomicI32>,
    queue: Arc<Mutex<VecDeque<f32>>>,
    busy: Arc<AtomicBool>,
    /// Kokoro speaker id; read as each sentence is synthesized.
    pub voice: Arc<AtomicI32>,
    /// Seconds of synthesis for the first sentence of the last text, for the status line.
    pub first_audio: Arc<Mutex<Option<f32>>>,
}

impl Speaker {
    /// Load the model and open the output device on a background thread. Failures
    /// (missing model, no output device) are reported through `on_error`.
    pub fn start(dir: PathBuf, on_error: impl Fn(String) + Send + 'static) -> Self {
        let (tx, rx) = channel::<String>();
        let speaker = Self {
            tx,
            generation: Arc::new(AtomicI32::new(0)),
            queue: Arc::new(Mutex::new(VecDeque::new())),
            busy: Arc::new(AtomicBool::new(false)),
            voice: Arc::new(AtomicI32::new(DEFAULT_VOICE)),
            first_audio: Arc::new(Mutex::new(None)),
        };
        let (generation, queue, busy, voice, first_audio) =
            (speaker.generation.clone(), speaker.queue.clone(), speaker.busy.clone(), speaker.voice.clone(), speaker.first_audio.clone());
        std::thread::spawn(move || {
            let tts = match load(&dir) {
                Ok(tts) => tts,
                Err(e) => return on_error(e.to_string()),
            };
            // The stream lives on this thread (cpal streams are not Send everywhere).
            let (_stream, rate) = match open_output(queue.clone()) {
                Ok(out) => out,
                Err(e) => return on_error(format!("audio output: {e}")),
            };
            while let Ok(text) = rx.recv() {
                let started_in = generation.load(Ordering::Relaxed);
                busy.store(true, Ordering::Relaxed);
                let started = std::time::Instant::now();
                for (i, sentence) in sentences(&text).into_iter().enumerate() {
                    if generation.load(Ordering::Relaxed) != started_in {
                        break;
                    }
                    let config = GenerationConfig { sid: voice.load(Ordering::Relaxed), ..Default::default() };
                    let Some(audio) = tts.generate_with_config::<fn(&[f32], f32) -> bool>(&sentence, &config, None) else { continue };
                    let samples = resample_to(audio.samples(), audio.sample_rate() as u32, rate);
                    if i == 0 {
                        *first_audio.lock().unwrap() = Some(started.elapsed().as_secs_f32());
                    }
                    if generation.load(Ordering::Relaxed) == started_in {
                        queue.lock().unwrap().extend(samples);
                    }
                }
                busy.store(false, Ordering::Relaxed);
            }
        });
        speaker
    }

    /// Queue `text` to be spoken after anything already queued.
    pub fn say(&self, text: &str) {
        let _ = self.tx.send(speakable(text));
    }

    /// Stop talking now: clear queued audio and skip the rest of the current text.
    pub fn stop(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
        self.queue.lock().unwrap().clear();
    }

    /// True while text is being synthesized or audio is waiting to play.
    pub fn speaking(&self) -> bool {
        self.busy.load(Ordering::Relaxed) || !self.queue.lock().unwrap().is_empty()
    }
}

/// Open the default output device, playing mono samples from `queue` on every channel
/// (silence when it runs dry). Returns the stream, which must be kept alive, and its rate.
fn open_output(queue: Arc<Mutex<VecDeque<f32>>>) -> Result<(cpal::Stream, u32), Error> {
    let device = cpal::default_host().default_output_device().ok_or("no output device")?;
    let supported = device.default_output_config()?;
    let config = supported.config();
    let channels = config.channels as usize;
    let rate = config.sample_rate;
    let err = |e| eprintln!("output stream error: {e}");
    let stream = match supported.sample_format() {
        cpal::SampleFormat::F32 => device.build_output_stream(
            config,
            move |out: &mut [f32], _: &_| {
                let mut q = queue.lock().unwrap();
                for frame in out.chunks_mut(channels) {
                    frame.fill(q.pop_front().unwrap_or(0.0));
                }
            },
            err,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_output_stream(
            config,
            move |out: &mut [i16], _: &_| {
                let mut q = queue.lock().unwrap();
                for frame in out.chunks_mut(channels) {
                    frame.fill((q.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0) * i16::MAX as f32) as i16);
                }
            },
            err,
            None,
        )?,
        other => return Err(format!("unsupported output format {other:?}").into()),
    };
    stream.play()?;
    Ok((stream, rate))
}

/// Linear resampling between arbitrary rates; fine for speech playback.
fn resample_to(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let len = (input.len() as f64 / ratio) as usize;
    (0..len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let j = pos as usize;
            let a = input[j];
            let b = *input.get(j + 1).unwrap_or(&a);
            a + (b - a) * (pos - j as f64) as f32
        })
        .collect()
}

/// Remove markup that should not be read aloud (backticks, emphasis, headings, list
/// bullets) and end each line as a sentence.
fn speakable(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let line = line.trim().trim_start_matches(['-', '*', '•']).trim();
        let line: String = line.chars().filter(|c| !matches!(c, '`' | '*' | '_' | '#')).collect();
        if line.is_empty() {
            continue;
        }
        out.push_str(&line);
        if !line.ends_with(['.', '!', '?', ':', ';']) {
            out.push('.');
        }
        out.push(' ');
    }
    out.trim().to_owned()
}

/// Split text into sentences at `.`, `!` or `?` followed by whitespace (so "4.7" stays whole).
fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        current.push(c);
        if matches!(c, '.' | '!' | '?') && chars.peek().is_none_or(|n| n.is_whitespace()) {
            if current.chars().any(char::is_alphanumeric) {
                out.push(current.trim().to_owned());
            }
            current.clear();
        }
    }
    if current.chars().any(char::is_alphanumeric) {
        out.push(current.trim().to_owned());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences_but_not_decimals() {
        assert_eq!(sentences("Change C3 to 4.7 uF. Done! Next?"), ["Change C3 to 4.7 uF.", "Done!", "Next?"]);
    }

    #[test]
    fn strips_markup_and_bullets() {
        assert_eq!(speakable("- Use `R5`.\n- **Bold** item"), "Use R5. Bold item.");
    }
}
