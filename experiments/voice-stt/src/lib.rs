//! Throwaway experiment: local Whisper dictation with hints drawn from a project.
//! Shared by the `voice-stt` command line and the `voice-gui` window.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

pub mod speak;

/// Whisper's input sample rate.
pub const RATE: u32 = 16_000;

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// `%LOCALAPPDATA%\pcbcraft-voice\ggml-large-v3-turbo-q5_0.bin`, where the experiment keeps its model.
pub fn default_model() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_default();
    base.join("pcbcraft-voice").join("ggml-large-v3-turbo-q5_0.bin")
}

/// The unpacked sensor-node example in this checkout.
pub fn default_hints() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/sensor-node")
}

/// Load a ggml Whisper model (on the GPU when built with the `vulkan` feature).
pub fn load(model: &Path) -> Result<WhisperContext, Error> {
    whisper_rs::install_logging_hooks();
    WhisperContext::new_with_params(model, WhisperContextParameters::default()).map_err(|e| format!("cannot load {}: {e}", model.display()).into())
}

/// Run one greedy English transcription of 16 kHz mono `audio`, seeding the decoder
/// with `prompt`, and return the cleaned text.
pub fn transcribe(ctx: &WhisperContext, audio: &[f32], prompt: &str) -> Result<String, Error> {
    Ok(transcribe_full(ctx, audio, prompt, Lang::English)?.text)
}

/// Which language Whisper writes. Forcing English on other speech makes Whisper
/// translate it, which `ToEnglish` asks for explicitly.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Lang {
    /// Detect the spoken language and write in it.
    Auto,
    #[default]
    English,
    Russian,
    /// Detect the spoken language and write an English translation.
    ToEnglish,
}

impl Lang {
    pub const ALL: [Lang; 4] = [Lang::Auto, Lang::English, Lang::Russian, Lang::ToEnglish];

    pub fn label(self) -> &'static str {
        match self {
            Lang::Auto => "Auto (as spoken)",
            Lang::English => "English",
            Lang::Russian => "Russian",
            Lang::ToEnglish => "Any → English",
        }
    }

    /// The name used in session logs; [`Lang::parse`] reads it back.
    pub fn code(self) -> &'static str {
        match self {
            Lang::Auto => "auto",
            Lang::English => "en",
            Lang::Russian => "ru",
            Lang::ToEnglish => "to-en",
        }
    }

    pub fn parse(code: &str) -> Option<Lang> {
        Lang::ALL.into_iter().find(|l| l.code() == code)
    }

    fn apply(self, params: &mut FullParams) {
        let (language, translate) = match self {
            Lang::Auto => ("auto", false),
            Lang::English => ("en", false),
            Lang::Russian => ("ru", false),
            Lang::ToEnglish => ("auto", true),
        };
        params.set_language(Some(language));
        params.set_translate(translate);
    }
}

/// One Whisper run: the cleaned text plus what it was cleaned from, for the log.
pub struct Transcript {
    pub text: String,
    /// All segment text as Whisper produced it, before any filtering.
    pub raw: String,
    /// Whisper's no-speech probability per segment.
    pub no_speech: Vec<f32>,
    /// Mean probability of the text tokens per segment (special tokens excluded).
    pub confidence: Vec<f32>,
}

/// Like [`transcribe`], but also returns the raw segment text and no-speech scores.
pub fn transcribe_full(ctx: &WhisperContext, audio: &[f32], prompt: &str, lang: Lang) -> Result<Transcript, Error> {
    let mut state = ctx.create_state()?;
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    lang.apply(&mut params);
    params.set_n_threads(threads());
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_no_timestamps(true);
    if !prompt.is_empty() {
        params.set_initial_prompt(prompt);
    }
    // Whisper needs at least one second; pad short clips with silence.
    let mut padded = audio.to_vec();
    padded.resize(padded.len().max(RATE as usize + RATE as usize / 10), 0.0);
    // The encoder runs a fixed 30 s window (1500 frames, 50 per second), so a short clip
    // costs as much as a long one. Shrinking it to the clip is ~3x faster on a CPU, but
    // live passes over cut-off speech then loop ("Move R, Move R, ..."); replaying a
    // session showed none with the full window. On the GPU the full window is fast
    // enough, so shrinking is opt-in with VOICE_SHORT_CTX.
    let seconds = padded.len() as f32 / RATE as f32;
    if std::env::var_os("VOICE_SHORT_CTX").is_some() {
        let frames = (seconds * 50.0) as i32 + 128;
        params.set_audio_ctx(frames.min(1500));
    }
    // A dictated clip is one utterance. Treat it as one segment and cap its length at
    // a generous ~6 tokens per spoken second, so a repetition loop cannot run on.
    params.set_single_segment(true);
    params.set_max_tokens((seconds * 6.0) as i32 + 16);
    params.set_suppress_nst(true);
    state.full(params, &padded)?;
    let (mut text, mut raw, mut no_speech, mut confidence) = (String::new(), String::new(), Vec::new(), Vec::new());
    for i in 0..state.full_n_segments() {
        if let Some(segment) = state.get_segment(i) {
            let words = segment.to_str_lossy()?;
            raw.push_str(&words);
            no_speech.push(segment.no_speech_probability());
            let probs: Vec<f32> = (0..segment.n_tokens())
                .filter_map(|j| segment.get_token(j))
                .filter(|t| t.to_str_lossy().is_ok_and(|s| !s.starts_with("[_") && !s.starts_with("<|")))
                .map(|t| t.token_probability())
                .collect();
            confidence.push(if probs.is_empty() { 0.0 } else { probs.iter().sum::<f32>() / probs.len() as f32 });
            // Whisper's own "this was silence" estimate; weak alone, cheap as a backstop.
            if segment.no_speech_probability() < 0.6 {
                text.push_str(&words);
            }
        }
    }
    Ok(Transcript { text: clean(&text), raw: raw.trim().to_owned(), no_speech, confidence })
}

/// What one transcription pass saw and decided; logged as one `events.jsonl` line.
pub struct Pass {
    /// Audio available to this pass, in seconds from the start of the recording.
    pub audio_secs: f32,
    /// Speech found by the VAD, in seconds; `None` when it heard none.
    pub speech: Option<(f32, f32)>,
    pub raw: String,
    pub no_speech: Vec<f32>,
    pub confidence: Vec<f32>,
    /// "shown", "no speech", "empty", "loop" or "implausible: N words in S s".
    pub verdict: String,
    /// Confirmed words after this pass (for the final pass: the final text).
    pub committed: String,
    /// Words after the confirmed part that may still change.
    pub tail: String,
    /// Wall time of VAD plus Whisper for this pass.
    pub secs: f32,
}

impl Pass {
    /// True when the window should show this pass's text.
    pub fn shown(&self) -> bool {
        self.verdict == "shown"
    }

    /// The log line for this pass, `t` seconds after recording started.
    pub fn json(&self, event: &str, t: f32) -> serde_json::Value {
        serde_json::json!({
            "t": round(t), "event": event, "audio": round(self.audio_secs),
            "speech": self.speech.map(|(a, b)| [round(a), round(b)]), "verdict": self.verdict,
            "raw": self.raw, "no_speech": self.no_speech.iter().map(|p| round(*p)).collect::<Vec<_>>(),
            "conf": self.confidence.iter().map(|p| round(*p)).collect::<Vec<_>>(),
            "committed": self.committed, "tail": self.tail, "secs": round(self.secs),
        })
    }
}

fn round(x: f32) -> f64 {
    (x as f64 * 1000.0).round() / 1000.0
}

fn secs(samples: usize) -> f32 {
    samples as f32 / RATE as f32
}

/// Live-preview state across passes (LocalAgreement-2): words two passes in a row
/// agree on become committed, and committed words are never taken back.
#[derive(Default)]
pub struct Live {
    lang: Lang,
    previous: Vec<String>,
    committed: Vec<String>,
    /// The samples the last Whisper pass covered, to skip repeating it.
    last_clip: Option<std::ops::Range<usize>>,
}

impl Live {
    pub fn new(lang: Lang) -> Self {
        Self { lang, ..Self::default() }
    }

    /// Transcribe everything recorded so far (`audio`, from the recording's start) from
    /// the first speech onward and update the committed words. Passes with no speech,
    /// no text, a loop, or more words than the speech could hold leave the state as is.
    pub fn step(&mut self, whisper: &WhisperContext, vad: &mut Vad, audio: &[f32], prompt: &str) -> Result<Pass, Error> {
        let started = std::time::Instant::now();
        let mut pass = Pass { audio_secs: secs(audio.len()), speech: None, raw: String::new(), no_speech: Vec::new(), confidence: Vec::new(), verdict: String::new(), committed: self.committed.join(" "), tail: String::new(), secs: 0.0 };
        let Some(range) = vad.speech(audio)? else {
            pass.verdict = "no speech".into();
            pass.secs = started.elapsed().as_secs_f32();
            return Ok(pass);
        };
        pass.speech = Some((secs(range.start), secs(range.end)));
        // While someone is talking, take everything from the start of speech to the
        // newest sample so the tail keeps up. Once speech has ended (0.5 s of quiet),
        // take exactly the speech, as the final pass will: trailing silence changes
        // what Whisper hears (a session showed "HALALALA" turning into "Alia alia."
        // until the final pass). An unchanged range needs no new pass.
        let ended = audio.len() - range.end > RATE as usize / 2;
        let clip = if ended { range.clone() } else { range.start..audio.len() };
        if ended && self.last_clip.as_ref() == Some(&clip) {
            pass.verdict = "unchanged".into();
            pass.secs = started.elapsed().as_secs_f32();
            return Ok(pass);
        }
        self.last_clip = Some(clip.clone());
        let transcript = transcribe_full(whisper, &audio[clip], prompt, self.lang)?;
        pass.raw = transcript.raw;
        pass.no_speech = transcript.no_speech;
        pass.confidence = transcript.confidence;
        let words: Vec<String> = transcript.text.split_whitespace().map(str::to_owned).collect();
        let speech_secs = secs(range.end - range.start);
        // People say at most ~4 words a second; more, or a loop, is invented.
        pass.verdict = if words.is_empty() {
            "empty".into()
        } else if repeats(&words) {
            "loop".into()
        } else if words.len() as f32 > speech_secs * 4.5 + 3.0 {
            format!("implausible: {} words in {speech_secs:.1} s", words.len())
        } else {
            "shown".into()
        };
        if pass.shown() {
            let agreed = words.iter().zip(&self.previous).take_while(|(a, b)| a == b).count();
            if agreed > self.committed.len() && words.starts_with(&self.committed) {
                self.committed = words[..agreed].to_vec();
            }
            pass.committed = self.committed.join(" ");
            pass.tail = words.get(self.committed.len()..).unwrap_or_default().join(" ");
            self.previous = words;
        }
        pass.secs = started.elapsed().as_secs_f32();
        Ok(pass)
    }
}

/// The final pass over a whole recording: VAD-trimmed to the speech, no agreement.
pub fn final_pass(whisper: &WhisperContext, vad: &mut Vad, audio: &[f32], prompt: &str, lang: Lang) -> Result<Pass, Error> {
    let started = std::time::Instant::now();
    let mut pass = Pass { audio_secs: secs(audio.len()), speech: None, raw: String::new(), no_speech: Vec::new(), confidence: Vec::new(), verdict: "no speech".into(), committed: String::new(), tail: String::new(), secs: 0.0 };
    if let Some(range) = vad.speech(audio)? {
        pass.speech = Some((secs(range.start), secs(range.end)));
        let transcript = transcribe_full(whisper, &audio[range], prompt, lang)?;
        pass.verdict = if transcript.text.is_empty() { "empty".into() } else { "shown".into() };
        (pass.raw, pass.no_speech, pass.confidence, pass.committed) = (transcript.raw, transcript.no_speech, transcript.confidence, transcript.text);
    }
    pass.secs = started.elapsed().as_secs_f32();
    Ok(pass)
}

/// `experiments/voice-stt/logs`, where each session gets a folder.
pub fn logs_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("logs")
}

/// One session's `events.jsonl` and `audio.wav`, in `logs/<local date-time>/`.
pub struct SessionLog {
    pub dir: PathBuf,
    file: std::fs::File,
}

impl SessionLog {
    /// Create the session folder and write the `start` event with `meta` merged in.
    pub fn create(meta: serde_json::Value) -> Result<Self, Error> {
        let dir = logs_dir().join(chrono::Local::now().format("%Y%m%d-%H%M%S").to_string());
        std::fs::create_dir_all(&dir)?;
        let mut log = Self { file: std::fs::File::create(dir.join("events.jsonl"))?, dir };
        let mut start = serde_json::json!({ "t": 0.0, "event": "start" });
        if let (Some(start), serde_json::Value::Object(meta)) = (start.as_object_mut(), meta) {
            start.extend(meta);
        }
        log.write(&start);
        Ok(log)
    }

    /// Append one event line; logging failures are ignored so they never stop dictation.
    pub fn write(&mut self, event: &serde_json::Value) {
        use std::io::Write;
        let _ = writeln!(self.file, "{event}");
    }

    /// Save the recording next to the events.
    pub fn save_audio(&self, audio: &[f32]) {
        let _ = write_wav(&self.dir.join("audio.wav"), audio);
    }
}

/// Drop Whisper's typical non-speech output: text with no letters or digits ("...",
/// "-"), bracketed tags ("[BLANK_AUDIO]", "(music)"), and stock phrases it invents
/// on silence. Returns the trimmed text, or "" when nothing real is left.
pub fn clean(text: &str) -> String {
    const INVENTED: &[&str] = &["thank you", "thanks for watching", "thank you for watching", "you", "bye", "subtitles by the amara.org community"];
    let mut kept = String::new();
    let mut depth = 0;
    for c in text.chars() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' if depth > 0 => depth -= 1,
            _ if depth == 0 => kept.push(c),
            _ => {}
        }
    }
    let kept = kept.split_whitespace().collect::<Vec<_>>().join(" ");
    let bare: String = kept.chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect::<String>().to_lowercase();
    let words: Vec<&str> = bare.split_whitespace().collect();
    if words.is_empty() || INVENTED.contains(&words.join(" ").as_str()) || words.iter().all(|w| sound_word(w)) { String::new() } else { kept }
}

/// True for what Whisper writes when it hears a non-speech vocal sound: named sounds
/// ("cough", "sigh"), fillers ("uh", "hmm"), and words built only from sung or babbled
/// syllables ("lalala", "hala", "alia"). Used only to reject utterances made entirely
/// of such words, so a sentence that mentions a cough is kept.
fn sound_word(word: &str) -> bool {
    const NAMED: &[&str] = &[
        "cough", "coughs", "coughing", "sneeze", "sneezes", "laugh", "laughs", "laughing", "laughter", "sigh", "sighs", "sniff",
        "sniffs", "clap", "claps", "clapping", "applause", "music", "noise", "breath", "breathing", "ahem", "whistle", "whistling",
        "hum", "humming", "uh", "um", "umm", "hmm", "mhm", "mm", "mmm", "er", "erm",
    ];
    const SYLLABLES: &[&str] = &["la", "li", "lo", "ha", "na", "da", "ta", "ya", "ah", "oh", "uh", "a", "o", "m", "h"];
    // Can `rest` be split entirely into babble syllables?
    fn babble(rest: &str) -> bool {
        rest.is_empty() || SYLLABLES.iter().any(|s| rest.strip_prefix(s).is_some_and(babble))
    }
    NAMED.contains(&word) || (word.chars().all(|c| c.is_ascii_alphabetic()) && babble(word))
}

/// `%LOCALAPPDATA%\pcbcraft-voice\ggml-silero-v5.1.2.bin`, the Silero voice-activity model.
pub fn default_vad_model() -> PathBuf {
    default_model().with_file_name("ggml-silero-v5.1.2.bin")
}

/// Silero voice-activity detection (whisper.cpp's built-in VAD), used to skip
/// transcription when nobody is speaking and to cut leading and trailing silence.
pub struct Vad(whisper_rs::WhisperVadContext);

impl Vad {
    /// Load the Silero model on the CPU (it is tiny and keeps the GPU free for Whisper).
    pub fn load(model: &Path) -> Result<Self, Error> {
        let mut params = whisper_rs::WhisperVadContextParams::new();
        params.set_use_gpu(false);
        params.set_n_threads(2);
        let path = model.to_str().ok_or("VAD model path is not UTF-8")?;
        Ok(Self(whisper_rs::WhisperVadContext::new(path, params).map_err(|e| format!("cannot load {}: {e}", model.display()))?))
    }

    /// The sample range from the start of the first speech segment to the end of the
    /// last one in 16 kHz `audio`, padded by 0.2 s each side; `None` when there is no speech.
    pub fn speech(&mut self, audio: &[f32]) -> Result<Option<std::ops::Range<usize>>, Error> {
        let mut params = whisper_rs::WhisperVadParams::new();
        params.set_threshold(0.5);
        params.set_min_speech_duration(250);
        params.set_min_silence_duration(300);
        params.set_speech_pad(200);
        let segments = self.0.segments_from_samples(params, audio)?;
        let n = segments.num_segments();
        if n == 0 {
            return Ok(None);
        }
        // Timestamps are in centiseconds.
        let at = |cs: f32| ((cs / 100.0 * RATE as f32) as usize).min(audio.len());
        let start = segments.get_segment_start_timestamp(0).map_or(0, at);
        let end = segments.get_segment_end_timestamp(n - 1).map_or(audio.len(), at);
        Ok((start < end).then(|| start..end))
    }
}

/// True when `words` loops: some 3-word phrase appears three or more times.
pub fn repeats(words: &[String]) -> bool {
    let mut seen = std::collections::HashMap::new();
    words.windows(3).any(|w| {
        let count = seen.entry(w.join(" ").to_lowercase()).or_insert(0);
        *count += 1;
        *count >= 3
    })
}

/// Worker threads for Whisper: `VOICE_THREADS`, else half the logical CPUs (physical cores).
fn threads() -> i32 {
    std::env::var("VOICE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).max(1) as i32))
}

/// Captured mono samples at the device rate, shared between the audio callback and readers.
#[derive(Clone)]
pub struct Tape {
    samples: Arc<Mutex<Vec<f32>>>,
    rate: u32,
}

impl Tape {
    /// Everything captured so far, resampled to 16 kHz.
    pub fn snapshot(&self) -> Vec<f32> {
        resample(&self.samples.lock().unwrap(), self.rate)
    }

    /// Root-mean-square level of the last 50 ms, for a level meter.
    pub fn level(&self) -> f32 {
        let samples = self.samples.lock().unwrap();
        let tail = &samples[samples.len().saturating_sub(self.rate as usize / 20)..];
        if tail.is_empty() { 0.0 } else { (tail.iter().map(|s| s * s).sum::<f32>() / tail.len() as f32).sqrt() }
    }
}

/// A recording from the default input device; capture stops when it is dropped.
pub struct Recorder {
    _stream: cpal::Stream,
    pub tape: Tape,
    pub device: String,
}

impl Recorder {
    /// Open the default input device and start capturing (F32 or I16 devices only).
    pub fn start() -> Result<Self, Error> {
        let device = cpal::default_host().default_input_device().ok_or("no input device")?;
        let supported = device.default_input_config()?;
        let config = supported.config();
        let channels = config.channels as usize;
        let tape = Tape { samples: Arc::new(Mutex::new(Vec::new())), rate: config.sample_rate };
        let sink = tape.samples.clone();
        let push = move |data: &mut dyn Iterator<Item = f32>| {
            let mut out = sink.lock().unwrap();
            let mut frame = Vec::with_capacity(channels);
            for s in data {
                frame.push(s);
                if frame.len() == channels {
                    out.push(frame.iter().sum::<f32>() / channels as f32);
                    frame.clear();
                }
            }
        };
        let err = |e| eprintln!("stream error: {e}");
        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(config, move |d: &[f32], _: &_| push(&mut d.iter().copied()), err, None)?,
            cpal::SampleFormat::I16 => device.build_input_stream(config, move |d: &[i16], _: &_| push(&mut d.iter().map(|&s| s as f32 / 32768.0)), err, None)?,
            other => return Err(format!("unsupported sample format {other:?}").into()),
        };
        stream.play()?;
        let name = device.description().map(|d| d.name().to_owned()).unwrap_or_default();
        Ok(Self { _stream: stream, device: format!("{name}, {} Hz, {channels} ch", tape.rate), tape })
    }
}

/// Linear resampling to 16 kHz; good enough for speech in an experiment.
pub fn resample(input: &[f32], from: u32) -> Vec<f32> {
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
pub fn write_wav(path: &Path, audio: &[f32]) -> Result<(), Error> {
    let spec = hound::WavSpec { channels: 1, sample_rate: RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in audio {
        writer.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

/// Read a mono or multi-channel 16-bit/float WAV and return 16 kHz mono samples.
pub fn read_wav(path: &Path) -> Result<Vec<f32>, Error> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => reader.samples::<i16>().map(|s| s.map(|s| s as f32 / 32768.0)).collect::<Result<_, _>>()?,
    };
    let channels = spec.channels as usize;
    let mono: Vec<f32> = samples.chunks(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect();
    Ok(resample(&mono, spec.sample_rate))
}

/// Build Whisper's initial prompt from an unpacked project directory: part references,
/// then values, then single-word names (nets, pins), written as punctuated sentences
/// because Whisper copies the prompt's style.
pub fn hint_prompt(dir: &Path) -> Result<String, Error> {
    let mut words = Words::default();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(path) = stack.pop() {
        if path.is_dir() {
            let mut entries: Vec<_> = std::fs::read_dir(&path)?.filter_map(|e| e.ok().map(|e| e.path())).collect();
            entries.sort();
            stack.extend(entries.into_iter().rev());
        } else if path.extension().is_some_and(|e| e == "json") {
            let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
            collect(&json, &mut words);
        }
    }
    // Whisper keeps only the last ~224 prompt tokens; stay well under that.
    let mut prompt = String::from("We are editing a circuit board in PCBCraft.");
    for (lead, list) in [(" The parts are ", &words.parts), (" Values include ", &words.values), (" Nets and pins include ", &words.names)] {
        let mut sentence = String::new();
        for word in list.iter() {
            if prompt.len() + sentence.len() + word.len() > 500 {
                break;
            }
            sentence.push_str(if sentence.is_empty() { lead } else { ", " });
            sentence.push_str(word);
        }
        if !sentence.is_empty() {
            prompt.push_str(&sentence);
            prompt.push('.');
        }
    }
    Ok(prompt)
}

/// Hint vocabulary by kind, each in first-seen order without duplicates.
#[derive(Default)]
struct Words {
    parts: Vec<String>,
    values: Vec<String>,
    names: Vec<String>,
}

/// Walk `value` and file short `reference`/`value` strings and whitespace-free `name`
/// strings (skipping layer names, IDs and long labels) into `words`.
fn collect(value: &serde_json::Value, words: &mut Words) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, v) in map {
                if let Some(s) = v.as_str().map(str::trim) {
                    let list = match key.as_str() {
                        "reference" => Some(&mut words.parts),
                        "value" if !s.contains('·') => Some(&mut words.values),
                        "name" if !s.contains(char::is_whitespace) => Some(&mut words.names),
                        _ => None,
                    };
                    let useful = !s.is_empty() && s.len() <= 16 && !s.contains("pcbcraft") && !looks_like_id(s);
                    if let Some(list) = list.filter(|_| useful) {
                        if !list.iter().any(|w| w == s) {
                            list.push(s.to_owned());
                        }
                    }
                }
                collect(v, words);
            }
        }
        serde_json::Value::Array(items) => items.iter().for_each(|v| collect(v, words)),
        _ => {}
    }
}

fn looks_like_id(s: &str) -> bool {
    s.len() >= 12 && s.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
}

#[cfg(test)]
mod tests {
    use super::clean;

    #[test]
    fn drops_utterances_made_only_of_sounds() {
        for noise in ["Cough, Cough, Cough, Cough.", "Hala hala.", "HALALALA", "Oh la la la.", "Alia alia.", "Uh...", "Hmm.", "(coughs)", "...", "Thank you."] {
            assert_eq!(clean(noise), "", "{noise}");
        }
    }

    #[test]
    fn keeps_real_speech_even_when_it_mentions_sounds() {
        for speech in ["Done.", "Sorry.", "No.", "Hi.", "Yes", "This coughing, yeah, I was making that noise.", "I said Lala.", "Move R5 to U2.", "Да, понятно."] {
            assert_eq!(clean(speech), speech, "{speech}");
        }
    }
}
