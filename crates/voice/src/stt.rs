//! Whisper transcription, Silero voice-activity detection and the live-preview passes,
//! moved from `experiments/voice-stt` (same tuning; replay its logs to compare).

use std::ops::Range;
use std::path::Path;

use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::{Error, RATE};

/// Load a ggml Whisper model (on the GPU through Vulkan).
pub(crate) fn load(model: &Path) -> Result<WhisperContext, Error> {
    whisper_rs::install_logging_hooks();
    WhisperContext::new_with_params(model, WhisperContextParameters::default()).map_err(|e| format!("cannot load {}: {e}", model.display()).into())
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
    /// The name used in session logs and `PCBCRAFT_VOICE_LANG`: `auto`, `en`, `ru` or `to-en`.
    pub fn code(self) -> &'static str {
        match self {
            Lang::Auto => "auto",
            Lang::English => "en",
            Lang::Russian => "ru",
            Lang::ToEnglish => "to-en",
        }
    }

    /// The language a [`Lang::code`] names, or `None` for an unknown code.
    pub fn parse(code: &str) -> Option<Lang> {
        [Lang::Auto, Lang::English, Lang::Russian, Lang::ToEnglish].into_iter().find(|l| l.code() == code)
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
struct Transcript {
    text: String,
    raw: String,
    no_speech: Vec<f32>,
    confidence: Vec<f32>,
}

/// Transcribe 16 kHz mono `audio` greedily as one segment, seeding the decoder with
/// `prompt`. Segments Whisper itself rates as likely silence are dropped, then [`clean`].
fn transcribe_full(ctx: &WhisperContext, audio: &[f32], prompt: &str, lang: Lang) -> Result<Transcript, Error> {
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
    // Keep the full 30 s encoder window: shrinking it made live passes over cut-off
    // speech loop, and on the GPU the full window is fast enough.
    let seconds = padded.len() as f32 / RATE as f32;
    // A dictated clip is one utterance. Cap its length at ~6 tokens per spoken second
    // so a repetition loop cannot run on.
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
            if segment.no_speech_probability() < 0.6 {
                text.push_str(&words);
            }
        }
    }
    Ok(Transcript { text: clean(&text), raw: raw.trim().to_owned(), no_speech, confidence })
}

/// What one transcription pass saw and decided; logged as one `events.jsonl` line.
pub(crate) struct Pass {
    audio_secs: f32,
    speech: Option<(f32, f32)>,
    raw: String,
    no_speech: Vec<f32>,
    confidence: Vec<f32>,
    /// "shown", "no speech", "unchanged", "empty", "loop" or "implausible: N words in S s".
    verdict: String,
    /// Confirmed words after this pass (for the final pass: the final text).
    pub(crate) committed: String,
    /// Words after the confirmed part that may still change.
    pub(crate) tail: String,
    secs: f32,
}

impl Pass {
    fn new(audio: &[f32], verdict: &str) -> Self {
        Self { audio_secs: secs(audio.len()), speech: None, raw: String::new(), no_speech: Vec::new(), confidence: Vec::new(), verdict: verdict.into(), committed: String::new(), tail: String::new(), secs: 0.0 }
    }

    /// True when the preview should show this pass's text.
    pub(crate) fn shown(&self) -> bool {
        self.verdict == "shown"
    }

    /// The log line for this pass, `t` seconds after recording started, in the
    /// experiment's format so `voice-stt --replay` reads it.
    pub(crate) fn json(&self, event: &str, t: f32) -> serde_json::Value {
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

pub(crate) fn secs(samples: usize) -> f32 {
    samples as f32 / RATE as f32
}

/// Live-preview state across passes (LocalAgreement-2): words two passes in a row
/// agree on become committed, and committed words are never taken back.
#[derive(Default)]
pub(crate) struct Live {
    lang: Lang,
    previous: Vec<String>,
    committed: Vec<String>,
    /// The samples the last Whisper pass covered, to skip repeating it.
    last_clip: Option<Range<usize>>,
}

impl Live {
    pub(crate) fn new(lang: Lang) -> Self {
        Self { lang, ..Self::default() }
    }

    /// Transcribe everything recorded so far (`audio`, from the recording's start) from
    /// the first speech onward and update the committed words. Passes with no speech,
    /// no text, a loop, or more words than the speech could hold leave the state as is.
    pub(crate) fn step(&mut self, whisper: &WhisperContext, vad: &mut Vad, audio: &[f32], prompt: &str) -> Result<Pass, Error> {
        let started = std::time::Instant::now();
        let mut pass = Pass::new(audio, "no speech");
        pass.committed = self.committed.join(" ");
        let Some(range) = vad.speech(audio)? else {
            pass.secs = started.elapsed().as_secs_f32();
            return Ok(pass);
        };
        pass.speech = Some((secs(range.start), secs(range.end)));
        // While someone is talking, take everything from the start of speech to the
        // newest sample so the tail keeps up. Once speech has ended (0.5 s of quiet),
        // take exactly the speech, as the final pass will: trailing silence changes
        // what Whisper hears.
        let ended = audio.len() - range.end > RATE as usize / 2;
        let clip = if ended { range.clone() } else { range.start..audio.len() };
        if ended && self.last_clip.as_ref() == Some(&clip) {
            pass.verdict = "unchanged".into();
            pass.secs = started.elapsed().as_secs_f32();
            return Ok(pass);
        }
        self.last_clip = Some(clip.clone());
        let transcript = transcribe_full(whisper, &audio[clip], prompt, self.lang)?;
        (pass.raw, pass.no_speech, pass.confidence) = (transcript.raw, transcript.no_speech, transcript.confidence);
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
/// `committed` holds the text, empty when no speech was heard.
pub(crate) fn final_pass(whisper: &WhisperContext, vad: &mut Vad, audio: &[f32], prompt: &str, lang: Lang) -> Result<Pass, Error> {
    let started = std::time::Instant::now();
    let mut pass = Pass::new(audio, "no speech");
    if let Some(range) = vad.speech(audio)? {
        pass.speech = Some((secs(range.start), secs(range.end)));
        let transcript = transcribe_full(whisper, &audio[range], prompt, lang)?;
        pass.verdict = if transcript.text.is_empty() { "empty".into() } else { "shown".into() };
        (pass.raw, pass.no_speech, pass.confidence, pass.committed) = (transcript.raw, transcript.no_speech, transcript.confidence, transcript.text);
    }
    pass.secs = started.elapsed().as_secs_f32();
    Ok(pass)
}

/// Drop Whisper's typical non-speech output: text with no letters or digits ("...",
/// "-"), bracketed tags ("[BLANK_AUDIO]", "(music)"), and stock phrases it invents
/// on silence. Returns the trimmed text, or "" when nothing real is left.
fn clean(text: &str) -> String {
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
/// syllables ("lalala", "hala"). Used only to reject utterances made entirely of such words.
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

/// Silero voice-activity detection (whisper.cpp's built-in VAD), used to skip
/// transcription when nobody is speaking and to cut leading and trailing silence.
pub(crate) struct Vad(whisper_rs::WhisperVadContext);

impl Vad {
    /// Load the Silero model on the CPU (it is tiny and keeps the GPU free for Whisper).
    pub(crate) fn load(model: &Path) -> Result<Self, Error> {
        let mut params = whisper_rs::WhisperVadContextParams::new();
        params.set_use_gpu(false);
        params.set_n_threads(2);
        let path = model.to_str().ok_or("VAD model path is not UTF-8")?;
        Ok(Self(whisper_rs::WhisperVadContext::new(path, params).map_err(|e| format!("cannot load {}: {e}", model.display()))?))
    }

    /// The sample range from the start of the first speech segment to the end of the
    /// last one in 16 kHz `audio`, padded by 0.2 s each side; `None` when there is no speech.
    fn speech(&mut self, audio: &[f32]) -> Result<Option<Range<usize>>, Error> {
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
        Ok((start < end).then_some(start..end))
    }
}

/// True when `words` loops: some 3-word phrase appears three or more times.
fn repeats(words: &[String]) -> bool {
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
