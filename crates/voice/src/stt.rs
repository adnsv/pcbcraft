//! The live-preview passes and the final pass over a recording, transcribed by a local
//! whisper.cpp server (see [`crate::server`]). The tuning comes from `experiments/voice-stt`.

use std::ops::Range;

use crate::server::{Server, Transcript};
use crate::{Error, RATE};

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

    /// The server's `language` field and whether to translate into English.
    pub(crate) fn fields(self) -> (&'static str, bool) {
        match self {
            Lang::Auto => ("auto", false),
            Lang::English => ("en", false),
            Lang::Russian => ("ru", false),
            Lang::ToEnglish => ("auto", true),
        }
    }
}

/// Transcribe `audio` and drop what [`clean`] rejects. Segments Whisper itself rates as
/// likely silence are left out of the text but kept in `raw` for the log.
fn transcribe(server: &Server, audio: &[f32], prompt: &str, lang: Lang) -> Result<Transcript, Error> {
    let mut transcript = server.transcribe(audio, prompt, lang, false)?;
    transcript.text = clean(&transcript.text);
    Ok(transcript)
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
        Self {
            audio_secs: secs(audio.len()),
            speech: None,
            raw: String::new(),
            no_speech: Vec::new(),
            confidence: Vec::new(),
            verdict: verdict.into(),
            committed: String::new(),
            tail: String::new(),
            secs: 0.0,
        }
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
    pub(crate) fn step(&mut self, server: &Server, audio: &[f32], prompt: &str) -> Result<Pass, Error> {
        let started = std::time::Instant::now();
        let mut pass = Pass::new(audio, "no speech");
        pass.committed = self.committed.join(" ");
        let Some(range) = speech(audio) else {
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
        let transcript = transcribe(server, &audio[clip], prompt, self.lang)?;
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

/// The final pass over a whole recording, trimmed to the speech, with the server's own
/// voice detection on when it has a model for it. No agreement. `committed` holds the
/// text, empty when no speech was heard.
pub(crate) fn final_pass(server: &Server, audio: &[f32], prompt: &str, lang: Lang) -> Result<Pass, Error> {
    let started = std::time::Instant::now();
    let mut pass = Pass::new(audio, "no speech");
    if let Some(range) = speech(audio) {
        pass.speech = Some((secs(range.start), secs(range.end)));
        let mut transcript = server.transcribe(&audio[range], prompt, lang, true)?;
        transcript.text = clean(&transcript.text);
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
        "cough",
        "coughs",
        "coughing",
        "sneeze",
        "sneezes",
        "laugh",
        "laughs",
        "laughing",
        "laughter",
        "sigh",
        "sighs",
        "sniff",
        "sniffs",
        "clap",
        "claps",
        "clapping",
        "applause",
        "music",
        "noise",
        "breath",
        "breathing",
        "ahem",
        "whistle",
        "whistling",
        "hum",
        "humming",
        "uh",
        "um",
        "umm",
        "hmm",
        "mhm",
        "mm",
        "mmm",
        "er",
        "erm",
    ];
    const SYLLABLES: &[&str] = &["la", "li", "lo", "ha", "na", "da", "ta", "ya", "ah", "oh", "uh", "a", "o", "m", "h"];
    // Can `rest` be split entirely into babble syllables?
    fn babble(rest: &str) -> bool {
        rest.is_empty() || SYLLABLES.iter().any(|s| rest.strip_prefix(s).is_some_and(babble))
    }
    NAMED.contains(&word) || (word.chars().all(|c| c.is_ascii_alphabetic()) && babble(word))
}

/// Where speech is in 16 kHz `audio`: from the first to the last loud 30 ms frame, padded
/// by 0.2 s each side, or `None` when fewer than 0.25 s of frames are loud. A frame is loud
/// above four times the clip's quiet level (its 20th-percentile frame), and never below a
/// floor that keeps a silent microphone's hiss out. Used to skip live passes over silence
/// and to trim silence before transcribing; the server's own voice detection refines the
/// final pass.
pub(crate) fn speech(audio: &[f32]) -> Option<Range<usize>> {
    const FRAME: usize = RATE as usize * 30 / 1000;
    const PAD: usize = RATE as usize / 5;
    let levels: Vec<f32> = audio.chunks(FRAME).map(|f| (f.iter().map(|s| s * s).sum::<f32>() / f.len() as f32).sqrt()).collect();
    let mut sorted = levels.clone();
    sorted.sort_by(f32::total_cmp);
    let quiet = sorted.get(sorted.len() / 5).copied()?;
    let threshold = (quiet * 4.0).max(0.008);
    let loud: Vec<usize> = levels.iter().enumerate().filter(|(_, l)| **l > threshold).map(|(i, _)| i).collect();
    if loud.len() * FRAME < RATE as usize / 4 {
        return None;
    }
    let start = (loud.first()? * FRAME).saturating_sub(PAD);
    let end = ((loud.last()? + 1) * FRAME + PAD).min(audio.len());
    (start < end).then_some(start..end)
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

#[cfg(test)]
mod tests {
    use super::{clean, speech};
    use crate::RATE;

    /// Silence and hiss are not speech; a loud stretch is found, padded by 0.2 s.
    #[test]
    fn finds_speech_by_loudness() {
        let second = RATE as usize;
        let hiss: Vec<f32> = (0..2 * second).map(|i| if i % 2 == 0 { 0.002 } else { -0.002 }).collect();
        assert_eq!(speech(&vec![0.0; 2 * second]), None);
        assert_eq!(speech(&hiss), None);
        let mut talk = hiss.clone();
        talk.extend((0..second).map(|i| 0.2 * (i as f32 * 0.07).sin()));
        talk.extend(&hiss);
        let range = speech(&talk).unwrap_or_default();
        assert!(range.start.abs_diff(2 * second - second / 5) < 500 && range.end.abs_diff(3 * second + second / 5) < 500, "{range:?}");
    }

    #[test]
    fn drops_utterances_made_only_of_sounds() {
        for noise in
            ["Cough, Cough, Cough, Cough.", "Hala hala.", "HALALALA", "Oh la la la.", "Alia alia.", "Uh...", "Hmm.", "(coughs)", "...", "Thank you."]
        {
            assert_eq!(clean(noise), "", "{noise}");
        }
    }

    #[test]
    fn keeps_real_speech_even_when_it_mentions_sounds() {
        for speech in [
            "Done.",
            "Sorry.",
            "No.",
            "Hi.",
            "Yes",
            "This coughing, yeah, I was making that noise.",
            "I said Lala.",
            "Move R5 to U2.",
            "Да, понятно.",
        ] {
            assert_eq!(clean(speech), speech, "{speech}");
        }
    }
}
