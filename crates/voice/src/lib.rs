//! Local speech-to-text for the Assistant composer: record from the default microphone,
//! show a live preview while the person speaks, and return the final text when they stop.
//! Transcription runs in a separately started whisper.cpp server on this computer (see
//! [`DEFAULT_ADDRESS`]), so PCBCraft builds no C++. Internal experiment, desktop only.
//!
//! `PCBCRAFT_VOICE_LOG=1` writes each
//! recording's `events.jsonl` and `audio.wav` to `%LOCALAPPDATA%\pcbcraft-voice\logs\<time>`,
//! in the experiment's format, for `voice-stt --replay`. `PCBCRAFT_VOICE_LANG` picks
//! `en` (default), `ru`, `auto` or `to-en`.

mod audio;
mod server;
mod stt;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

pub use server::DEFAULT_ADDRESS;
pub use stt::Lang;

use audio::{Recorder, Tape};
use server::Server;
use stt::{Live, final_pass};

/// Whisper's input sample rate.
const RATE: u32 = 16_000;

type Error = Box<dyn std::error::Error + Send + Sync>;

/// `%LOCALAPPDATA%\pcbcraft-voice`, where opt-in logs are written.
fn home() -> PathBuf {
    std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_default().join("pcbcraft-voice")
}

/// What [`Dictation::poll`] reports when a recording ends.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The final transcript; empty when no speech was heard.
    Text(String),
    /// The microphone or the speech server failed; the message says which.
    Failed(String),
}

/// Messages from the worker thread to the owner.
enum Msg {
    Loading(bool),
    Partial { stable: String, tail: String },
    Done(Outcome),
}

/// One recording in progress or being transcribed.
struct Session {
    /// `None` once stopped: dropping the recorder closes the microphone.
    recorder: Option<Recorder>,
    tape: Tape,
    stop: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    rx: Receiver<Msg>,
    loading: bool,
    stable: String,
    tail: String,
}

impl Drop for Session {
    /// A dropped session discards its recording; the worker exits without a final pass.
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Dictation state owned by the UI. At most one recording runs at a time.
#[derive(Default)]
pub struct Dictation {
    session: Option<Session>,
}

impl std::fmt::Debug for Dictation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dictation").field("recording", &self.recording()).field("busy", &self.busy()).finish()
    }
}

impl Dictation {
    /// True while the microphone is open.
    pub fn recording(&self) -> bool {
        self.session.as_ref().is_some_and(|s| s.recorder.is_some())
    }

    /// True from [`Self::start`] until [`Self::poll`] returns the outcome.
    pub fn busy(&self) -> bool {
        self.session.is_some()
    }

    /// True while the speech server is still loading its model for this recording.
    pub fn loading(&self) -> bool {
        self.session.as_ref().is_some_and(|s| s.loading)
    }

    /// The live preview: words two passes agreed on, then words that may still change.
    pub fn preview(&self) -> Option<(&str, &str)> {
        self.session.as_ref().map(|s| (s.stable.as_str(), s.tail.as_str()))
    }

    /// Microphone level of the last 50 ms (RMS, 0..1), or 0 when not recording.
    pub fn level(&self) -> f32 {
        self.session.as_ref().filter(|s| s.recorder.is_some()).map_or(0.0, |s| s.tape.level())
    }

    /// Open the default microphone and start a worker that previews and, after
    /// [`Self::stop`], transcribes the whole recording through the speech server at
    /// `address`. `prompt` seeds Whisper with project vocabulary (see [`hint_prompt`]);
    /// `wake` is called whenever there is something new to [`Self::poll`]. Does nothing
    /// while busy; fails when the address is not on this computer or the microphone cannot
    /// be opened. An unreachable server ends the recording with [`Outcome::Failed`].
    pub fn start(&mut self, address: &str, prompt: String, wake: impl Fn() + Send + 'static) -> Result<(), String> {
        if self.busy() {
            return Ok(());
        }
        let server = Server::new(address)?;
        let recorder = Recorder::start().map_err(|e| format!("Microphone error: {e}"))?;
        let (tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let lang = std::env::var("PCBCRAFT_VOICE_LANG").ok().and_then(|c| Lang::parse(&c)).unwrap_or_default();
        let meta = serde_json::json!({ "mode": "app", "live": true, "hints": !prompt.is_empty(), "lang": lang.code(), "device": recorder.device, "server": server.address(), "prompt": prompt });
        let worker =
            Worker { server, tape: recorder.tape.clone(), prompt, lang, meta, stop: stop.clone(), cancel: cancel.clone(), tx, wake: Box::new(wake) };
        std::thread::Builder::new().name("voice-dictation".into()).spawn(move || worker.run()).map_err(|e| format!("cannot start dictation: {e}"))?;
        self.session = Some(Session {
            tape: recorder.tape.clone(),
            recorder: Some(recorder),
            stop,
            cancel,
            rx,
            loading: false,
            stable: String::new(),
            tail: String::new(),
        });
        Ok(())
    }

    /// Close the microphone and let the worker run its final pass.
    pub fn stop(&mut self) {
        if let Some(session) = &mut self.session {
            session.recorder = None;
            session.stop.store(true, Ordering::Relaxed);
        }
    }

    /// Discard the recording without transcribing it.
    pub fn cancel(&mut self) {
        self.session = None;
    }

    /// Apply worker messages; returns the outcome once, when the recording has been
    /// transcribed or has failed, and the dictation is idle again.
    pub fn poll(&mut self) -> Option<Outcome> {
        let session = self.session.as_mut()?;
        loop {
            match session.rx.try_recv() {
                Ok(Msg::Loading(loading)) => session.loading = loading,
                Ok(Msg::Partial { stable, tail }) => (session.stable, session.tail) = (stable, tail),
                Ok(Msg::Done(outcome)) => {
                    self.session = None;
                    return Some(outcome);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => return None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.session = None;
                    return Some(Outcome::Failed("dictation stopped unexpectedly".into()));
                }
            }
        }
    }
}

/// The background half of a recording: waits for the server, runs live passes, then the
/// final pass.
struct Worker {
    server: Server,
    tape: Tape,
    prompt: String,
    lang: Lang,
    meta: serde_json::Value,
    stop: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    tx: Sender<Msg>,
    wake: Box<dyn Fn() + Send>,
}

impl Worker {
    fn send(&self, msg: Msg) {
        let _ = self.tx.send(msg);
        (self.wake)();
    }

    /// Wait for the server to answer, flagging [`Dictation::loading`] while it loads its
    /// model. Gives up when nothing answers, or when the recording is stopped first.
    fn ready(&self) -> Result<(), String> {
        let mut loading = false;
        loop {
            match self.server.health(Duration::from_secs(3)) {
                Ok(true) => break,
                Ok(false) if !self.stop.load(Ordering::Relaxed) => {
                    if !loading {
                        loading = true;
                        self.send(Msg::Loading(true));
                    }
                    std::thread::sleep(Duration::from_millis(250));
                }
                Ok(false) => return Err("The speech server was still loading its model.".into()),
                Err(e) => return Err(e.to_string()),
            }
        }
        if loading {
            self.send(Msg::Loading(false));
        }
        Ok(())
    }

    fn run(self) {
        let outcome = self.transcribe();
        if !self.cancel.load(Ordering::Relaxed) {
            self.send(Msg::Done(outcome));
        }
    }

    /// Preview until stopped, then transcribe the whole recording.
    fn transcribe(&self) -> Outcome {
        let started = Instant::now();
        let t = || started.elapsed().as_secs_f32();
        let mut log = SessionLog::create(&self.meta);
        if let Err(e) = self.ready() {
            return Outcome::Failed(e);
        }
        let mut live = Live::new(self.lang);
        while !self.stop.load(Ordering::Relaxed) {
            let tick = Instant::now();
            let audio = self.tape.snapshot();
            if audio.len() >= RATE as usize / 2 {
                let at = t();
                match live.step(&self.server, &audio, &self.prompt) {
                    Ok(pass) => {
                        log.write(&pass.json("pass", at));
                        if pass.shown() {
                            self.send(Msg::Partial { stable: pass.committed, tail: pass.tail });
                        }
                    }
                    Err(e) => return Outcome::Failed(e.to_string()),
                }
            }
            // A few passes a second is plenty; the server runs one request at a time.
            std::thread::sleep(Duration::from_millis(250).saturating_sub(tick.elapsed()));
        }
        let audio = self.tape.snapshot();
        log.save_audio(&audio);
        if self.cancel.load(Ordering::Relaxed) {
            log.write(&serde_json::json!({ "t": t(), "event": "cancel", "audio": stt::secs(audio.len()) }));
            return Outcome::Text(String::new());
        }
        log.write(&serde_json::json!({ "t": t(), "event": "stop", "audio": stt::secs(audio.len()) }));
        let at = t();
        match final_pass(&self.server, &audio, &self.prompt, self.lang) {
            Ok(pass) => {
                log.write(&pass.json("final", at));
                Outcome::Text(pass.committed)
            }
            Err(e) => Outcome::Failed(e.to_string()),
        }
    }
}

/// One recording's `events.jsonl` and `audio.wav`, written only with `PCBCRAFT_VOICE_LOG`
/// set. Logging failures are ignored so they never stop dictation.
struct SessionLog(Option<(PathBuf, std::fs::File)>);

impl SessionLog {
    /// Create `logs/<unix seconds>/` and write the `start` event with `meta` merged in.
    fn create(meta: &serde_json::Value) -> Self {
        if std::env::var_os("PCBCRAFT_VOICE_LOG").is_none() {
            return Self(None);
        }
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let dir = home().join("logs").join(stamp.to_string());
        let file = std::fs::create_dir_all(&dir).and_then(|()| std::fs::File::create(dir.join("events.jsonl")));
        let mut log = Self(file.ok().map(|f| (dir, f)));
        let mut start = serde_json::json!({ "t": 0.0, "event": "start" });
        if let (Some(start), Some(meta)) = (start.as_object_mut(), meta.as_object()) {
            start.extend(meta.clone());
        }
        log.write(&start);
        log
    }

    fn write(&mut self, event: &serde_json::Value) {
        use std::io::Write;
        if let Some((_, file)) = &mut self.0 {
            let _ = writeln!(file, "{event}");
        }
    }

    fn save_audio(&self, audio: &[f32]) {
        if let Some((dir, _)) = &self.0 {
            let _ = audio::write_wav(&dir.join("audio.wav"), audio);
        }
    }
}

/// Check the speech server at `address` for Preferences → AI: it must be on this computer,
/// answer, and transcribe a moment of silence. Blocks for up to a few seconds; the answer
/// says how long the transcription took, or what went wrong.
pub fn check_server(address: &str) -> Result<String, String> {
    let server = Server::new(address)?;
    if !server.health(Duration::from_secs(3)).map_err(|e| e.to_string())? {
        return Ok(format!("{} answers and is still loading its model.", server.address()));
    }
    let started = Instant::now();
    server.transcribe(&[0.0; RATE as usize], "", Lang::English, false).map_err(|e| e.to_string())?;
    Ok(format!("{} is ready: it transcribed a test clip in {:.2} s.", server.address(), started.elapsed().as_secs_f32()))
}

/// Whisper's initial prompt from project vocabulary: part references, values, then
/// net and pin names, written as punctuated sentences because Whisper copies the
/// prompt's style. Whisper keeps only the last ~224 prompt tokens, so the prompt stops
/// near 500 characters; earlier entries in each list win.
pub fn hint_prompt(parts: &[String], values: &[String], names: &[String]) -> String {
    let mut prompt = String::from("We are editing a circuit board in PCBCraft, which works like KiCad.");
    for (lead, list) in [(" The parts are ", parts), (" Values include ", values), (" Nets and pins include ", names)] {
        let mut sentence = String::new();
        for word in list {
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
    prompt
}

#[cfg(test)]
mod tests {
    use super::hint_prompt;

    #[test]
    fn hint_prompt_lists_vocabulary_in_sentences() {
        let s = |v: &[&str]| v.iter().map(|w| (*w).to_owned()).collect::<Vec<_>>();
        let prompt = hint_prompt(&s(&["R1", "U2"]), &s(&["10k"]), &[]);
        assert_eq!(prompt, "We are editing a circuit board in PCBCraft, which works like KiCad. The parts are R1, U2. Values include 10k.");
    }
}
