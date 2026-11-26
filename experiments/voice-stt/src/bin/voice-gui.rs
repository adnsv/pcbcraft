//! Dictation playground: a message box like the Assistant composer with a mic button.
//!
//! Two ways to record, as separate controls so they can be compared:
//! - Dictate (Ctrl+M): click to start, click Stop when done.
//! - Hold to talk (hold Ctrl+Space): records only while held; on release the message
//!   is sent at once, without review.
//! Esc throws the recording away. With live
//! preview on, the text is re-transcribed while you speak: words two passes in a row
//! agree on are shown normally, the still-changing tail dimmed. The final pass fills
//! the box; nothing is sent automatically.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, RichText};
use voice_stt::speak::{self, Speaker};
use voice_stt::{logs_dir, Lang, Live, RATE, Recorder, SessionLog, Tape, Vad, default_hints, default_model, default_vad_model, final_pass, hint_prompt, load};
use whisper_rs::WhisperContext;

/// How a recording was started, which decides what ends it.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// Dictate button or Ctrl+M: runs until Stop (or Ctrl+M again).
    Toggle,
    /// Hold-to-talk button: runs while the mouse button is held on it.
    HoldMouse,
    /// Ctrl+Space: runs while Space and Ctrl are held.
    HoldKey,
}

const RED: Color32 = Color32::from_rgb(200, 40, 40);
const BLUE: Color32 = Color32::from_rgb(30, 110, 210);

fn main() -> eframe::Result {
    let model = default_model();
    let ctx = Arc::new(load(&model).unwrap_or_else(|e| panic!("{e}")));
    let hints = hint_prompt(&default_hints()).unwrap_or_default();
    let options = eframe::NativeOptions { viewport: egui::ViewportBuilder::default().with_inner_size([640.0, 520.0]).with_title("Voice dictation playground"), ..Default::default() };
    eframe::run_native("voice-gui", options, Box::new(move |_| Ok(Box::new(App::new(ctx, hints)))))
}

/// What the transcription worker reports back to the window.
enum Msg {
    /// A live pass: `stable` words agree with the previous pass, `tail` may still change.
    Partial { stable: String, tail: String, pass: f32, audio: f32 },
    /// The final pass over the whole recording.
    Final { text: String, pass: f32, audio: f32, log: PathBuf },
    Failed(String),
}

/// One dictation, from the first sample until the final text arrives.
struct Session {
    /// Dropped when recording stops, which closes the microphone.
    recorder: Option<Recorder>,
    tape: Tape,
    stop: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    rx: Receiver<Msg>,
    mode: Mode,
    stable: String,
    tail: String,
}

struct App {
    whisper: Arc<WhisperContext>,
    hints: String,
    use_hints: bool,
    live: bool,
    lang: Lang,
    draft: String,
    chat: Chat,
    session: Option<Session>,
    status: String,
    show_hints: bool,
    speaker: Speaker,
    /// Read Claude's replies aloud.
    speak: bool,
    voice: i32,
    /// Set by the speaker thread if Kokoro or the output device fails.
    speak_error: Arc<std::sync::Mutex<Option<String>>>,
}

impl App {
    fn new(whisper: Arc<WhisperContext>, hints: String) -> Self {
        let speak_error = Arc::new(std::sync::Mutex::new(None));
        let report = speak_error.clone();
        let speaker = Speaker::start(speak::default_tts_dir(), move |e| *report.lock().unwrap() = Some(e));
        Self { whisper, hints, use_hints: true, live: true, lang: Lang::English, draft: String::new(), chat: Chat::open(), session: None, status: "Ready. Dictate (Ctrl+M) toggles; Hold to talk (Ctrl+Space) records while held.".into(), show_hints: false, speaker, speak: true, voice: speak::DEFAULT_VOICE, speak_error }
    }

    /// The mode of the recording in progress, if the microphone is open.
    fn recording(&self) -> Option<Mode> {
        self.session.as_ref().filter(|s| s.recorder.is_some()).map(|s| s.mode)
    }

    /// Dictate button or Ctrl+M: start a toggled recording, or stop it.
    fn toggle(&mut self, egui_ctx: &egui::Context) {
        match self.recording() {
            Some(Mode::Toggle) => self.stop(),
            None if self.session.is_none() => self.start(egui_ctx, Mode::Toggle),
            _ => {}
        }
    }

    /// Open the microphone and start a worker that previews (when live) and then
    /// transcribes the whole recording once `stop` is set.
    fn start(&mut self, egui_ctx: &egui::Context, mode: Mode) {
        // Don't let the microphone hear the reply being read out.
        self.speaker.stop();
        let recorder = match Recorder::start() {
            Ok(r) => r,
            Err(e) => return self.status = format!("Microphone error: {e}"),
        };
        let (tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let prompt = if self.use_hints { self.hints.clone() } else { String::new() };
        let mode_name = match mode { Mode::Toggle => "dictate", Mode::HoldMouse => "hold (mouse)", Mode::HoldKey => "hold (Ctrl+Space)" };
        let meta = serde_json::json!({ "mode": mode_name, "live": self.live, "hints": self.use_hints, "lang": self.lang.code(), "device": recorder.device });
        let worker = Worker { whisper: self.whisper.clone(), tape: recorder.tape.clone(), prompt, live: self.live, lang: self.lang, meta, stop: stop.clone(), cancel: cancel.clone(), tx, repaint: egui_ctx.clone() };
        std::thread::spawn(move || worker.run());
        let how = if mode == Mode::Toggle { "click Stop when done" } else { "release to send" };
        self.status = format!("Listening, {how} ({})", recorder.device);
        self.session = Some(Session { tape: recorder.tape.clone(), recorder: Some(recorder), stop, cancel, rx, mode, stable: String::new(), tail: String::new() });
    }

    /// Close the microphone and let the worker run its final pass.
    fn stop(&mut self) {
        if let Some(session) = &mut self.session {
            session.recorder = None;
            session.stop.store(true, Ordering::Relaxed);
            self.status = "Transcribing…".into();
        }
    }

    fn cancel(&mut self) {
        if let Some(session) = self.session.take() {
            session.cancel.store(true, Ordering::Relaxed);
            session.stop.store(true, Ordering::Relaxed);
            self.status = "Recording discarded.".into();
        }
    }

    /// Hold-to-talk for `mode`: start when `held` becomes true while idle, stop when it
    /// is no longer held.
    fn hold(&mut self, egui_ctx: &egui::Context, mode: Mode, held: bool) {
        match self.recording() {
            Some(m) if m == mode && !held => self.stop(),
            None if held && self.session.is_none() => self.start(egui_ctx, mode),
            _ => {}
        }
    }

    /// Apply worker messages: update the live preview, or put the final text in the box.
    fn poll(&mut self) {
        let Some(session) = &mut self.session else { return };
        while let Ok(msg) = session.rx.try_recv() {
            match msg {
                Msg::Partial { stable, tail, pass, audio } => {
                    session.stable = stable;
                    session.tail = tail;
                    if session.recorder.is_some() {
                        self.status = format!("Listening… {audio:.1}s · live pass {pass:.2}s");
                    }
                }
                Msg::Final { text, pass, audio, log } => {
                    if !text.is_empty() {
                        if !self.draft.is_empty() && !self.draft.ends_with(char::is_whitespace) {
                            self.draft.push(' ');
                        }
                        self.draft.push_str(&text);
                    }
                    // Hold to talk is quick-fire: release sends at once. Dictate leaves
                    // the text in the box to edit and send by hand.
                    let quick = session.mode != Mode::Toggle && !text.is_empty() && !self.draft.trim().is_empty();
                    if quick {
                        self.chat.send(std::mem::take(&mut self.draft).trim());
                    }
                    let heard = if text.is_empty() { "No speech heard" } else if quick { "Sent" } else { "Done" };
                    self.status = format!("{heard}: {audio:.1}s of audio, final pass {pass:.2}s. Log: {}", log.display());
                    self.session = None;
                    return;
                }
                Msg::Failed(e) => {
                    self.status = format!("Transcription failed: {e}");
                    self.session = None;
                    return;
                }
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let egui_ctx = ui.ctx().clone();
        self.poll();

        // Ctrl+M toggles; Ctrl+Space records while Ctrl and Space are held; Esc discards.
        let (ctrl_m, space_held, escape) = ui.input_mut(|i| {
            let ctrl_m = i.consume_key(egui::Modifiers::CTRL, egui::Key::M);
            (ctrl_m, i.modifiers.ctrl && i.key_down(egui::Key::Space), i.key_pressed(egui::Key::Escape))
        });
        if ctrl_m {
            self.toggle(&egui_ctx);
        }
        self.hold(&egui_ctx, Mode::HoldKey, space_held);
        if escape && self.session.is_some() {
            self.cancel();
        }

        egui::Panel::top("options").show(ui, |ui| {
            ui.horizontal(|ui| {
                let idle = self.session.is_none();
                ui.add_enabled(idle, egui::Checkbox::new(&mut self.live, "Live preview"));
                ui.add_enabled(idle, egui::Checkbox::new(&mut self.use_hints, "Project hints (sensor-node)"));
                ui.add_enabled_ui(idle, |ui| {
                    egui::ComboBox::from_id_salt("lang").selected_text(format!("Language: {}", self.lang.label())).show_ui(ui, |ui| {
                        for lang in Lang::ALL {
                            ui.selectable_value(&mut self.lang, lang, lang.label());
                        }
                    });
                });
                ui.toggle_value(&mut self.show_hints, "Show hint text");
            });
            ui.horizontal(|ui| {
                if ui.checkbox(&mut self.speak, "Speak replies").changed() && !self.speak {
                    self.speaker.stop();
                }
                let name = speak::VOICES.get(self.voice as usize).copied().unwrap_or("?");
                egui::ComboBox::from_id_salt("voice").selected_text(format!("Voice: {name}")).show_ui(ui, |ui| {
                    for (id, voice) in speak::VOICES.iter().enumerate() {
                        ui.selectable_value(&mut self.voice, id as i32, *voice);
                    }
                });
                self.speaker.voice.store(self.voice, std::sync::atomic::Ordering::Relaxed);
                if ui.button("Test voice").clicked() {
                    self.speaker.stop();
                    self.speaker.say("Hello. I moved R5 next to U2 and set C3 to 4.7 microfarads.");
                }
                if self.speaker.speaking() && ui.button("■ Stop speaking").clicked() {
                    self.speaker.stop();
                }
                if let Some(e) = self.speak_error.lock().unwrap().as_ref() {
                    ui.colored_label(RED, format!("Speech unavailable: {e}"));
                } else if let Some(t) = *self.speaker.first_audio.lock().unwrap() {
                    ui.label(RichText::new(format!("first sentence ready in {t:.2}s")).small().weak());
                }
            });
            if self.show_hints {
                ui.label(RichText::new(&self.hints).small().weak());
            }
        });

        egui::Panel::bottom("composer").show(ui, |ui| {
            ui.add_space(6.0);
            let session = self.session.as_ref();
            if let Some(session) = session.filter(|_| self.live) {
                // Live preview: read-only, the box's text plus stable and tentative words.
                egui::Frame::canvas(ui.style()).inner_margin(6.0).show(ui, |ui| {
                    ui.set_min_height(80.0);
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        let gap = |s: &str| if s.is_empty() { "" } else { " " };
                        ui.label(&self.draft);
                        ui.label(RichText::new(format!("{}{}", gap(&self.draft), session.stable)).strong());
                        ui.label(RichText::new(format!("{}{}", gap(&session.stable), session.tail)).weak().italics());
                    });
                });
            } else {
                ui.add_enabled(
                    session.is_none(),
                    egui::TextEdit::multiline(&mut self.draft).hint_text("Ask about the document or request a change…").desired_rows(4).desired_width(f32::INFINITY),
                );
            }
            ui.horizontal(|ui| {
                let recording = self.recording();
                let idle = self.session.is_none();
                let colored = |label: &str, fill: Option<Color32>, ui: &egui::Ui| match fill {
                    Some(fill) => egui::Button::new(RichText::new(label).color(Color32::WHITE).strong()).fill(fill),
                    None => egui::Button::new(RichText::new(label).color(ui.visuals().text_color())),
                };

                // Dictate: a toggle. Becomes a red Stop button while it records.
                let toggling = recording == Some(Mode::Toggle);
                let dictate = colored(if toggling { "■ Stop" } else { "🎤 Dictate" }, toggling.then_some(RED), ui);
                if ui.add_enabled(idle || toggling, dictate).on_hover_text("Click to start, click Stop when done (Ctrl+M)").clicked() {
                    self.toggle(&egui_ctx);
                }

                // Hold to talk: records only while the mouse button is held on it.
                let holding = matches!(recording, Some(Mode::HoldMouse | Mode::HoldKey));
                let talk = colored(if holding { "● Recording, release to send" } else { "✋ Hold to talk" }, holding.then_some(BLUE), ui).sense(egui::Sense::drag());
                let response = ui.add_enabled(idle || holding, talk).on_hover_text("Press and hold to record; release sends at once (or hold Ctrl+Space)");
                self.hold(&egui_ctx, Mode::HoldMouse, response.is_pointer_button_down_on());

                if let Some(session) = self.session.as_ref().filter(|s| s.recorder.is_some()) {
                    let level = (session.tape.level() * 8.0).min(1.0);
                    ui.add(egui::ProgressBar::new(level).desired_width(70.0));
                } else if !idle {
                    ui.spinner();
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let has_text = idle && !self.draft.trim().is_empty();
                    if ui.add_enabled(has_text, egui::Button::new("Send")).clicked() {
                        self.chat.send(std::mem::take(&mut self.draft).trim());
                    }
                    if ui.add_enabled(idle && !self.draft.is_empty(), egui::Button::new("Clear")).on_hover_text("Empty the message box").clicked() {
                        self.draft.clear();
                        self.status = "Cleared.".into();
                    }
                });
            });
            ui.label(RichText::new(&self.status).small().weak());
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                if self.chat.lines.is_empty() {
                    ui.label(RichText::new("Sent messages go to the Claude Code session; its replies appear here.").weak());
                } else if ui.small_button("Clear history").clicked() {
                    self.chat.lines.clear();
                }
                for (mine, message) in &self.chat.lines {
                    let mut frame = egui::Frame::group(ui.style());
                    if !mine {
                        frame = frame.fill(ui.visuals().faint_bg_color);
                    }
                    frame.show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(if *mine { "You" } else { "Claude" }).small().strong());
                        ui.label(message);
                    });
                }
            });
        });

        // Fast while recording (level meter, live text); otherwise just often enough
        // to pick up replies.
        egui_ctx.request_repaint_after(Duration::from_millis(if self.session.is_some() { 33 } else { 300 }));
        for reply in self.chat.refresh() {
            if self.speak {
                self.speaker.say(&reply);
            }
        }
    }
}

/// Background transcription for one session. Owns nothing the window needs; reports
/// through `tx`, asks the window to repaint after each message, and writes the
/// session log (`logs/<date-time>/events.jsonl` and `audio.wav`).
struct Worker {
    whisper: Arc<WhisperContext>,
    tape: Tape,
    prompt: String,
    live: bool,
    lang: Lang,
    /// Logged with the `start` event: mode, hints, device.
    meta: serde_json::Value,
    stop: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    tx: Sender<Msg>,
    repaint: egui::Context,
}

impl Worker {
    fn run(self) {
        let started = Instant::now();
        let t = || started.elapsed().as_secs_f32();
        let send = |msg| {
            let _ = self.tx.send(msg);
            self.repaint.request_repaint();
        };
        let mut log = match SessionLog::create(self.meta.clone()) {
            Ok(log) => log,
            Err(e) => return send(Msg::Failed(format!("cannot create log: {e}"))),
        };
        let mut vad = match Vad::load(&default_vad_model()) {
            Ok(vad) => vad,
            Err(e) => return send(Msg::Failed(e.to_string())),
        };
        let mut live = Live::new(self.lang);
        while !self.stop.load(Ordering::Relaxed) {
            let tick = Instant::now();
            let audio = self.tape.snapshot();
            if self.live && audio.len() >= RATE as usize / 2 {
                let at = t();
                match live.step(&self.whisper, &mut vad, &audio, &self.prompt) {
                    Ok(pass) => {
                        log.write(&pass.json("pass", at));
                        if pass.shown() {
                            send(Msg::Partial { stable: pass.committed, tail: pass.tail, pass: pass.secs, audio: pass.audio_secs });
                        }
                    }
                    Err(e) => return send(Msg::Failed(e.to_string())),
                }
            }
            // A few passes a second is plenty; don't keep the GPU flat out.
            std::thread::sleep(Duration::from_millis(if self.live { 250 } else { 30 }).saturating_sub(tick.elapsed()));
        }
        let audio = self.tape.snapshot();
        log.save_audio(&audio);
        if self.cancel.load(Ordering::Relaxed) {
            return log.write(&serde_json::json!({ "t": t(), "event": "cancel", "audio": audio.len() as f32 / RATE as f32 }));
        }
        log.write(&serde_json::json!({ "t": t(), "event": "stop", "audio": audio.len() as f32 / RATE as f32 }));
        let at = t();
        match final_pass(&self.whisper, &mut vad, &audio, &self.prompt, self.lang) {
            Ok(pass) => {
                log.write(&pass.json("final", at));
                send(Msg::Final { text: pass.committed, pass: pass.secs, audio: pass.audio_secs, log: log.dir });
            }
            Err(e) => send(Msg::Failed(e.to_string())),
        }
    }
}

/// The conversation with the Claude Code session, kept in `logs/chat.jsonl`: one JSON
/// line per message, `{"t", "from": "user" | "claude", "text"}`. The window appends
/// the user's messages; the session appends replies, which the window picks up.
struct Chat {
    path: PathBuf,
    /// Bytes of the file already shown.
    read: u64,
    /// (sent by the user, text) in file order.
    lines: Vec<(bool, String)>,
}

impl Chat {
    /// Open the chat file, showing nothing older than this launch.
    fn open() -> Self {
        let path = logs_dir().join("chat.jsonl");
        let _ = std::fs::create_dir_all(logs_dir());
        let read = std::fs::metadata(&path).map_or(0, |m| m.len());
        Self { path, read, lines: Vec::new() }
    }

    fn send(&mut self, text: &str) {
        use std::io::Write;
        let line = serde_json::json!({ "t": chrono::Local::now().to_rfc3339(), "from": "user", "text": text });
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&self.path) {
            let _ = writeln!(file, "{line}");
        }
    }

    /// Show complete lines appended since the last call (ours and the session's), and
    /// return the texts of new replies from the session.
    fn refresh(&mut self) -> Vec<String> {
        use std::io::{Read, Seek};
        let len = std::fs::metadata(&self.path).map_or(0, |m| m.len());
        if len <= self.read {
            self.read = self.read.min(len);
            return Vec::new();
        }
        let Ok(mut file) = std::fs::File::open(&self.path) else { return Vec::new() };
        let mut new = String::new();
        if file.seek(std::io::SeekFrom::Start(self.read)).is_err() || file.read_to_string(&mut new).is_err() {
            return Vec::new();
        }
        // Leave a partly written last line for the next refresh.
        let complete = new.rfind('\n').map_or(0, |i| i + 1);
        let mut replies = Vec::new();
        for line in new[..complete].lines() {
            if let Ok(msg) = serde_json::from_str::<serde_json::Value>(line) {
                let text = msg["text"].as_str().unwrap_or_default().to_owned();
                if msg["from"] != "user" {
                    replies.push(text.clone());
                }
                self.lines.push((msg["from"] == "user", text));
            }
        }
        self.read += complete as u64;
        replies
    }
}
