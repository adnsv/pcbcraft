//! Dictation in the Assistant composer (the off-by-default `voice` feature, desktop only).
//! The microphone button or Ctrl+M toggles recording; holding Ctrl+Space records while held.
//! Words are written into the draft at its cursor (replacing a selection) as they are heard,
//! the draft is read-only while recording, and the transcript is never sent on its own.

use std::ops::Range;
use std::sync::Arc;

use egui::text::{CCursor, CCursorRange, LayoutJob, TextFormat};
use egui::{Context, Galley, Id, Key, Modifiers, TextBuffer, TextEdit, Ui};
use pcbcraft_chrome::assistant::Mic;
use pcbcraft_chrome::shell::dim;
use pcbcraft_engine::Project;
use pcbcraft_voice::{Dictation, Outcome};

const TOGGLE: egui::KeyboardShortcut = egui::KeyboardShortcut::new(Modifiers::COMMAND, Key::M);
const HINT: &str = "Dictate (Ctrl+M) · hold Ctrl+Space to talk";

#[derive(Debug, Default)]
pub(super) struct Voice {
    dictation: Dictation,
    /// The recording was started by holding Ctrl+Space and stops on release.
    hold: bool,
    /// The last outcome worth mentioning ("No speech heard", an error), until the next recording.
    note: Option<Note>,
    /// Where the current recording goes in the draft, from its first frame until its outcome.
    insert: Option<Insert>,
    /// Byte range of the preview words that may still change, for dimming them in the draft.
    tentative: Option<Range<usize>>,
    /// The speech server check started from Preferences → AI, and its last answer.
    check: Option<std::sync::mpsc::Receiver<Result<String, String>>>,
    checked: Option<Result<String, String>>,
}

/// A message below the draft until the next recording; problems show in the error colour.
#[derive(Debug)]
enum Note {
    Info(String),
    Problem(String),
}

/// The draft as it was when a recording started, and the part of it the words replace.
#[derive(Debug)]
struct Insert {
    original: String,
    /// Byte range of the selection (empty at the caret) in `original`.
    at: Range<usize>,
}

impl Insert {
    /// Capture the draft and its cursor or selection; without a stored cursor, the end.
    fn capture(ctx: &Context, draft_id: Id, draft: &str) -> Self {
        let byte = |chars: usize| draft.char_indices().nth(chars).map_or(draft.len(), |(b, _)| b);
        let at = TextEdit::load_state(ctx, draft_id).and_then(|state| state.cursor.char_range()).map_or(draft.len()..draft.len(), |range| {
            let chars = range.as_sorted_char_range();
            byte(chars.start.0)..byte(chars.end.0)
        });
        Self { original: draft.to_owned(), at }
    }

    /// The original draft with `words` in place of the selection, spaced from their
    /// neighbours, and the byte range the words occupy.
    fn splice(&self, words: &str) -> (String, Range<usize>) {
        let (before, after) = (&self.original[..self.at.start], &self.original[self.at.end..]);
        let mut text = String::with_capacity(self.original.len() + words.len() + 2);
        text.push_str(before);
        if !words.is_empty() && !before.is_empty() && !before.ends_with(char::is_whitespace) {
            text.push(' ');
        }
        let start = text.len();
        text.push_str(words);
        let end = text.len();
        if !words.is_empty() && !after.is_empty() && !after.starts_with(|c: char| c.is_whitespace() || ",.;:!?)".contains(c)) {
            text.push(' ');
        }
        text.push_str(after);
        (text, start..end)
    }
}

impl Voice {
    /// Handle the dictation keys while the conversation owns the keyboard: Ctrl+M toggles,
    /// Ctrl+Space starts a hold-to-talk recording, Escape discards a recording.
    pub(super) fn shortcuts(&mut self, ctx: &Context, project: Option<&Project>, server: &str) {
        if ctx.input_mut(|input| input.consume_shortcut(&TOGGLE)) {
            self.toggle(ctx, project, server);
        }
        if ctx.input_mut(|input| input.consume_key(Modifiers::COMMAND, Key::Space)) && !self.dictation.busy() {
            self.start(ctx, project, server);
            self.hold = true;
        }
        if self.dictation.recording() && ctx.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Escape)) {
            self.dictation.cancel();
            self.hold = false;
            self.note = Some(Note::Info("Recording discarded.".into()));
        }
    }

    /// Start a recording, or stop the one in progress.
    fn toggle(&mut self, ctx: &Context, project: Option<&Project>, server: &str) {
        if self.dictation.recording() {
            self.dictation.stop();
            self.hold = false;
        } else if !self.dictation.busy() {
            self.start(ctx, project, server);
        }
    }

    /// Open the microphone, sending audio to the speech server at `server` with the open
    /// project's vocabulary as Whisper's hints.
    fn start(&mut self, ctx: &Context, project: Option<&Project>, server: &str) {
        let repaint = ctx.clone();
        self.note = self.dictation.start(server, project.map(hints).unwrap_or_default(), move || repaint.request_repaint()).err().map(Note::Problem);
    }

    /// Preferences → AI → Dictation: the speech server address and a Test that asks the
    /// server to transcribe a moment of silence. Returns true when the address changed.
    pub(super) fn settings(&mut self, ui: &mut Ui, server: &mut String) -> bool {
        if let Some(answer) = self.check.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.checked = Some(answer);
            self.check = None;
        }
        ui.strong("Dictation");
        ui.label(dim(
            "A whisper.cpp speech server on this computer transcribes dictation. Start it from Start menu → Whisper Server before dictating.",
        ));
        let mut changed = false;
        ui.horizontal(|ui| {
            let label = ui.label("Speech server");
            changed = pcbcraft_chrome::controls::text(ui, server).labelled_by(label.id).changed();
            let testing = self.check.is_some();
            if pcbcraft_chrome::controls::enabled_button(ui, !testing, "Test").clicked() {
                let (tx, rx) = std::sync::mpsc::channel();
                let (address, repaint) = (server.clone(), ui.ctx().clone());
                std::thread::spawn(move || {
                    let _ = tx.send(pcbcraft_voice::check_server(&address));
                    repaint.request_repaint();
                });
                self.check = Some(rx);
                self.checked = None;
            }
            if server.trim() != pcbcraft_voice::DEFAULT_ADDRESS && pcbcraft_chrome::controls::button(ui, "Default").clicked() {
                *server = pcbcraft_voice::DEFAULT_ADDRESS.to_owned();
                changed = true;
            }
            if testing {
                ui.spinner();
            }
        });
        match &self.checked {
            Some(Ok(answer)) => {
                ui.label(dim(answer));
            }
            Some(Err(error)) => {
                ui.label(pcbcraft_chrome::shell::error(error));
            }
            None => {}
        }
        if changed {
            self.checked = None;
        }
        changed
    }

    /// Stop a hold-to-talk recording once Ctrl+Space is released, write the preview into
    /// `draft` at the cursor captured when the recording began, and put the final transcript
    /// there (caret after it, draft focused). A discarded, silent or failed recording restores
    /// the draft as it was. Returns true while dictation is busy and the draft is read-only.
    pub(super) fn update(&mut self, ctx: &Context, draft: &mut String, draft_id: Id) -> bool {
        if self.hold && self.dictation.recording() && !ctx.input(|input| input.modifiers.command && input.key_down(Key::Space)) {
            self.dictation.stop();
            self.hold = false;
        }
        if self.dictation.busy() && self.insert.is_none() {
            self.insert = Some(Insert::capture(ctx, draft_id, draft));
        }
        self.tentative = None;
        let outcome = self.dictation.poll();
        let Some(insert) = &self.insert else {
            return false;
        };
        match outcome {
            Some(Outcome::Text(text)) if !text.trim().is_empty() => {
                let (text, words) = insert.splice(text.trim());
                let caret = text[..words.end].chars().count();
                *draft = text;
                let mut state = TextEdit::load_state(ctx, draft_id).unwrap_or_default();
                state.cursor.set_char_range(Some(CCursorRange::one(CCursor::new(caret))));
                TextEdit::store_state(ctx, draft_id, state);
                ctx.memory_mut(|memory| memory.request_focus(draft_id));
                self.insert = None;
            }
            Some(outcome) => {
                draft.clone_from(&insert.original);
                self.note = Some(match outcome {
                    Outcome::Failed(error) => Note::Problem(error),
                    Outcome::Text(_) => Note::Info("No speech heard.".into()),
                });
                self.insert = None;
            }
            // Discarded: the session ended without an outcome.
            None if !self.dictation.busy() => {
                draft.clone_from(&insert.original);
                self.insert = None;
            }
            None => {
                let (stable, tail) = self.dictation.preview().unwrap_or_default();
                let spoken = match (stable.is_empty(), tail.is_empty()) {
                    (false, false) => format!("{stable} {tail}"),
                    _ => format!("{stable}{tail}"),
                };
                let (text, words) = insert.splice(&spoken);
                *draft = text;
                if !tail.is_empty() {
                    self.tentative = Some(words.end - tail.len()..words.end);
                }
            }
        }
        if self.hold {
            // Key releases arrive without other events; keep checking while held.
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
        self.dictation.busy()
    }

    /// The draft's placeholder while recording, when nothing has been heard yet.
    pub(super) fn hint(&self) -> Option<&'static str> {
        if self.dictation.loading() {
            Some("Loading speech model…")
        } else if self.dictation.recording() {
            Some("Listening…")
        } else if self.dictation.busy() {
            Some("Transcribing…")
        } else {
            None
        }
    }

    /// A layouter that dims the preview words that may still change, while there are any.
    pub(super) fn layouter(&self) -> Option<impl FnMut(&Ui, &dyn TextBuffer, f32) -> Arc<Galley> + use<>> {
        let tentative = self.tentative.clone()?;
        Some(move |ui: &Ui, text: &dyn TextBuffer, wrap: f32| {
            let text = text.as_str();
            let font = egui::TextStyle::Body.resolve(ui.style());
            let line_height = ui.fonts_mut(|fonts| fonts.row_height(&font)) + ui.spacing().extra_text_line_spacing;
            let format = |color| TextFormat { font_id: font.clone(), color, line_height: Some(line_height), ..TextFormat::default() };
            let tentative = tentative.start.min(text.len())..tentative.end.min(text.len());
            let mut job = LayoutJob::default();
            for (range, color) in [
                (0..tentative.start, ui.visuals().text_color()),
                (tentative.clone(), ui.visuals().weak_text_color()),
                (tentative.end..text.len(), ui.visuals().text_color()),
            ] {
                if let Some(part) = text.get(range).filter(|part| !part.is_empty()) {
                    job.append(part, 0.0, format(color));
                }
            }
            job.wrap.max_width = wrap;
            job.keep_trailing_whitespace = true;
            ui.fonts_mut(|fonts| fonts.layout_job(job))
        })
    }

    /// The last note ("No speech heard", an error) below the draft, while idle.
    pub(super) fn status(&self, ui: &mut Ui) {
        match self.note.as_ref().filter(|_| !self.dictation.busy()) {
            Some(Note::Info(note)) => {
                ui.label(dim(note));
            }
            Some(Note::Problem(problem)) => {
                ui.add(egui::Label::new(pcbcraft_chrome::shell::error(problem)).wrap());
            }
            None => {}
        }
    }

    /// The microphone button for the composer's action row, left of Send.
    pub(super) fn button(&mut self, ui: &mut Ui, enabled: bool, project: Option<&Project>, server: &str) {
        let recording = self.dictation.recording();
        let (mic, label, hover) = if recording {
            (Mic::Listening(self.dictation.level()), "Stop dictation", "Stop dictation (Ctrl+M) · Esc discards")
        } else if self.dictation.busy() {
            (Mic::Working, "Dictate", "Transcribing…")
        } else {
            (Mic::Idle, "Dictate", HINT)
        };
        let enabled = enabled && (recording || !self.dictation.busy());
        if pcbcraft_chrome::assistant::dictate(ui, mic, label, hover, enabled).clicked() {
            self.toggle(ui.ctx(), project, server);
        }
    }
}

/// Part references, values and net names from `project`, as Whisper's initial prompt.
fn hints(project: &Project) -> String {
    fn add(list: &mut Vec<String>, word: &str) {
        let word = word.trim();
        if !word.is_empty() && word.len() <= 16 && !word.contains(char::is_whitespace) && !list.iter().any(|w| w == word) {
            list.push(word.to_owned());
        }
    }
    let (mut parts, mut values, mut names) = (Vec::new(), Vec::new(), Vec::new());
    for part in project.components() {
        add(&mut parts, part.reference());
        add(&mut values, part.value());
    }
    let connectivity = project.connectivity();
    // Connectivity has no net count; indices past the end report "Unresolved net".
    for index in (0..).take_while(|&i| connectivity.net_name(i) != "Unresolved net").take(4096) {
        for name in connectivity.net_names(index) {
            add(&mut names, name);
        }
    }
    pcbcraft_voice::hint_prompt(&parts, &values, &names)
}

#[cfg(test)]
mod tests {
    use super::Insert;

    /// Words replace the selection and are spaced from their neighbours, not from punctuation.
    #[test]
    fn splice_spaces_words_into_the_draft() {
        let insert = |original: &str, at| Insert { original: original.into(), at };
        assert_eq!(insert("", 0..0).splice("route GND").0, "route GND");
        assert_eq!(insert("move R1", 7..7).splice("left").0, "move R1 left");
        assert_eq!(insert("move R1, then", 4..4).splice("all").0, "move all R1, then");
        assert_eq!(insert("move R1, then", 5..7).splice("C3"), ("move C3, then".into(), 5..7));
        assert_eq!(insert("keep", 4..4).splice("").0, "keep");
    }
}
