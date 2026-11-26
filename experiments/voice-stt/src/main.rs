//! Command line for the dictation experiment.
//!
//! voice-stt --wav FILE [--model PATH] [--hints DIR]
//!     Transcribe a WAV file without and with project hints, with timings.
//! voice-stt --replay LOG_DIR [--model PATH] [--hints DIR]
//!     Re-run a `voice-gui` session's live passes on its saved audio, cut at the same
//!     points the live passes saw, and show where today's logic differs from the log.

use std::path::{Path, PathBuf};
use std::time::Instant;

use voice_stt::{Error, Lang, Live, RATE, Vad, default_hints, default_model, default_vad_model, final_pass, hint_prompt, load, read_wav, transcribe};

fn main() -> Result<(), Error> {
    let mut model = default_model();
    let mut hints_dir = None;
    let mut wav = None;
    let mut replay = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model = args.next().ok_or("--model needs a path")?.into(),
            "--hints" => hints_dir = Some(PathBuf::from(args.next().ok_or("--hints needs a directory")?)),
            "--wav" => wav = Some(PathBuf::from(args.next().ok_or("--wav needs a file")?)),
            "--replay" => replay = Some(PathBuf::from(args.next().ok_or("--replay needs a log folder")?)),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let started = Instant::now();
    let ctx = load(&model)?;
    eprintln!("Loaded {} in {:.1}s", model.display(), started.elapsed().as_secs_f32());
    match (wav, replay) {
        (_, Some(dir)) => replay_session(&ctx, &dir, hints_dir),
        (Some(wav), None) => compare(&ctx, &wav, hints_dir),
        (None, None) => Err("usage: voice-stt --wav FILE | --replay LOG_DIR  [--model PATH] [--hints DIR]".into()),
    }
}

/// Transcribe `wav` (VAD-trimmed) without and then with hints, printing both.
fn compare(ctx: &whisper_rs::WhisperContext, wav: &Path, hints_dir: Option<PathBuf>) -> Result<(), Error> {
    let prompt = match &hints_dir {
        Some(dir) => hint_prompt(dir)?,
        None => String::new(),
    };
    if !prompt.is_empty() {
        println!("Hint prompt ({} chars):\n  {prompt}\n", prompt.len());
    }
    let audio = read_wav(wav)?;
    println!("{:.1}s of audio", audio.len() as f32 / RATE as f32);
    let audio = match Vad::load(&default_vad_model())?.speech(&audio)? {
        None => return Ok(println!("VAD: no speech")),
        Some(range) => {
            println!("VAD: speech {:.2}s..{:.2}s", range.start as f32 / RATE as f32, range.end as f32 / RATE as f32);
            audio[range].to_vec()
        }
    };
    let runs: &[(&str, &str)] = if prompt.is_empty() { &[("plain", "")] } else { &[("plain", ""), ("hinted", &prompt)] };
    for (label, prompt) in runs {
        let started = Instant::now();
        let text = transcribe(ctx, &audio, prompt)?;
        println!("[{label:>6} {:5.2}s] {text}", started.elapsed().as_secs_f32());
    }
    Ok(())
}

/// Replay a logged session: same audio, same cut points, current logic. Prints one
/// line per pass and, under it, the logged result when that differs.
fn replay_session(ctx: &whisper_rs::WhisperContext, dir: &Path, hints_dir: Option<PathBuf>) -> Result<(), Error> {
    let audio = read_wav(&dir.join("audio.wav"))?;
    let events: Vec<serde_json::Value> = std::fs::read_to_string(dir.join("events.jsonl"))?.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let start = events.iter().find(|e| e["event"] == "start").ok_or("log has no start event")?;
    let use_hints = start["hints"].as_bool().unwrap_or(true) || hints_dir.is_some();
    let prompt = if use_hints { hint_prompt(&hints_dir.unwrap_or_else(default_hints))? } else { String::new() };
    println!("Session {} · {} · hints {}", dir.display(), start["mode"].as_str().unwrap_or("?"), if use_hints { "on" } else { "off" });
    println!("{:>6} {:>6} {:>5}  {:<22} committed ‖ tail", "t", "audio", "secs", "verdict");
    let mut vad = Vad::load(&default_vad_model())?;
    let lang = start["lang"].as_str().and_then(Lang::parse).unwrap_or_default();
    println!("Language: {}", lang.label());
    let mut live = Live::new(lang);
    for old in events.iter().filter(|e| e["event"] == "pass") {
        let cut = ((old["audio"].as_f64().unwrap_or(0.0) * RATE as f64) as usize).min(audio.len());
        let pass = live.step(ctx, &mut vad, &audio[..cut], &prompt)?;
        let line = |verdict: &str, committed: &str, tail: &str| format!("{verdict:<22} {committed} ‖ {tail}");
        let now = line(&pass.verdict, &pass.committed, &pass.tail);
        let conf = pass.confidence.iter().map(|c| format!("{c:.2}")).collect::<Vec<_>>().join(",");
        println!("{:>6.2} {:>6.2} {:>5.2} {conf:>5}  {now}", old["t"].as_f64().unwrap_or(0.0), pass.audio_secs, pass.secs);
        let was = line(old["verdict"].as_str().unwrap_or(""), old["committed"].as_str().unwrap_or(""), old["tail"].as_str().unwrap_or(""));
        if was != now {
            println!("{:>21}  was: {was}", "");
        }
        if !pass.shown() && !pass.raw.is_empty() {
            println!("{:>21}  raw: {}", "", pass.raw);
        }
    }
    let pass = final_pass(ctx, &mut vad, &audio, &prompt, lang)?;
    println!("\nfinal ({:.2}s, conf {:?}): {}", pass.secs, pass.confidence, pass.committed);
    if let Some(old) = events.iter().find(|e| e["event"] == "final") {
        let was = old["committed"].as_str().unwrap_or("");
        if was != pass.committed {
            println!("  was: {was}");
        }
    }
    Ok(())
}
