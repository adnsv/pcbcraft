//! The client for a local whisper.cpp server (`whisper-server`, prebuilt in whisper.cpp's
//! releases): POST a 16 kHz mono WAV to `/inference` and read `verbose_json`. The server
//! has no authentication, so only addresses on this computer are accepted.

use std::time::Duration;

use crate::stt::Lang;
use crate::{Error, RATE};

/// Where PCBCraft looks for the speech server unless told otherwise. whisper-server's own
/// default port, 8080, is a common development port, so start it with `--port 8178`.
pub const DEFAULT_ADDRESS: &str = "http://127.0.0.1:8178";

/// The largest reply read from the server.
const MAX_REPLY: u64 = 4 * 1024 * 1024;

/// One transcription: the text of the segments Whisper rates as speech, plus what was
/// heard in full and per-segment scores, for the session log.
pub(crate) struct Transcript {
    pub(crate) text: String,
    pub(crate) raw: String,
    pub(crate) no_speech: Vec<f32>,
    pub(crate) confidence: Vec<f32>,
}

/// A whisper.cpp server on this computer.
#[derive(Clone, Debug)]
pub(crate) struct Server {
    /// `http://host:port` without a trailing slash.
    base: String,
}

impl Server {
    /// Accept `address` (`http://127.0.0.1:8178`, `localhost:8178`, …) when it names this
    /// computer over plain HTTP; otherwise explain why not.
    pub(crate) fn new(address: &str) -> Result<Self, String> {
        let address = address.trim().trim_end_matches('/');
        let rest = address.strip_prefix("http://").unwrap_or(address);
        if rest.contains("://") {
            return Err(format!("The speech server address must start with http:// ({address})."));
        }
        let host = match rest.strip_prefix('[') {
            Some(v6) => v6.split(']').next().unwrap_or_default(),
            None => rest.split([':', '/']).next().unwrap_or_default(),
        };
        if !matches!(host.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "::1") {
            return Err(format!("The speech server must run on this computer (127.0.0.1 or localhost), not {host}."));
        }
        Ok(Self { base: format!("http://{rest}") })
    }

    /// The address as shown to people.
    pub(crate) fn address(&self) -> &str {
        &self.base
    }

    /// Wait up to `limit` for the server to answer `/health`. `Ok(true)` once it is ready,
    /// `Ok(false)` while it is still loading its model, an error when nothing answers.
    pub(crate) fn health(&self, limit: Duration) -> Result<bool, Error> {
        let (status, _) = self.call(None, limit).map_err(|e| self.unreachable(&e))?;
        Ok(status == 200)
    }

    /// Transcribe 16 kHz mono `audio`, seeding Whisper with `prompt`. `vad` asks the server
    /// to cut non-speech with its own voice detection; a server started without a VAD model
    /// is asked again without it.
    pub(crate) fn transcribe(&self, audio: &[f32], prompt: &str, lang: Lang, vad: bool) -> Result<Transcript, Error> {
        // Whisper needs at least one second; pad short clips with silence.
        let mut padded = audio.to_vec();
        padded.resize(padded.len().max(RATE as usize + RATE as usize / 10), 0.0);
        let wav = wav(&padded);
        let limit = Duration::from_secs(10) + Duration::from_secs_f32(padded.len() as f32 / RATE as f32);
        let (language, translate) = lang.fields();
        let mut fields = vec![
            ("response_format", "verbose_json"),
            ("temperature", "0.0"),
            ("temperature_inc", "0.0"),
            ("language", language),
            ("translate", if translate { "true" } else { "false" }),
            ("no_timestamps", "true"),
            ("suppress_nst", "true"),
            ("no_language_probabilities", "true"),
            ("prompt", prompt),
        ];
        if vad {
            fields.push(("vad", "true"));
        }
        let (status, body) = self.call(Some(multipart(&fields, &wav)), limit).map_err(|e| self.unreachable(&e))?;
        if status != 200 {
            if vad {
                return self.transcribe(audio, prompt, lang, false);
            }
            let reply = String::from_utf8_lossy(&body);
            return Err(format!("The speech server answered {status}: {}", reply.trim().chars().take(200).collect::<String>()).into());
        }
        parse(&body)
    }

    /// GET `/health` (no form) or POST the form to `/inference`; any status is an answer.
    fn call(&self, form: Option<(String, Vec<u8>)>, limit: Duration) -> Result<(u16, Vec<u8>), ureq::Error> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(limit))
            .timeout_connect(Some(Duration::from_secs(2)))
            .max_redirects(0)
            .user_agent("PCBCraft")
            .build()
            .into();
        let mut response = match form {
            Some((boundary, body)) => agent
                .post(format!("{}/inference", self.base))
                .header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
                .send(&body[..])?,
            None => agent.get(format!("{}/health", self.base)).call()?,
        };
        let body = response.body_mut().with_config().limit(MAX_REPLY).read_to_vec()?;
        Ok((response.status().as_u16(), body))
    }

    /// The message for a server that did not answer: not running when nothing accepted the
    /// connection, otherwise what went wrong.
    fn unreachable(&self, error: &ureq::Error) -> Error {
        use ureq::{Error as E, Timeout};
        let not_running = match error {
            E::ConnectionFailed | E::HostNotFound | E::Timeout(Timeout::Connect | Timeout::Resolve) => true,
            E::Io(io) => io.kind() == std::io::ErrorKind::ConnectionRefused,
            _ => false,
        };
        if not_running {
            format!(
                "The speech server isn't running at {}. Start it (Start menu → Whisper Server → Start Whisper Server), then try again.",
                self.base
            )
        } else {
            format!("The speech server at {} didn't answer: {error}.", self.base)
        }
        .into()
    }
}

/// Read `verbose_json`: segments Whisper rates as likely silence (no-speech probability
/// 0.6 or more) are left out of `text`.
fn parse(body: &[u8]) -> Result<Transcript, Error> {
    let reply: serde_json::Value = serde_json::from_slice(body).map_err(|e| format!("The speech server's reply is not JSON: {e}"))?;
    let mut transcript = Transcript { text: String::new(), raw: String::new(), no_speech: Vec::new(), confidence: Vec::new() };
    for segment in reply["segments"].as_array().into_iter().flatten() {
        let words = segment["text"].as_str().unwrap_or_default();
        let no_speech = segment["no_speech_prob"].as_f64().unwrap_or(0.0) as f32;
        transcript.raw.push_str(words);
        transcript.no_speech.push(no_speech);
        transcript.confidence.push(segment["avg_logprob"].as_f64().map_or(0.0, f64::exp) as f32);
        if no_speech < 0.6 {
            transcript.text.push_str(words);
        }
    }
    transcript.raw = transcript.raw.trim().to_owned();
    Ok(transcript)
}

/// 16-bit mono WAV bytes for 16 kHz `audio`.
fn wav(audio: &[f32]) -> Vec<u8> {
    let data = (audio.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&RATE.to_le_bytes());
    out.extend_from_slice(&(RATE * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for sample in audio {
        out.extend_from_slice(&((sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16).to_le_bytes());
    }
    out
}

/// A `multipart/form-data` body with `fields` and the WAV as `file`, and its boundary.
fn multipart(fields: &[(&str, &str)], wav: &[u8]) -> (String, Vec<u8>) {
    let boundary =
        format!("pcbcraft-voice-{:016x}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64));
    let mut body = Vec::with_capacity(wav.len() + 2048);
    for (name, value) in fields {
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes());
    }
    body.extend_from_slice(
        format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n")
            .as_bytes(),
    );
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (boundary, body)
}

#[cfg(test)]
mod tests {
    use super::{Server, parse};

    /// Only plain HTTP addresses on this computer are accepted.
    #[test]
    fn accepts_only_this_computer() {
        for ok in ["http://127.0.0.1:8178", "localhost:8178", "http://[::1]:8178/", " http://LOCALHOST:9000 "] {
            assert!(Server::new(ok).is_ok(), "{ok}");
        }
        for bad in ["http://192.168.1.5:8178", "https://127.0.0.1:8178", "http://example.com", "http://127.0.0.1.evil.com:80"] {
            assert!(Server::new(bad).is_err(), "{bad}");
        }
        assert_eq!(Server::new("localhost:8178/").map(|s| s.address().to_owned()), Ok("http://localhost:8178".to_owned()));
    }

    /// Segments rated as silence stay out of the text but are logged.
    #[test]
    fn reads_verbose_json() {
        let body = br#"{"segments":[{"text":" Move R1","no_speech_prob":0.01,"avg_logprob":-0.1},{"text":" Thank you.","no_speech_prob":0.9,"avg_logprob":-1.0}]}"#;
        let transcript = parse(body).map_err(|e| e.to_string());
        let transcript = transcript.as_ref().map(|t| (t.text.as_str(), t.raw.as_str(), t.no_speech.len()));
        assert_eq!(transcript, Ok((" Move R1", "Move R1 Thank you.", 2)));
    }
}
