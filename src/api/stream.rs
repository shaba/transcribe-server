//! WS /v1/audio/stream: streaming transcription over WebSocket.
//!
//! Protocol (control frames are JSON text):
//!   client -> {"type":"start","model":"<alias>"?,"language":"ru"?,
//!              "pnc":true?,"itn":false?}
//!   client -> binary PCM16LE mono 16 kHz frames (any framing)
//!   client -> {"type":"stop"}
//!   server -> {"type":"tentative","text":"...","committed":"...","tentative":"..."}
//!   server -> {"type":"partial","text":"...","committed":"...","tentative":""}
//!   server -> {"type":"final","text":"...","committed":"...","tentative":""}
//!   server -> {"type":"error","message":"..."}  on any error, then closes
//!
//! Models with a native stream are fed directly; the rest use a commit
//! window and re-decode only the uncommitted tail. Binary frames are only
//! valid after start and must contain a whole number of PCM16LE samples.

use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use serde::Deserialize;
use serde_json::json;

use crate::api::{exec, join_parts};
use crate::audio::TARGET_SR;
use crate::chunk::{first_cut, window_samples};
use crate::engine::{EngineError, StreamUpdate, SttStream, Task, TranscribeOptions, Transcript};
use crate::server::AppState;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Command {
    Start {
        model: Option<String>,
        language: Option<String>,
        pnc: Option<bool>,
        itn: Option<bool>,
    },
    Stop,
}

enum SessionEnd {
    /// Final frame sent; close normally.
    Completed,
    /// Protocol or engine failure: send an error frame, then close.
    Error(String),
    /// Peer went away (transport error or close without stop).
    Disconnected,
}

/// Placeholder for callers that do not need an activity guard.
struct NoGuard;

pub async fn stream(State(state): State<AppState>, ws: WebSocketUpgrade) -> Response {
    stream_with_guard(state, ws, NoGuard)
}

/// Keep the caller's activity guard alive through the upgrade and session.
pub fn stream_with_guard(
    state: AppState,
    ws: WebSocketUpgrade,
    guard: impl Send + 'static,
) -> Response {
    // A single frame is turned into an f32 buffer inline; cap it so one
    // client cannot pin the current-thread runtime with a huge allocation.
    let ws = ws
        .max_message_size(MAX_WS_FRAME)
        .max_frame_size(MAX_WS_FRAME);
    ws.on_upgrade(move |socket| async move {
        let _guard = guard;
        handle(socket, state).await;
    })
}

async fn handle(mut socket: WebSocket, state: AppState) {
    match run_session(&mut socket, &state).await {
        SessionEnd::Error(message) => {
            let frame = json!({"type": "error", "message": message}).to_string();
            let _ = socket.send(Message::Text(frame.into())).await;
            let _ = socket.send(Message::Close(None)).await;
        }
        SessionEnd::Completed => {
            let _ = socket.send(Message::Close(None)).await;
        }
        SessionEnd::Disconnected => {}
    }
}

/// PCM16LE bytes -> f32 samples, rejecting a dangling byte.
pub(super) fn pcm16_le(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(2) {
        return Err("odd-length binary frame: expected whole PCM16LE samples".to_string());
    }
    // as_chunks rather than chunks_exact: the odd byte is already rejected,
    // so the remainder is empty and the array chunks go straight into
    // from_le_bytes without re-indexing.
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|sample| f32::from(i16::from_le_bytes(*sample)) / 32768.0)
        .collect())
}

async fn blocking_call<F>(
    stream: &Arc<Mutex<Box<dyn SttStream>>>,
    op: F,
) -> Result<StreamUpdate, SessionEnd>
where
    F: FnOnce(&mut dyn SttStream) -> Result<StreamUpdate, EngineError> + Send + 'static,
{
    let stream = Arc::clone(stream);
    match tokio::task::spawn_blocking(move || op(&mut **crate::lock_unpoisoned(&stream))).await {
        Ok(Ok(update)) => Ok(update),
        Ok(Err(e)) => Err(SessionEnd::Error(e.to_string())),
        Err(e) => Err(SessionEnd::Error(format!("stream task failed: {e}"))),
    }
}

async fn native_feed(
    stream: &Arc<Mutex<Box<dyn SttStream>>>,
    pcm: Vec<f32>,
) -> Result<StreamUpdate, SessionEnd> {
    blocking_call(stream, move |stream| stream.feed(&pcm)).await
}

async fn native_finalize(
    stream: &Arc<Mutex<Box<dyn SttStream>>>,
) -> Result<StreamUpdate, SessionEnd> {
    blocking_call(stream, |stream| stream.finalize()).await
}

enum Incoming {
    Binary(Vec<u8>),
    Stop,
}

async fn next_message(socket: &mut WebSocket) -> Result<Message, SessionEnd> {
    match tokio::time::timeout(READ_IDLE_TIMEOUT, socket.recv()).await {
        Ok(Some(Ok(message))) => Ok(message),
        Ok(Some(Err(_)) | None) => Err(SessionEnd::Disconnected),
        Err(_) => Err(SessionEnd::Error("stream idle timeout".to_string())),
    }
}

/// Next binary frame or `stop`; close, ping, pong and duplicate start are
/// resolved here so both stream paths share one protocol implementation.
async fn next_command(socket: &mut WebSocket) -> Result<Incoming, SessionEnd> {
    loop {
        match next_message(socket).await? {
            Message::Binary(bytes) => return Ok(Incoming::Binary(bytes.to_vec())),
            Message::Text(text) => match parse_command(&text) {
                Ok(Command::Stop) => return Ok(Incoming::Stop),
                Ok(Command::Start { .. }) => {
                    return Err(SessionEnd::Error("duplicate start".to_string()));
                }
                Err(message) => return Err(SessionEnd::Error(message)),
            },
            Message::Close(_) => return Err(SessionEnd::Disconnected),
            Message::Ping(_) | Message::Pong(_) => {}
        }
    }
}

fn final_text(update: &StreamUpdate) -> String {
    if update.full.trim().is_empty() {
        update.committed.clone()
    } else {
        update.full.clone()
    }
}

async fn send_event(
    socket: &mut WebSocket,
    kind: &str,
    text: &str,
    committed: &str,
    tentative: &str,
) -> bool {
    let frame = json!({
        "type": kind,
        "text": text,
        "committed": committed,
        "tentative": tentative
    })
    .to_string();
    socket.send(Message::Text(frame.into())).await.is_ok()
}

struct NativeStream {
    stream: Arc<Mutex<Box<dyn SttStream>>>,
    last_committed: String,
}

impl NativeStream {
    fn new(stream: Box<dyn SttStream>) -> Self {
        Self {
            stream: Arc::new(Mutex::new(stream)),
            last_committed: String::new(),
        }
    }

    async fn on_binary(
        &mut self,
        socket: &mut WebSocket,
        bytes: Vec<u8>,
    ) -> Result<(), SessionEnd> {
        let pcm = pcm16_le(&bytes).map_err(SessionEnd::Error)?;
        let update = native_feed(&self.stream, pcm).await?;
        if update.committed_changed {
            let delta = update
                .committed
                .strip_prefix(&self.last_committed)
                .unwrap_or(&update.committed)
                .to_string();
            self.last_committed = update.committed.clone();
            if !delta.is_empty()
                && !send_event(socket, "partial", &delta, &update.committed, "").await
            {
                return Err(SessionEnd::Disconnected);
            }
        }
        if update.tentative_changed
            && !update.tentative.trim().is_empty()
            && !send_event(
                socket,
                "tentative",
                &update.tentative,
                &update.committed,
                &update.tentative,
            )
            .await
        {
            return Err(SessionEnd::Disconnected);
        }
        if update.is_final {
            let text = final_text(&update);
            if !send_event(socket, "final", &text, &text, "").await {
                return Err(SessionEnd::Disconnected);
            }
            return Err(SessionEnd::Completed);
        }
        Ok(())
    }

    async fn finish(self, socket: &mut WebSocket) -> SessionEnd {
        let update = match native_finalize(&self.stream).await {
            Ok(update) => update,
            Err(end) => return end,
        };
        let text = final_text(&update);
        if !send_event(socket, "final", &text, &text, "").await {
            return SessionEnd::Disconnected;
        }
        SessionEnd::Completed
    }
}

struct ChunkedStream {
    state: AppState,
    options: Arc<TranscribeOptions>,
    window_sec: f32,
    window_len: usize,
    hop_len: usize,
    // Shared, not owned: a tentative decode hands the engine a range of this
    // buffer, so the blocking call can borrow it without the stream copying
    // the whole tail on every hop. `Arc::make_mut` only reallocates when a
    // decode still holds a snapshot, which the awaited call rules out.
    buffer: Arc<Vec<f32>>,
    committed: Vec<String>,
    last_preview: usize,
    stable_prefix: String,
    pending_prefix: String,
    agreement: usize,
    last_hypothesis: String,
}

impl ChunkedStream {
    fn new(state: &AppState, options: Arc<TranscribeOptions>) -> Self {
        let window_sec = state
            .chunk_max_sec(options.model.as_deref())
            .min(state.cfg.stream_window_sec);
        let window_len = window_samples(window_sec);
        let hop_sec = state.cfg.stream_hop_sec.min(window_sec);
        Self {
            state: state.clone(),
            options,
            window_sec,
            window_len,
            hop_len: window_samples(hop_sec),
            buffer: Arc::new(Vec::new()),
            committed: Vec::new(),
            last_preview: 0,
            stable_prefix: String::new(),
            pending_prefix: String::new(),
            agreement: 0,
            last_hypothesis: String::new(),
        }
    }

    async fn on_binary(
        &mut self,
        socket: &mut WebSocket,
        bytes: Vec<u8>,
    ) -> Result<(), SessionEnd> {
        let pcm = pcm16_le(&bytes).map_err(SessionEnd::Error)?;
        Arc::make_mut(&mut self.buffer).extend(pcm);
        // Commit full windows first; a silence near the window end is
        // preferred, otherwise the window edge cuts.
        while self.buffer.len() >= self.window_len {
            let cut = first_cut(&self.buffer, self.window_sec, self.state.cfg.vad_threshold);
            let state = self.state.clone();
            let options = Arc::clone(&self.options);
            let text = match transcribe(&state, Arc::clone(&self.buffer), 0..cut, &options).await {
                Ok(transcript) => transcript.text,
                Err(end) => return Err(end),
            };
            // Drain only after the decode returned, so its snapshot is gone
            // and `make_mut` mutates in place instead of copying.
            Arc::make_mut(&mut self.buffer).drain(..cut);
            self.committed.push(text.clone());
            self.stable_prefix.clear();
            self.pending_prefix.clear();
            self.agreement = 0;
            self.last_hypothesis.clear();
            let display = committed_text(&self.committed);
            if !send_event(socket, "partial", &text, &display, "").await {
                return Err(SessionEnd::Disconnected);
            }
            self.last_preview = 0;
        }
        // Re-decode only the uncommitted tail, at most once per hop.
        if self.buffer.len() >= self.hop_len
            && self.buffer.len() - self.last_preview >= self.hop_len
        {
            let state = self.state.clone();
            let options = Arc::clone(&self.options);
            let tail_len = self.buffer.len();
            let transcript =
                match transcribe(&state, Arc::clone(&self.buffer), 0..tail_len, &options).await {
                    Ok(transcript) => transcript,
                    Err(end) => return Err(end),
                };
            let text = &transcript.text;
            self.last_preview = self.buffer.len();
            let candidate = word_boundary(common_prefix(&self.last_hypothesis, text)).to_string();
            let stable_before = self.stable_prefix.clone();
            if candidate.starts_with(&self.stable_prefix)
                && candidate.len() > self.stable_prefix.len()
            {
                if candidate == self.pending_prefix {
                    self.agreement += 1;
                } else {
                    self.pending_prefix = candidate;
                    self.agreement = 1;
                }
                if self.agreement >= STABLE_AGREEMENT {
                    self.stable_prefix = self.pending_prefix.clone();
                    self.agreement = 0;
                }
            } else if !self.stable_prefix.is_empty() && !text.starts_with(&self.stable_prefix) {
                // The hypothesis diverged from what was shown as stable.
                // Commit is display-only, so drop it rather than showing
                // text the model no longer produces.
                self.stable_prefix.clear();
                self.pending_prefix.clear();
                self.agreement = 0;
            }
            // An agreed prefix is placed in the audio and its samples are
            // dropped for real, so the next tail decode starts after it. The
            // transcript's timed rows must reproduce its text exactly; when
            // they cannot (a different subword scheme, post-processing) the
            // prefix stays display-only and the audio is kept, because
            // dropping the wrong samples would lose speech.
            let mut committed_now = None;
            if !self.stable_prefix.is_empty()
                && let Some(end) = prefix_end_sec(&transcript, &self.stable_prefix)
            {
                let samples = ((end * TARGET_SR as f32) as usize).min(self.buffer.len());
                // A word-boundary prefix is a strict prefix of the
                // hypothesis, so its audio cannot be the whole buffer. A
                // boundary at the very end means the row times are too coarse
                // to place this text; keep the audio rather than draining a
                // tail that still carries speech.
                if samples > 0 && samples < self.buffer.len() {
                    committed_now = Some(std::mem::take(&mut self.stable_prefix));
                    self.pending_prefix.clear();
                    self.agreement = 0;
                    self.last_hypothesis.clear();
                    Arc::make_mut(&mut self.buffer).drain(..samples);
                    self.last_preview = self.buffer.len();
                }
            }
            if !text.is_empty() && committed_now.is_none() {
                self.last_hypothesis = text.clone();
            }
            if let Some(prefix) = &committed_now {
                self.committed.push(prefix.clone());
                // The trimmed prefix is a committed chunk of its own, so it
                // travels through partial.text: a client that only appends
                // partial.text must not lose it, and this is also its commit
                // notification.
                let display = committed_text(&self.committed);
                if !send_event(socket, "partial", prefix, &display, "").await {
                    return Err(SessionEnd::Disconnected);
                }
            }
            let display = display_with_stable(&self.committed, &self.stable_prefix);
            // The volatile tail is what the hypothesis says after the text
            // already shown or committed at its front.
            let shown = committed_now.as_deref().unwrap_or(&self.stable_prefix);
            let volatile = text.strip_prefix(shown).unwrap_or(text).to_string();
            if (self.stable_prefix != stable_before || !volatile.trim().is_empty())
                && !send_event(socket, "tentative", &volatile, &display, &volatile).await
            {
                return Err(SessionEnd::Disconnected);
            }
        }
        Ok(())
    }

    async fn finish(mut self, socket: &mut WebSocket) -> SessionEnd {
        if !self.buffer.is_empty() {
            let remainder = std::mem::take(&mut self.buffer);
            let len = remainder.len();
            let state = self.state.clone();
            let options = Arc::clone(&self.options);
            match transcribe(&state, remainder, 0..len, &options).await {
                Ok(transcript) => self.committed.push(transcript.text),
                Err(end) => return end,
            }
        }
        let final_text = committed_text(&self.committed);
        if !send_event(socket, "final", &final_text, &final_text, "").await {
            return SessionEnd::Disconnected;
        }
        SessionEnd::Completed
    }
}

enum StreamSession {
    Native(NativeStream),
    Chunked(ChunkedStream),
}

impl StreamSession {
    async fn on_binary(
        &mut self,
        socket: &mut WebSocket,
        bytes: Vec<u8>,
    ) -> Result<(), SessionEnd> {
        match self {
            StreamSession::Native(session) => session.on_binary(socket, bytes).await,
            StreamSession::Chunked(session) => session.on_binary(socket, bytes).await,
        }
    }

    async fn finish(self, socket: &mut WebSocket) -> SessionEnd {
        match self {
            StreamSession::Native(session) => session.finish(socket).await,
            StreamSession::Chunked(session) => session.finish(socket).await,
        }
    }
}

async fn run_session(socket: &mut WebSocket, state: &AppState) -> SessionEnd {
    // A caller that opens the socket and never sends start must not hold the
    // engine lease forever: the on-demand worker would never retire.
    let start = match tokio::time::timeout(START_TIMEOUT, wait_for_start(socket)).await {
        Ok(Ok(session)) => session,
        Ok(Err(end)) => return end,
        Err(_) => return SessionEnd::Error("no start frame".to_string()),
    };
    let options = Arc::new(start_options(state, start));
    // A model with a native stream owns the whole session: feed it directly
    // and let the family decide when text commits. GigaAM and whisper return
    // None here and take the chunked fallback.
    let mut session = match state.engine.start_stream(&options) {
        Ok(Some(stream)) => StreamSession::Native(NativeStream::new(stream)),
        Ok(None) => StreamSession::Chunked(ChunkedStream::new(state, options)),
        Err(e) => return SessionEnd::Error(e.to_string()),
    };
    loop {
        match next_command(socket).await {
            Ok(Incoming::Binary(bytes)) => {
                if let Err(end) = session.on_binary(socket, bytes).await {
                    return end;
                }
            }
            Ok(Incoming::Stop) => break,
            Err(end) => return end,
        }
    }
    session.finish(socket).await
}

/// Fold the server defaults into the start frame. Kept separate so the
/// protocol-to-options mapping can be unit-tested without a socket.
fn start_options(state: &AppState, start: Start) -> TranscribeOptions {
    TranscribeOptions {
        model: start.model,
        // Streaming dictation is transcription; a translation stream would
        // need a protocol for the target language and has no caller yet.
        task: Task::Transcribe,
        language: start.language.or_else(|| state.cfg.language.clone()),
        target_language: None,
        pnc: start.pnc.or(state.cfg.pnc),
        itn: start.itn.or(state.cfg.itn),
    }
}

/// A stable word prefix shared by two hypotheses.
fn common_prefix<'a>(a: &'a str, b: &str) -> &'a str {
    let mut end = 0;
    for ((offset, left), right) in a.char_indices().zip(b.chars()) {
        if left != right {
            break;
        }
        end = offset + left.len_utf8();
    }
    &a[..end]
}

/// Trim a common prefix back to the last complete word, so a half-received
/// word is never committed.
fn word_boundary(prefix: &str) -> &str {
    match prefix.rfind(char::is_whitespace) {
        Some(index) => prefix[..index].trim_end(),
        None => "",
    }
}

/// End of the audio `prefix` covers, in seconds, when the finest timed rows
/// rebuild the transcript text exactly.
///
/// The crate's token rows hold sub-word pieces with a family-specific space
/// marker (`U+2581` for SentencePiece, `U+0120` for GPT2) and the decoder
/// strips one leading space. Rebuild the text the same way and require an
/// exact match with `transcript.text`: a family whose rows do not detokenize
/// byte-for-byte is left un-mapped, because dropping the wrong samples would
/// lose speech. The prefix must also end on a row boundary, which a
/// whitespace-trimmed word prefix does.
fn prefix_end_sec(transcript: &Transcript, prefix: &str) -> Option<f32> {
    let rows = if !transcript.tokens.is_empty() {
        &transcript.tokens
    } else if !transcript.words.is_empty() {
        &transcript.words
    } else {
        &transcript.segments
    };
    let mut rebuilt = String::new();
    let mut ends: Vec<(usize, f32)> = Vec::with_capacity(rows.len());
    let mut first = true;
    for row in rows {
        for ch in row.text.chars() {
            let mapped = match ch {
                '\u{2581}' | '\u{0120}' => ' ',
                other => other,
            };
            if first {
                first = false;
                if mapped == ' ' {
                    continue;
                }
            }
            rebuilt.push(mapped);
        }
        ends.push((rebuilt.len(), row.end));
    }
    if rebuilt != transcript.text {
        return None;
    }
    ends.iter()
        .find_map(|(len, end)| (*len == prefix.len()).then_some(*end))
}

/// Committed chunk text plus the stable prefix of the uncommitted tail.
fn display_with_stable(parts: &[String], stable: &str) -> String {
    let committed = committed_text(parts);
    match (committed.is_empty(), stable.is_empty()) {
        (true, _) => stable.to_string(),
        (false, true) => committed,
        (false, false) => format!("{committed} {stable}"),
    }
}

/// The flicker-free committed prefix that tentative frames extend.
fn committed_text(parts: &[String]) -> String {
    join_parts(parts.iter().map(String::as_str))
}

/// What the start frame asked for, before the server defaults are folded in.
struct Start {
    model: Option<String>,
    language: Option<String>,
    pnc: Option<bool>,
    itn: Option<bool>,
}

/// How long a client may hold the socket open before sending `start`.
const START_TIMEOUT: Duration = Duration::from_secs(30);

/// Consecutive agreeing hypotheses needed before a word prefix is shown as
/// committed. The text is display-only: the audio stays buffered until a real
/// commit window ends, so a rare disagreement can still revise it.
const STABLE_AGREEMENT: usize = 2;

/// How long an established stream may stay silent before it is closed.
pub(super) const READ_IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// Largest WebSocket frame/message accepted, in bytes.
pub(super) const MAX_WS_FRAME: usize = 4 * 1024 * 1024;

/// First phase: only a start command (or ping/pong) is acceptable.
async fn wait_for_start(socket: &mut WebSocket) -> Result<Start, SessionEnd> {
    loop {
        let msg = match socket.recv().await {
            Some(Ok(msg)) => msg,
            Some(Err(_)) | None => return Err(SessionEnd::Disconnected),
        };
        match msg {
            Message::Text(text) => match parse_command(&text) {
                Ok(Command::Start {
                    model,
                    language,
                    pnc,
                    itn,
                }) => {
                    return Ok(Start {
                        model,
                        language,
                        pnc,
                        itn,
                    });
                }
                Ok(Command::Stop) => {
                    return Err(SessionEnd::Error("stop before start".to_string()));
                }
                Err(message) => return Err(SessionEnd::Error(message)),
            },
            Message::Binary(_) => {
                return Err(SessionEnd::Error("binary frame before start".to_string()));
            }
            Message::Close(_) => return Err(SessionEnd::Disconnected),
            Message::Ping(_) | Message::Pong(_) => {}
        }
    }
}

fn parse_command(text: &str) -> Result<Command, String> {
    serde_json::from_str(text).map_err(|e| format!("invalid command: {e}"))
}

async fn transcribe(
    state: &AppState,
    pcm: Arc<Vec<f32>>,
    range: Range<usize>,
    options: &Arc<TranscribeOptions>,
) -> Result<Transcript, SessionEnd> {
    exec::transcribe_range(state, pcm, range, Arc::clone(options), true)
        .await
        .map_err(|e| SessionEnd::Error(e.message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::TimedSpan;

    fn span(start: f32, end: f32, text: &str) -> TimedSpan {
        TimedSpan {
            start,
            end,
            text: text.to_string(),
        }
    }

    #[test]
    fn prefix_end_follows_token_rows_that_reproduce_the_text() {
        let transcript = Transcript {
            text: "hello world".to_string(),
            tokens: vec![
                span(0.0, 0.4, "\u{2581}hello"),
                span(0.4, 0.8, "\u{2581}world"),
            ],
            ..Transcript::default()
        };
        assert_eq!(prefix_end_sec(&transcript, "hello"), Some(0.4));
        assert_eq!(prefix_end_sec(&transcript, "hello world"), Some(0.8));
        // A prefix ending inside a row is not placed: the rest of that row's
        // audio covers text that is not committed yet.
        assert_eq!(prefix_end_sec(&transcript, "hel"), None);
    }

    #[test]
    fn prefix_end_is_skipped_when_rows_do_not_rebuild_the_text() {
        // Post-processed text no longer matches the raw token detokenization.
        let transcript = Transcript {
            text: "Hello, world.".to_string(),
            tokens: vec![
                span(0.0, 0.4, "\u{2581}hello"),
                span(0.4, 0.8, "\u{2581}world"),
            ],
            ..Transcript::default()
        };
        assert_eq!(prefix_end_sec(&transcript, "Hello,"), None);
    }

    #[test]
    fn prefix_end_falls_back_to_word_rows() {
        let transcript = Transcript {
            text: "one two three".to_string(),
            words: vec![
                span(0.0, 0.5, "one"),
                span(0.5, 1.0, " two"),
                span(1.0, 1.5, " three"),
            ],
            ..Transcript::default()
        };
        assert_eq!(prefix_end_sec(&transcript, "one two"), Some(1.0));
    }
}
