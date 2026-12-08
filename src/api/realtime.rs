//! WS /v1/realtime: transcription over the OpenAI Realtime API.
//!
//! The client appends base64 PCM16 (16 kHz mono) and ends each turn with
//! `input_audio_buffer.commit`; the transcript comes back as a
//! `conversation.item.input_audio_transcription.completed` event. There is no
//! server-side turn detection and no model to answer with, so events asking
//! for a response are ignored.

use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::response::Response;
use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::api::error::ApiError;
use crate::api::join_parts;
use crate::api::stream::{MAX_WS_FRAME, READ_IDLE_TIMEOUT, pcm16_le};
use crate::api::transcriptions::transcribe_chunks;
use crate::api::verbose::joined_text;
use crate::audio::TARGET_SR;
use crate::chunk::params::VadMode;
use crate::chunk::{first_cut, window_samples};
use crate::engine::TranscribeOptions;
use crate::server::AppState;

#[derive(Deserialize)]
pub struct Params {
    model: Option<String>,
}

pub async fn realtime(
    State(state): State<AppState>,
    Query(params): Query<Params>,
    ws: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    realtime_with_guard(state, params, ws, ())
}

/// Keep the caller's activity guard alive through the upgrade and session.
/// Answers 503 when the server already has as many sessions as it admits.
pub fn realtime_with_guard(
    state: AppState,
    params: Params,
    ws: WebSocketUpgrade,
    guard: impl Send + 'static,
) -> Result<Response, ApiError> {
    let seat = Arc::clone(&state.realtime_sessions)
        .try_acquire_owned()
        .map_err(|_| ApiError::busy())?;
    let ws = ws
        .max_message_size(MAX_WS_FRAME)
        .max_frame_size(MAX_WS_FRAME);
    Ok(ws.on_upgrade(move |mut socket| async move {
        let _guard = (guard, seat);
        let mut session = Session {
            options: TranscribeOptions {
                model: params.model,
                language: state.cfg.language.clone(),
                pnc: state.cfg.pnc,
                itn: state.cfg.itn,
                ..TranscribeOptions::default()
            },
            state,
            audio: Vec::new(),
            turn: Ok(Vec::new()),
            turns: 0,
        };
        if session.run(&mut socket).await.is_ok() {
            let _ = socket.send(Message::Close(None)).await;
        }
    }))
}

/// The peer went away.
struct Disconnected;

struct Session {
    state: AppState,
    options: TranscribeOptions,
    /// Audio not transcribed yet. Never more than one chunk: a full one is
    /// transcribed as it arrives, so the length of a turn costs no memory.
    audio: Vec<f32>,
    /// Text of the chunks of this turn that are done, or why one failed.
    turn: Result<Vec<String>, ApiError>,
    turns: usize,
}

impl Session {
    async fn run(&mut self, socket: &mut WebSocket) -> Result<(), Disconnected> {
        send(socket, &self.describe("session.created")).await?;
        while let Ok(received) = tokio::time::timeout(READ_IDLE_TIMEOUT, socket.recv()).await {
            let text = match received {
                Some(Ok(Message::Text(text))) => text,
                Some(Ok(Message::Binary(_) | Message::Ping(_) | Message::Pong(_))) => continue,
                Some(Ok(Message::Close(_)) | Err(_)) | None => return Err(Disconnected),
            };
            let reply = match serde_json::from_str::<Value>(&text) {
                Ok(event) if event["type"] == "input_audio_buffer.commit" => {
                    self.commit(socket).await?
                }
                Ok(event) => self.handle(&event).await,
                Err(e) => Err(format!("invalid event: {e}")),
            };
            match reply {
                Ok(None) => {}
                Ok(Some(event)) => send(socket, &event).await?,
                Err(message) => {
                    let error = json!({"type": "invalid_request_error", "message": message});
                    send(socket, &json!({"type": "error", "error": error})).await?;
                }
            }
        }
        Ok(())
    }

    /// The event answering `event`, if it has an answer.
    async fn handle(&mut self, event: &Value) -> Result<Option<Value>, String> {
        match event["type"].as_str() {
            Some("session.update" | "transcription_session.update") => {
                self.update(&event["session"])?;
                Ok(Some(self.describe("session.updated")))
            }
            Some("input_audio_buffer.append") => {
                let audio = event["audio"].as_str().ok_or("audio must be a string")?;
                let bytes = BASE64_STANDARD
                    .decode(audio)
                    .map_err(|e| format!("audio is not base64: {e}"))?;
                self.audio.extend(pcm16_le(&bytes)?);
                self.transcribe_full_chunks().await;
                Ok(None)
            }
            Some("input_audio_buffer.clear") => {
                self.audio.clear();
                self.turn = Ok(Vec::new());
                Ok(Some(json!({"type": "input_audio_buffer.cleared"})))
            }
            Some(_) => Ok(None),
            None => Err("event has no type".to_string()),
        }
    }

    /// Apply the settings this server has. The GA and the beta event spell the
    /// language and the audio format differently.
    fn update(&mut self, session: &Value) -> Result<(), String> {
        if !session.is_object() {
            return Err("session must be an object".to_string());
        }
        let input = &session["audio"]["input"];
        let format = &input["format"];
        let supported = format["type"] == "audio/pcm" && format["rate"] == TARGET_SR;
        // The beta name "pcm16" means 24 kHz. A client that names no format
        // follows the one `session.created` states.
        if (!format.is_null() && !supported) || !session["input_audio_format"].is_null() {
            return Err(format!("input audio must be audio/pcm at {TARGET_SR} Hz"));
        }
        for transcription in [
            &input["transcription"],
            &session["input_audio_transcription"],
        ] {
            match &transcription["language"] {
                Value::Null => {}
                Value::String(language) => self.options.language = Some(language.clone()),
                _ => return Err("language must be a string".to_string()),
            }
        }
        Ok(())
    }

    async fn transcribe_full_chunks(&mut self) {
        let max_sec = self.state.chunk_max_sec(self.options.model.as_deref());
        while self.audio.len() > window_samples(max_sec) {
            let cut = first_cut(&self.audio, max_sec, self.state.cfg.vad_threshold);
            let rest = self.audio.split_off(cut);
            let chunk = std::mem::replace(&mut self.audio, rest);
            self.transcribe(&chunk).await;
        }
    }

    async fn transcribe(&mut self, pcm: &[f32]) {
        let Ok(done) = &mut self.turn else {
            return; // The turn has already failed.
        };
        let model = self
            .state
            .engine
            .resolve_model(self.options.model.as_deref());
        let options = Arc::new(self.options.clone());
        let vad_mode = if self.state.engine.has_vad() {
            VadMode::Silero
        } else {
            VadMode::Energy
        };
        let vad_parameters = match self.state.cfg.vad_parameters() {
            Ok(parameters) => parameters,
            Err(error) => {
                self.turn = Err(ApiError::internal(format!(
                    "invalid Silero VAD configuration: {error}"
                )));
                return;
            }
        };
        match transcribe_chunks(
            &self.state,
            pcm,
            options,
            model.as_ref(),
            vad_mode,
            vad_parameters,
        )
        .await
        {
            Ok(chunks) => done.push(joined_text(&chunks)),
            Err(e) => self.turn = Err(e),
        }
    }

    async fn commit(
        &mut self,
        socket: &mut WebSocket,
    ) -> Result<Result<Option<Value>, String>, Disconnected> {
        if self.audio.is_empty() && self.turn.as_ref().is_ok_and(Vec::is_empty) {
            return Ok(Err("the audio buffer is empty".to_string()));
        }
        self.turns += 1;
        let id = format!("item_{}", self.turns);
        let committed = json!({"type": "input_audio_buffer.committed", "item_id": id});
        send(socket, &committed).await?;
        let rest = std::mem::take(&mut self.audio);
        if !rest.is_empty() {
            self.transcribe(&rest).await;
        }
        let prefix = "conversation.item.input_audio_transcription";
        Ok(Ok(Some(
            match std::mem::replace(&mut self.turn, Ok(Vec::new())) {
                Ok(parts) => json!({
                    "type": format!("{prefix}.completed"),
                    "item_id": id,
                    "content_index": 0,
                    "transcript": join_parts(parts.iter().map(String::as_str)),
                }),
                Err(e) => json!({
                    "type": format!("{prefix}.failed"),
                    "item_id": id,
                    "content_index": 0,
                    "error": {"type": e.error_type, "message": e.message},
                }),
            },
        )))
    }

    fn describe(&self, kind: &str) -> Value {
        json!({
            "type": kind,
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": TARGET_SR},
                        "transcription": {
                            "model": self.options.model,
                            "language": self.options.language,
                        },
                        "turn_detection": null,
                    }
                },
            },
        })
    }
}

async fn send(socket: &mut WebSocket, event: &Value) -> Result<(), Disconnected> {
    socket
        .send(Message::Text(event.to_string().into()))
        .await
        .map_err(|_| Disconnected)
}
