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

use crate::api::stream::{MAX_WS_FRAME, READ_IDLE_TIMEOUT, pcm16_le};
use crate::api::transcriptions::transcribe_chunks;
use crate::api::verbose::joined_text;
use crate::audio::{TARGET_SR, samples_to_sec};
use crate::engine::TranscribeOptions;
use crate::server::AppState;

/// Longest turn a client may buffer before it commits, in seconds.
const MAX_TURN_SEC: f32 = 600.0;

#[derive(Deserialize)]
pub struct Params {
    model: Option<String>,
}

pub async fn realtime(
    State(state): State<AppState>,
    Query(params): Query<Params>,
    ws: WebSocketUpgrade,
) -> Response {
    realtime_with_guard(state, params, ws, ())
}

/// Keep the caller's activity guard alive through the upgrade and session.
pub fn realtime_with_guard(
    state: AppState,
    params: Params,
    ws: WebSocketUpgrade,
    guard: impl Send + 'static,
) -> Response {
    let ws = ws
        .max_message_size(MAX_WS_FRAME)
        .max_frame_size(MAX_WS_FRAME);
    ws.on_upgrade(move |socket| async move {
        let _guard = guard;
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
            turns: 0,
        };
        session.run(socket).await;
    })
}

struct Session {
    state: AppState,
    options: TranscribeOptions,
    /// Audio appended since the last commit.
    audio: Vec<f32>,
    turns: usize,
}

impl Session {
    async fn run(&mut self, mut socket: WebSocket) {
        if !send(&mut socket, &self.describe("session.created")).await {
            return;
        }
        while let Ok(Some(Ok(message))) =
            tokio::time::timeout(READ_IDLE_TIMEOUT, socket.recv()).await
        {
            let text = match message {
                Message::Text(text) => text,
                Message::Close(_) => return,
                Message::Binary(_) | Message::Ping(_) | Message::Pong(_) => continue,
            };
            let reply = match serde_json::from_str(&text) {
                Ok(event) => self.handle(&mut socket, &event).await,
                Err(e) => Err(format!("invalid event: {e}")),
            };
            let event = match reply {
                Ok(None) => continue,
                Ok(Some(event)) => event,
                Err(message) => json!({
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": message},
                }),
            };
            if !send(&mut socket, &event).await {
                return;
            }
        }
        let _ = socket.send(Message::Close(None)).await;
    }

    /// The event answering `event`, if it has an answer.
    async fn handle(
        &mut self,
        socket: &mut WebSocket,
        event: &Value,
    ) -> Result<Option<Value>, String> {
        match event["type"].as_str().unwrap_or_default() {
            "session.update" | "transcription_session.update" => {
                self.update(&event["session"])?;
                Ok(Some(self.describe("session.updated")))
            }
            "input_audio_buffer.append" => {
                let audio = event["audio"].as_str().unwrap_or_default();
                let bytes = BASE64_STANDARD
                    .decode(audio)
                    .map_err(|e| format!("audio is not base64: {e}"))?;
                let pcm = pcm16_le(&bytes)?;
                if samples_to_sec(self.audio.len() + pcm.len()) > MAX_TURN_SEC {
                    return Err(format!("more than {MAX_TURN_SEC} s without a commit"));
                }
                self.audio.extend(pcm);
                Ok(None)
            }
            "input_audio_buffer.clear" => {
                self.audio.clear();
                Ok(Some(json!({"type": "input_audio_buffer.cleared"})))
            }
            "input_audio_buffer.commit" => self.commit(socket).await.map(Some),
            _ => Ok(None),
        }
    }

    /// Apply the settings this server has. The GA and the beta event spell the
    /// language and the audio format differently.
    fn update(&mut self, session: &Value) -> Result<(), String> {
        let input = &session["audio"]["input"];
        if let Some(rate) = input["format"]["rate"].as_u64()
            && rate != TARGET_SR as u64
        {
            return Err(format!("input audio must be {TARGET_SR} Hz, not {rate}"));
        }
        let language = [
            &input["transcription"],
            &session["input_audio_transcription"],
        ]
        .iter()
        .find_map(|t| t["language"].as_str());
        if let Some(language) = language {
            self.options.language = Some(language.to_string());
        }
        Ok(())
    }

    async fn commit(&mut self, socket: &mut WebSocket) -> Result<Value, String> {
        if self.audio.is_empty() {
            return Err("the audio buffer is empty".to_string());
        }
        self.turns += 1;
        let id = format!("item_{}", self.turns);
        let pcm = std::mem::take(&mut self.audio);
        send(
            socket,
            &json!({"type": "input_audio_buffer.committed", "item_id": id}),
        )
        .await;
        let model = self
            .state
            .engine
            .resolve_model(self.options.model.as_deref());
        let options = Arc::new(self.options.clone());
        Ok(
            match transcribe_chunks(&self.state, &pcm, options, model.as_ref()).await {
                Ok(chunks) => json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": id,
                    "content_index": 0,
                    "transcript": joined_text(&chunks),
                }),
                Err(e) => json!({
                    "type": "conversation.item.input_audio_transcription.failed",
                    "item_id": id,
                    "content_index": 0,
                    "error": {"type": e.error_type, "message": e.message},
                }),
            },
        )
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

async fn send(socket: &mut WebSocket, event: &Value) -> bool {
    socket
        .send(Message::Text(event.to_string().into()))
        .await
        .is_ok()
}
