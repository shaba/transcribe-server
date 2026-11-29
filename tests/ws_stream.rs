//! Integration tests for the WebSocket streaming endpoint
//! /v1/audio/stream, running against a real server with FakeEngine.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{auth_keys, cfg, sine_frame, spawn_app, spawn_app_with_cfg, spawn_fake_app};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use transcribe_server::engine::fake::FakeEngine;
use transcribe_server::engine::{
    CancelFlag, EngineError, ModelInfo, StreamUpdate, SttEngine, SttStream, TimedSpan,
    TranscribeOptions, Transcript,
};

type WsStream = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

/// Connect to ws://.../v1/audio/stream, optionally with a Bearer key.
async fn connect_ws(base: &str, bearer: Option<&str>) -> WsStream {
    let url = format!("{}/v1/audio/stream", base.replace("http://", "ws://"));
    let mut request = url.into_client_request().expect("ws request");
    if let Some(key) = bearer {
        request.headers_mut().insert(
            "authorization",
            format!("Bearer {key}").parse().expect("header value"),
        );
    }
    let (ws, _) = connect_async(request).await.expect("ws connect");
    ws
}

async fn send_json(ws: &mut WsStream, value: serde_json::Value) {
    ws.send(Message::Text(value.to_string().into()))
        .await
        .expect("send text");
}

/// Next JSON text frame from the server (skipping ping/pong).
async fn recv_json(ws: &mut WsStream) -> serde_json::Value {
    loop {
        let msg = ws
            .next()
            .await
            .expect("connection open")
            .expect("ws message");
        match msg {
            Message::Text(text) => return serde_json::from_str(&text).expect("JSON frame"),
            Message::Ping(_) | Message::Pong(_) => continue,
            other => panic!("expected text frame, got {other:?}"),
        }
    }
}

/// Next non-volatile frame: test assertions about partial/final must not be
/// confused by tentative hypotheses that arrive between commits.
async fn recv_event(ws: &mut WsStream) -> serde_json::Value {
    loop {
        let frame = recv_json(ws).await;
        if frame["type"] != "tentative" {
            return frame;
        }
    }
}

/// After the server closes, the client sees a Close frame and then None.
async fn assert_server_closed(ws: &mut WsStream) {
    loop {
        match ws.next().await {
            None | Some(Err(_)) | Some(Ok(Message::Close(_))) => return,
            Some(Ok(Message::Ping(_))) | Some(Ok(Message::Pong(_))) => continue,
            Some(Ok(other)) => panic!("expected close, got {other:?}"),
        }
    }
}

#[tokio::test]
async fn start_frames_stop_yields_final_text() {
    let base = spawn_fake_app(auth_keys(&["secret"])).await;
    let mut ws = connect_ws(&base, Some("secret")).await;

    send_json(&mut ws, json!({"type": "start"})).await;
    for _ in 0..2 {
        ws.send(Message::Binary(sine_frame(8000).into()))
            .await
            .expect("send binary");
    }
    send_json(&mut ws, json!({"type": "stop"})).await;

    let final_msg = recv_event(&mut ws).await;
    assert_eq!(final_msg["type"], "final");
    assert_eq!(final_msg["text"], "fake:default:16000");
    assert_server_closed(&mut ws).await;
}

#[tokio::test]
async fn start_frame_carries_the_toggles_to_the_engine() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(
        &mut ws,
        json!({"type": "start", "model": "ru", "pnc": false, "itn": true}),
    )
    .await;
    ws.send(Message::Binary(sine_frame(8000).into()))
        .await
        .expect("send binary");
    send_json(&mut ws, json!({"type": "stop"})).await;

    let final_msg = recv_json(&mut ws).await;
    assert_eq!(final_msg["type"], "final");
    assert_eq!(final_msg["text"], "fake:ru:8000:pnc=off:itn=on");
    assert_server_closed(&mut ws).await;
}

#[tokio::test]
async fn binary_before_start_is_error() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let mut ws = connect_ws(&base, None).await;

    ws.send(Message::Binary(sine_frame(100).into()))
        .await
        .expect("send binary");

    let err = recv_json(&mut ws).await;
    assert_eq!(err["type"], "error");
    assert!(err["message"].is_string());
    assert_server_closed(&mut ws).await;
}

/// With chunk_max_sec 0.5 (8000 samples) each frame drains as a partial;
/// the final is all partial texts joined with a space.
#[tokio::test]
async fn partials_drain_per_chunk_and_final_joins_all() {
    let cfg = cfg(&["--parallel", "2", "--chunk-max-sec", "0.5"]);
    let base = spawn_app_with_cfg(Arc::new(FakeEngine), auth_keys(&[]), cfg).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(&mut ws, json!({"type": "start", "model": "m1"})).await;
    for _ in 0..2 {
        ws.send(Message::Binary(sine_frame(8000).into()))
            .await
            .expect("send binary");
    }
    send_json(&mut ws, json!({"type": "stop"})).await;

    for _ in 0..2 {
        let partial = recv_json(&mut ws).await;
        assert_eq!(partial["type"], "partial");
        assert_eq!(partial["text"], "fake:m1:8000");
    }
    let final_msg = recv_json(&mut ws).await;
    assert_eq!(final_msg["type"], "final");
    assert_eq!(final_msg["text"], "fake:m1:8000 fake:m1:8000");
    assert_server_closed(&mut ws).await;
}

/// A model with a native stream bypasses the chunker entirely. This engine
/// only implements the stream path, so the test also proves the WS handler
/// prefers it when `start_stream` returns one.
struct NativeFake;

struct NativeFakeStream {
    samples: usize,
}

impl SttStream for NativeFakeStream {
    fn feed(&mut self, pcm: &[f32]) -> Result<StreamUpdate, EngineError> {
        self.samples += pcm.len();
        let text = format!("native:{}", self.samples);
        Ok(StreamUpdate {
            full: text.clone(),
            committed: String::new(),
            tentative: text.clone(),
            committed_changed: false,
            tentative_changed: true,
            is_final: false,
        })
    }

    fn finalize(&mut self) -> Result<StreamUpdate, EngineError> {
        let text = format!("native:{}:final", self.samples);
        Ok(StreamUpdate {
            full: text.clone(),
            committed: text,
            tentative: String::new(),
            committed_changed: true,
            tentative_changed: true,
            is_final: true,
        })
    }
}

impl SttEngine for NativeFake {
    fn transcribe(
        &self,
        pcm: &[f32],
        options: &TranscribeOptions,
        cancel: &CancelFlag,
    ) -> Result<Transcript, EngineError> {
        FakeEngine.transcribe(pcm, options, cancel)
    }

    fn models(&self) -> Vec<ModelInfo> {
        FakeEngine.models()
    }

    fn backend(&self) -> String {
        "fake-native".to_string()
    }

    fn start_stream(
        &self,
        _options: &TranscribeOptions,
    ) -> Result<Option<Box<dyn SttStream>>, EngineError> {
        Ok(Some(Box::new(NativeFakeStream { samples: 0 })))
    }
}

#[tokio::test]
async fn native_stream_bypasses_the_chunker() {
    let base = spawn_app_with_cfg(Arc::new(NativeFake), auth_keys(&[]), cfg(&[])).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(&mut ws, json!({"type": "start"})).await;
    ws.send(Message::Binary(sine_frame(8000).into()))
        .await
        .expect("send binary");
    let tentative = recv_json(&mut ws).await;
    assert_eq!(tentative["type"], "tentative");
    assert_eq!(tentative["text"], "native:8000");
    assert_eq!(tentative["committed"], "");

    send_json(&mut ws, json!({"type": "stop"})).await;
    let final_msg = recv_json(&mut ws).await;
    assert_eq!(final_msg["type"], "final");
    assert_eq!(final_msg["text"], "native:8000:final");
    assert_eq!(final_msg["committed"], "native:8000:final");
    assert_server_closed(&mut ws).await;
}

/// A short hop emits a volatile hypothesis before the window fills; the
/// commit frame then carries the same text as its committed prefix.
#[tokio::test]
async fn tentative_then_commit_without_duplicating_text() {
    let cfg = cfg(&[
        "--parallel",
        "2",
        "--chunk-max-sec",
        "2",
        "--stream-window-sec",
        "1",
        "--stream-hop-sec",
        "0.5",
    ]);
    let base = spawn_app_with_cfg(Arc::new(FakeEngine), auth_keys(&[]), cfg).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(&mut ws, json!({"type": "start"})).await;
    ws.send(Message::Binary(sine_frame(8000).into()))
        .await
        .expect("send binary");
    let tentative = recv_json(&mut ws).await;
    assert_eq!(tentative["type"], "tentative");
    assert_eq!(tentative["text"], "fake:default:8000");
    assert_eq!(tentative["committed"], "");
    assert_eq!(tentative["tentative"], "fake:default:8000");

    ws.send(Message::Binary(sine_frame(8000).into()))
        .await
        .expect("send binary");
    let partial = recv_json(&mut ws).await;
    assert_eq!(partial["type"], "partial");
    assert_eq!(partial["text"], "fake:default:16000");
    assert_eq!(partial["committed"], "fake:default:16000");
    assert_eq!(partial["tentative"], "");

    send_json(&mut ws, json!({"type": "stop"})).await;
    let final_msg = recv_event(&mut ws).await;
    assert_eq!(final_msg["type"], "final");
    assert_eq!(final_msg["text"], "fake:default:16000");
    assert_eq!(final_msg["committed"], "fake:default:16000");
    assert_server_closed(&mut ws).await;
}

/// Two agreeing hypotheses promote a complete word prefix into the displayed
/// committed text; the tail stays tentative until the audio window commits.
#[tokio::test]
async fn stable_prefix_is_committed_after_agreement() {
    let engine = common::stub_engine(
        vec![common::model("m")],
        "stub",
        |_pcm, _options, _cancel| Ok(Transcript::text_only("hello world")),
    );
    let cfg = cfg(&[
        "--parallel",
        "2",
        "--chunk-max-sec",
        "3",
        "--stream-window-sec",
        "2",
        "--stream-hop-sec",
        "0.5",
    ]);
    let base = spawn_app_with_cfg(engine, auth_keys(&[]), cfg).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(&mut ws, json!({"type": "start"})).await;
    let mut stable_seen = false;
    for _ in 0..3 {
        ws.send(Message::Binary(sine_frame(8000).into()))
            .await
            .expect("send binary");
        let frame = recv_json(&mut ws).await;
        assert_eq!(frame["type"], "tentative");
        if frame["committed"] == "hello" {
            assert_eq!(frame["tentative"], " world");
            stable_seen = true;
        }
    }
    assert!(stable_seen, "the repeated prefix was never committed");

    send_json(&mut ws, json!({"type": "stop"})).await;
    let final_msg = recv_event(&mut ws).await;
    assert_eq!(final_msg["type"], "final");
    assert_eq!(final_msg["text"], "hello world");
    assert_server_closed(&mut ws).await;
}

/// A hypothesis that diverges from the agreed prefix drops the display-only
/// commit instead of showing text the model no longer produces.
#[tokio::test]
async fn diverging_hypothesis_clears_the_stable_prefix() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let engine = common::stub_engine(
        vec![common::model("m")],
        "stub",
        move |_pcm, _options, _cancel| {
            // Three agreeing decodes promote "hello"; the next one revises
            // the whole utterance, which must clear the display-only commit.
            let text = if counter.fetch_add(1, Ordering::SeqCst) < 3 {
                "hello world"
            } else {
                "goodbye world"
            };
            Ok(Transcript::text_only(text))
        },
    );
    let cfg = cfg(&[
        "--parallel",
        "2",
        "--chunk-max-sec",
        "3",
        "--stream-window-sec",
        "3",
        "--stream-hop-sec",
        "0.5",
    ]);
    let base = spawn_app_with_cfg(engine, auth_keys(&[]), cfg).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(&mut ws, json!({"type": "start"})).await;
    for _ in 0..3 {
        ws.send(Message::Binary(sine_frame(8000).into()))
            .await
            .expect("send binary");
        let frame = recv_json(&mut ws).await;
        assert_eq!(frame["type"], "tentative");
    }
    ws.send(Message::Binary(sine_frame(8000).into()))
        .await
        .expect("send binary");
    let revised = recv_json(&mut ws).await;
    assert_eq!(revised["type"], "tentative");
    assert_eq!(
        revised["committed"], "",
        "stable prefix survived a revision"
    );
    assert_eq!(revised["text"], "goodbye world");
    assert_eq!(revised["tentative"], "goodbye world");

    send_json(&mut ws, json!({"type": "stop"})).await;
    let final_msg = recv_event(&mut ws).await;
    assert_eq!(final_msg["type"], "final");
    assert_eq!(final_msg["text"], "goodbye world");
    assert_server_closed(&mut ws).await;
}

/// An agreed prefix is placed in the audio with token timestamps: its samples
/// are dropped, so later tail decodes see a shorter buffer than the one that
/// kept growing before. The trimmed prefix is delivered as a `partial` frame so
/// a client that appends `partial.text` keeps it.
#[tokio::test]
async fn stable_prefix_drops_the_audio_it_covers() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
    let recorder = Arc::clone(&seen);
    let engine = common::stub_engine(
        vec![common::model("m")],
        "stub",
        move |pcm, _options, _cancel| {
            recorder.lock().unwrap().push(pcm.len());
            Ok(Transcript {
                text: "hello world".to_string(),
                tokens: vec![
                    TimedSpan {
                        start: 0.0,
                        end: 0.4,
                        text: "\u{2581}hello".to_string(),
                    },
                    TimedSpan {
                        start: 0.4,
                        end: 0.8,
                        text: "\u{2581}world".to_string(),
                    },
                ],
                ..Transcript::default()
            })
        },
    );
    let cfg = cfg(&[
        "--parallel",
        "2",
        "--stream-window-sec",
        "5",
        "--stream-hop-sec",
        "0.5",
    ]);
    let base = spawn_app_with_cfg(engine, auth_keys(&[]), cfg).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(&mut ws, json!({"type": "start"})).await;
    for hop in 0..4 {
        ws.send(Message::Binary(sine_frame(8000).into()))
            .await
            .expect("send binary");
        let msg = recv_json(&mut ws).await;
        if hop == 2 {
            // Third decode agrees on "hello" and the token times place it:
            // the prefix is committed as a partial, then the volatile tail is
            // reported as a tentative.
            assert_eq!(msg["type"], "partial");
            assert_eq!(msg["text"], "hello");
            assert_eq!(msg["committed"], "hello");
            let tentative = recv_json(&mut ws).await;
            assert_eq!(tentative["type"], "tentative");
            assert_eq!(tentative["committed"], "hello");
        } else {
            assert_eq!(msg["type"], "tentative");
        }
    }

    // 8000, 16000, 24000: the third decode agrees on "hello", whose token
    // ends at 0.4 s (6400 samples). The next call must see the grown buffer
    // minus those samples, not the full 32000.
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen, vec![8000, 16000, 24000, 25600]);
}

/// A truncated/repeating decode keeps a partial transcript; the fallback
/// stream delivers it as the final text instead of closing empty.
#[tokio::test]
async fn incomplete_transcript_is_delivered_as_final() {
    let engine = common::stub_engine(
        vec![common::model("m")],
        "stub",
        |_pcm, _options, _cancel| {
            Err(EngineError::Incomplete {
                message: "truncated".to_string(),
                partial: Some(Box::new(Transcript::text_only("partial text"))),
            })
        },
    );
    let base = spawn_app(engine, auth_keys(&[])).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(&mut ws, json!({"type": "start"})).await;
    ws.send(Message::Binary(sine_frame(8000).into()))
        .await
        .expect("send binary");
    send_json(&mut ws, json!({"type": "stop"})).await;

    let final_msg = recv_json(&mut ws).await;
    assert_eq!(final_msg["type"], "final");
    assert_eq!(final_msg["text"], "partial text");
    assert_server_closed(&mut ws).await;
}

#[tokio::test]
async fn stop_without_audio_yields_empty_final() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(&mut ws, json!({"type": "start"})).await;
    send_json(&mut ws, json!({"type": "stop"})).await;

    let final_msg = recv_json(&mut ws).await;
    assert_eq!(final_msg["type"], "final");
    assert_eq!(final_msg["text"], "");
    assert_server_closed(&mut ws).await;
}

#[tokio::test]
async fn odd_length_binary_frame_is_error() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(&mut ws, json!({"type": "start"})).await;
    ws.send(Message::Binary(vec![0u8, 1, 2].into()))
        .await
        .expect("send binary");

    let err = recv_json(&mut ws).await;
    assert_eq!(err["type"], "error");
    assert_server_closed(&mut ws).await;
}

#[tokio::test]
async fn unknown_command_type_is_error() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let mut ws = connect_ws(&base, None).await;

    send_json(&mut ws, json!({"type": "start"})).await;
    send_json(&mut ws, json!({"type": "bogus"})).await;

    let err = recv_json(&mut ws).await;
    assert_eq!(err["type"], "error");
    assert_server_closed(&mut ws).await;
}

#[tokio::test]
async fn ws_without_key_is_rejected_when_keys_configured() {
    let base = spawn_fake_app(auth_keys(&["secret"])).await;
    let url = format!("{}/v1/audio/stream", base.replace("http://", "ws://"));
    let request = url.into_client_request().expect("ws request");
    let err = connect_async(request).await.expect_err("handshake fails");
    match err {
        tokio_tungstenite::tungstenite::Error::Http(resp) => {
            assert_eq!(resp.status(), 401);
        }
        other => panic!("expected HTTP 401 handshake error, got {other:?}"),
    }
}
