//! Integration tests for /v1/realtime against a real server with FakeEngine.

mod common;

use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use common::{auth_keys, sine_frame, spawn_fake_app};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

type WsStream = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

fn url(base: &str) -> String {
    format!(
        "{}/v1/realtime?model=fake-model",
        base.replace("http://", "ws://")
    )
}

async fn connect() -> WsStream {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let (mut ws, _) = connect_async(url(&base)).await.expect("ws connect");
    let created = recv(&mut ws).await;
    assert_eq!(created["type"], "session.created");
    assert_eq!(
        created["session"]["audio"]["input"]["format"]["rate"],
        16000
    );
    ws
}

async fn send(ws: &mut WsStream, event: Value) {
    ws.send(Message::Text(event.to_string().into()))
        .await
        .expect("send");
}

async fn recv(ws: &mut WsStream) -> Value {
    let message = ws.next().await.expect("open").expect("message");
    serde_json::from_str(message.to_text().expect("text")).expect("JSON")
}

fn append(samples: usize) -> Value {
    json!({"type": "input_audio_buffer.append", "audio": BASE64_STANDARD.encode(sine_frame(samples))})
}

#[tokio::test]
async fn a_committed_turn_is_transcribed() {
    let mut ws = connect().await;
    for turn in ["item_1", "item_2"] {
        send(&mut ws, append(8000)).await;
        send(&mut ws, append(8000)).await;
        send(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        // A voice-chat client asks for an answer right away; there is none.
        send(&mut ws, json!({"type": "response.create"})).await;
        let committed = recv(&mut ws).await;
        assert_eq!(committed["type"], "input_audio_buffer.committed");
        let done = recv(&mut ws).await;
        assert_eq!(
            done["type"],
            "conversation.item.input_audio_transcription.completed"
        );
        assert_eq!(done["item_id"], turn);
        assert_eq!(done["transcript"], "fake:fake-model:16000");
    }
}

#[tokio::test]
async fn bad_events_are_reported_and_the_session_goes_on() {
    let mut ws = connect().await;
    let format = |f: Value| json!({"type": "session.update", "session": {"audio": {"input": {"format": f}}}});
    for event in [
        json!({"type": "input_audio_buffer.commit"}),
        json!({"type": "input_audio_buffer.append", "audio": "!"}),
        json!({"type": "input_audio_buffer.append"}),
        json!({"type": "session.update"}),
        json!({"type": "session.update", "session": {"input_audio_format": "pcm16"}}),
        format(json!({"type": "audio/pcm", "rate": 24000})),
        format(json!({"type": "audio/pcm"})),
        format(json!({"type": "audio/pcmu", "rate": 16000})),
    ] {
        send(&mut ws, event).await;
        assert_eq!(recv(&mut ws).await["type"], "error");
    }
    send(&mut ws, json!({"type": "session.update", "session": {"audio": {"input": {"transcription": {"language": "lt"}}}}})).await;
    let updated = recv(&mut ws).await;
    assert_eq!(
        updated["session"]["audio"]["input"]["transcription"]["language"],
        "lt"
    );
}

/// A long turn is transcribed while it arrives instead of being kept whole.
#[tokio::test]
async fn a_long_turn_is_transcribed_in_chunks() {
    let mut ws = connect().await;
    for _ in 0..60 {
        send(&mut ws, append(16_000)).await;
    }
    send(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    assert_eq!(recv(&mut ws).await["type"], "input_audio_buffer.committed");
    let transcript = recv(&mut ws).await["transcript"].clone();
    let sizes: Vec<usize> = transcript
        .as_str()
        .expect("transcript")
        .split(' ')
        .map(|part| part.rsplit(':').next().unwrap().parse().expect("samples"))
        .collect();
    assert_eq!(sizes.iter().sum::<usize>(), 60 * 16_000);
    assert!(sizes.iter().all(|n| *n <= 25 * 16_000), "{sizes:?}");
}

#[tokio::test]
async fn sessions_past_the_limit_are_refused() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let first = connect_async(url(&base)).await.expect("first session");
    let _second = connect_async(url(&base)).await.expect("second session");
    let refused = connect_async(url(&base)).await.expect_err("third session");
    assert!(refused.to_string().contains("503"), "{refused}");
    // A closed session gives its seat back.
    drop(first);
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while connect_async(url(&base)).await.is_err() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("a seat becomes free");
}
