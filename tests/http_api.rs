//! Integration tests for the HTTP API, running against a real server
//! bound to an ephemeral port with FakeEngine.

mod common;

use std::sync::Arc;

use common::{auth_keys, cfg, json_body, spawn_app, spawn_app_with_cfg, spawn_fake_app};
use transcribe_server::chunk::params::VadParameters;
use transcribe_server::engine::fake::FakeEngine;
use transcribe_server::engine::{
    CancelFlag, EngineError, ModelInfo, SttEngine, TranscribeOptions, Transcript,
};

#[tokio::test]
async fn health_reports_ok_backend_and_models() {
    let cfg = cfg(&["--parallel", "2", "--health-details"]);
    let base = spawn_app_with_cfg(Arc::new(FakeEngine), auth_keys(&[]), cfg).await;
    let resp = reqwest::get(format!("{base}/health")).await.expect("GET");
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    assert_eq!(json["status"], "ok");
    assert_eq!(json["backend"], "fake");
    assert_eq!(json["models"], serde_json::json!(["fake-model"]));
}

#[tokio::test]
async fn models_returns_openai_style_list() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let resp = reqwest::get(format!("{base}/v1/models"))
        .await
        .expect("GET");
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    assert_eq!(json["object"], "list");
    assert_eq!(json["data"][0]["id"], "fake-model");
    assert_eq!(json["data"][0]["object"], "model");
    assert_eq!(json["data"][0]["owned_by"], "transcribe-server");
    assert_eq!(json["data"].as_array().expect("data array").len(), 1);
}

/// What the library reports about a loaded model rides along with the OpenAI
/// keys, so a client can pick a model by capability rather than by name.
#[tokio::test]
async fn models_carry_the_reported_capabilities() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let resp = reqwest::get(format!("{base}/v1/models"))
        .await
        .expect("GET");
    let json = json_body(resp).await;
    let model = &json["data"][0];
    assert_eq!(model["languages"], serde_json::json!(["en", "ru"]));
    assert_eq!(model["supports_translate"], true);
    assert_eq!(
        model["translate_target_languages"],
        serde_json::json!(["en"])
    );
    // Unreported by the fake engine, so absent rather than null.
    assert!(model.get("max_audio_sec").is_none(), "{model}");
}

#[tokio::test]
async fn models_without_key_is_401_when_keys_configured() {
    let base = spawn_fake_app(auth_keys(&["secret"])).await;
    let resp = reqwest::get(format!("{base}/v1/models"))
        .await
        .expect("GET");
    assert_eq!(resp.status(), 401);
    let json = json_body(resp).await;
    assert_eq!(json["error"]["type"], "authentication_error");
}

#[tokio::test]
async fn models_with_valid_key_is_200() {
    let base = spawn_fake_app(auth_keys(&["secret"])).await;
    let resp = reqwest::Client::new()
        .get(format!("{base}/v1/models"))
        .header("authorization", "Bearer secret")
        .send()
        .await
        .expect("GET");
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn health_stays_open_when_keys_configured() {
    let base = spawn_fake_app(auth_keys(&["secret"])).await;
    let resp = reqwest::get(format!("{base}/health")).await.expect("GET");
    assert_eq!(resp.status(), 200);
}

/// `/health` is unauthenticated, so by default it must not reveal what is
/// loaded; `--health-details` turns the backend/models in.
#[tokio::test]
async fn health_is_minimal_by_default() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let resp = reqwest::get(format!("{base}/health")).await.expect("GET");
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    assert_eq!(json["status"], "ok");
    assert!(json.get("backend").is_none(), "{json}");
    assert!(json.get("models").is_none(), "{json}");
}

/// In-memory 16 kHz mono i16 WAV with a 440 Hz tone (WAV fastpath input).
fn wav_16k_mono(seconds: f32) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec).expect("wav writer");
        for k in 0..(seconds * 16_000.0) as usize {
            let v = (2.0 * std::f64::consts::PI * 440.0 * k as f64 / 16_000.0).sin() * 0.5;
            writer.write_sample((v * 32767.0) as i16).expect("sample");
        }
        writer.finalize().expect("finalize wav");
    }
    cursor.into_inner()
}

fn transcription_form(file: Vec<u8>, file_name: &str) -> reqwest::multipart::Form {
    reqwest::multipart::Form::new().part(
        "file",
        reqwest::multipart::Part::bytes(file).file_name(file_name.to_string()),
    )
}

async fn post_transcription(
    base: &str,
    form: reqwest::multipart::Form,
    bearer: Option<&str>,
) -> reqwest::Response {
    post_audio(base, "transcriptions", form, bearer).await
}

async fn post_audio(
    base: &str,
    route: &str,
    form: reqwest::multipart::Form,
    bearer: Option<&str>,
) -> reqwest::Response {
    let mut req = reqwest::Client::new().post(format!("{base}/v1/audio/{route}"));
    if let Some(key) = bearer {
        req = req.header("authorization", format!("Bearer {key}"));
    }
    req.multipart(form).send().await.expect("POST")
}

/// /v1/audio/translations is the OpenAI translation route: same request shape
/// as transcriptions, but the engine is asked to translate.
#[tokio::test]
async fn translations_ask_the_engine_for_the_translate_task() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(0.1), "a.wav");
    let resp = post_audio(&base, "translations", form, None).await;
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    let text = json["text"].as_str().expect("text field");
    assert!(text.contains(":translate=auto"), "unexpected text: {text}");
}

/// target_language is an extension over the OpenAI shape, which always
/// translates into English.
#[tokio::test]
async fn translations_pass_the_requested_target_language() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(0.1), "a.wav").text("target_language", "en");
    let resp = post_audio(&base, "translations", form, None).await;
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    let text = json["text"].as_str().expect("text field");
    assert!(text.contains(":translate=en"), "unexpected text: {text}");
}

#[tokio::test]
async fn translations_verbose_json_reports_the_translate_task() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form =
        transcription_form(wav_16k_mono(0.1), "a.wav").text("response_format", "verbose_json");
    let resp = post_audio(&base, "translations", form, None).await;
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    assert_eq!(json["task"], "translate");
}

#[tokio::test]
async fn translations_without_key_is_401_when_keys_configured() {
    let base = spawn_fake_app(auth_keys(&["secret"])).await;
    let form = transcription_form(wav_16k_mono(0.1), "a.wav");
    let resp = post_audio(&base, "translations", form, None).await;
    assert_eq!(resp.status(), 401);
}

/// The transcriptions route must keep asking for transcription: the shared
/// handler takes the task from the route, not from the request.
#[tokio::test]
async fn transcriptions_never_ask_for_translation() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(0.1), "a.wav").text("target_language", "en");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    let text = json["text"].as_str().expect("text field");
    assert!(!text.contains(":translate"), "unexpected text: {text}");
}

/// The pnc/itn request fields are a documented extension over the OpenAI
/// shape; FakeEngine echoes whatever reached it, so this asserts the whole
/// path from multipart field to engine options.
#[tokio::test]
async fn transcriptions_pnc_and_itn_fields_reach_the_engine() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(0.1), "a.wav")
        .text("pnc", "off")
        .text("itn", "true");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    let text = json["text"].as_str().expect("text field");
    assert!(text.contains(":pnc=off"), "unexpected text: {text}");
    assert!(text.contains(":itn=on"), "unexpected text: {text}");
}

/// Unset request fields fall back to the server-wide flags, and a request
/// field overrides them.
#[tokio::test]
async fn transcriptions_pnc_falls_back_to_the_server_default() {
    let cfg = cfg(&["--pnc", "on", "--itn", "off"]);
    let base = spawn_app_with_cfg(Arc::new(FakeEngine), auth_keys(&[]), cfg).await;

    let resp =
        post_transcription(&base, transcription_form(wav_16k_mono(0.1), "a.wav"), None).await;
    let json = json_body(resp).await;
    let text = json["text"].as_str().expect("text field").to_string();
    assert!(text.contains(":pnc=on"), "unexpected text: {text}");
    assert!(text.contains(":itn=off"), "unexpected text: {text}");

    let form = transcription_form(wav_16k_mono(0.1), "a.wav").text("pnc", "off");
    let resp = post_transcription(&base, form, None).await;
    let json = json_body(resp).await;
    let text = json["text"].as_str().expect("text field").to_string();
    assert!(text.contains(":pnc=off"), "unexpected text: {text}");
}

/// Field order is the client's, so a bad toggle can arrive before the audio,
/// and validation must not depend on which came first. (What this pins is the
/// ordering-independent answer; the failure mode it guards against -- the
/// handler returning while the peer is still streaming a large upload, which
/// costs the client the error JSON and gets it a reset connection instead --
/// needs a body far larger than a test wants to push through loopback.)
#[tokio::test]
async fn transcriptions_bad_toggle_before_the_file_still_answers_json() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = reqwest::multipart::Form::new().text("pnc", "maybe").part(
        "file",
        reqwest::multipart::Part::bytes(wav_16k_mono(5.0)).file_name("a.wav".to_string()),
    );
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 400);
    let json = json_body(resp).await;
    let message = json["error"]["message"].as_str().expect("message");
    assert!(message.contains("pnc"), "unexpected message: {message}");
}

#[tokio::test]
async fn transcriptions_unparsable_toggle_is_400() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(0.1), "a.wav").text("pnc", "maybe");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 400);
    let json = json_body(resp).await;
    assert_eq!(json["error"]["type"], "invalid_request_error");
    let message = json["error"]["message"].as_str().expect("message");
    assert!(message.contains("pnc"), "unexpected message: {message}");
}

/// The dictation contract an OpenAI STT client sends: multipart model + file,
/// Bearer auth, no response_format; response is JSON {"text": ...}. Must
/// never break.
#[cfg(feature = "audio-ffmpeg")]
#[tokio::test]
async fn openai_contract_webm_multipart_returns_json_text() {
    let base = spawn_fake_app(auth_keys(&["k1"])).await;
    let webm = std::fs::read(format!(
        "{}/tests/fixtures/beep.webm",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("read beep.webm");
    let form = reqwest::multipart::Form::new()
        .text("model", "whatever")
        .part(
            "file",
            reqwest::multipart::Part::bytes(webm).file_name("audio.webm"),
        );
    let resp = post_transcription(&base, form, Some("k1")).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()
            .get("content-type")
            .expect("content-type")
            .to_str()
            .expect("header str"),
        "application/json"
    );
    let json = json_body(resp).await;
    let text = json["text"].as_str().expect("text field");
    assert!(!text.is_empty());
    assert!(
        text.starts_with("fake:whatever:"),
        "unexpected text: {text}"
    );
}

#[tokio::test]
async fn transcriptions_response_format_text_is_plain_text() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(1.0), "audio.wav").text("response_format", "text");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);
    let content_type = resp
        .headers()
        .get("content-type")
        .expect("content-type")
        .to_str()
        .expect("header str")
        .to_string();
    assert!(
        content_type.starts_with("text/plain"),
        "unexpected content-type: {content_type}"
    );
    let body = resp.text().await.expect("text body");
    assert_eq!(body, "fake:default:16000");
}

#[tokio::test]
async fn transcriptions_without_file_is_400() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = reqwest::multipart::Form::new().text("model", "whatever");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 400);
    let json = json_body(resp).await;
    assert_eq!(json["error"]["type"], "invalid_request_error");
}

// The lazy build without a plugin answers 500 (Unavailable), not 400, so this
// contract test runs only for builds that can actually decode the upload.
#[cfg(any(feature = "audio-ffmpeg", not(feature = "lazy-ffmpeg")))]
/// A truncated/repeating decode is still an error over HTTP, even though the
/// streaming layer may deliver its partial text.
#[tokio::test]
async fn incomplete_transcript_is_a_500_without_text() {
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
    let form = transcription_form(wav_16k_mono(0.1), "a.wav");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 500);
    let json = json_body(resp).await;
    assert_eq!(json["error"]["message"], "transcription incomplete");
}

#[tokio::test]
async fn transcriptions_garbage_file_is_400() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(b"definitely not audio".to_vec(), "audio.webm");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 400);
    let json = json_body(resp).await;
    assert_eq!(json["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn transcriptions_wav_fastpath_through_full_http_path() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(1.0), "audio.wav").text("model", "m1");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    assert_eq!(json["text"], "fake:m1:16000");
}

/// verbose_json: the OpenAI shape, with timestamps for a single-chunk file.
#[tokio::test]
async fn transcriptions_verbose_json_has_openai_shape() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(1.0), "audio.wav")
        .text("model", "m1")
        .text("language", "ru")
        .text("response_format", "verbose_json");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    assert_eq!(json["task"], "transcribe");
    assert_eq!(json["language"], "ru");
    assert_eq!(json["duration"], 1.0);
    assert_eq!(json["text"], "fake:m1:16000");
    let segments = json["segments"].as_array().expect("segments array");
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0]["id"], 0);
    assert_eq!(segments[0]["start"], 0.0);
    assert_eq!(segments[0]["end"], 1.0);
    assert_eq!(segments[0]["text"], "fake:m1:16000");
    let words = json["words"].as_array().expect("words array");
    assert!(!words.is_empty());
    assert_eq!(words[0]["start"], 0.0);
    assert_eq!(
        words.last().expect("last word")["end"],
        serde_json::json!(1.0)
    );
}

/// The chunker's silent killer: every chunk is transcribed on its own, so its
/// timestamps start at zero and must be shifted by the chunk's offset in the
/// file. A 2 s file with a 0.5 s chunk window is cut into four chunks (a pure
/// sine has no silence to cut at, so the cuts are exactly at the window edge),
/// and the segments must run 0.0, 0.5, 1.0, 1.5 -- not 0.0 four times.
#[tokio::test]
async fn transcriptions_verbose_json_timestamps_are_absolute_across_chunks() {
    let cfg = cfg(&["--parallel", "2", "--chunk-max-sec", "0.5"]);
    let base = spawn_app_with_cfg(Arc::new(FakeEngine), auth_keys(&[]), cfg).await;
    let form =
        transcription_form(wav_16k_mono(2.0), "audio.wav").text("response_format", "verbose_json");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;

    assert_eq!(json["duration"], 2.0);
    let segments = json["segments"].as_array().expect("segments array");
    assert_eq!(segments.len(), 4, "expected four chunks: {segments:?}");
    let bounds: Vec<(f64, f64)> = segments
        .iter()
        .map(|s| {
            (
                s["start"].as_f64().expect("start"),
                s["end"].as_f64().expect("end"),
            )
        })
        .collect();
    assert_eq!(bounds, [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)]);
    for (i, segment) in segments.iter().enumerate() {
        assert_eq!(segment["id"], i, "ids must be dense and ordered");
    }

    // Words are shifted by the same offset and stay ordered across chunks.
    let words = json["words"].as_array().expect("words array");
    assert_eq!(words.len(), 12, "3 fake words per chunk");
    assert_eq!(words[0]["start"], 0.0);
    assert_eq!(
        words.last().expect("last word")["end"],
        serde_json::json!(2.0)
    );
    let starts: Vec<f64> = words
        .iter()
        .map(|w| w["start"].as_f64().expect("start"))
        .collect();
    assert!(
        starts.windows(2).all(|p| p[0] < p[1]),
        "word starts must increase across chunks: {starts:?}"
    );
}

/// Default (no response_format) stays the bare {"text": ...} an OpenAI STT
/// client expects: no segments, no words, no duration.
#[tokio::test]
async fn transcriptions_default_json_carries_no_timestamps() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(1.0), "audio.wav");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    assert_eq!(json["text"], "fake:default:16000");
    assert_eq!(
        json.as_object().expect("object").len(),
        1,
        "the default json body must stay a single text field: {json}"
    );
}

#[tokio::test]
async fn transcriptions_unknown_response_format_is_400() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(1.0), "audio.wav").text("response_format", "srt");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 400);
    let json = json_body(resp).await;
    assert_eq!(json["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn transcriptions_without_key_is_401_when_keys_configured() {
    let base = spawn_fake_app(auth_keys(&["secret"])).await;
    let form = transcription_form(wav_16k_mono(0.1), "audio.wav");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 401);
    let json = json_body(resp).await;
    assert_eq!(json["error"]["type"], "authentication_error");
}

#[tokio::test]
async fn transcriptions_oversized_body_is_413_with_api_error_shape() {
    let cfg = cfg(&["--parallel", "2", "--max-upload-mb", "1"]);
    let base = spawn_app_with_cfg(Arc::new(FakeEngine), auth_keys(&[]), cfg).await;
    // ~70 s of 16-bit PCM is ~2.2 MB, over the 1 MB limit.
    let form = transcription_form(wav_16k_mono(70.0), "audio.wav");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 413);
    let json = json_body(resp).await;
    assert_eq!(json["error"]["type"], "invalid_request_error");
    assert!(
        json["error"]["message"]
            .as_str()
            .expect("message")
            .contains("1 MB")
    );
}

/// An engine that never finishes on its own, so a test can observe what
/// happens to a run whose client goes away.
/// A blocking engine call outlives the future waiting on it, so a client that
/// hangs up mid-transcription would otherwise keep a core and the engine slot
/// busy until the audio ran out.
#[tokio::test]
async fn a_dropped_connection_cancels_the_run() {
    use std::sync::atomic::Ordering;

    let running = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let engine = common::stub_engine(vec![common::model("slow")], "slow", {
        let running = Arc::clone(&running);
        let cancelled = Arc::clone(&cancelled);
        move |_pcm, _options, cancel| {
            use std::sync::atomic::Ordering;
            running.store(true, Ordering::SeqCst);
            // A real engine polls its own abort callback; this stands in for it.
            for _ in 0..1_000 {
                if cancel.is_cancelled() {
                    cancelled.store(true, Ordering::SeqCst);
                    return Err(EngineError::Cancelled);
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Ok(Transcript::text_only("never reached"))
        }
    });
    let base = spawn_app(engine, auth_keys(&[])).await;

    // The timeout is how the client hangs up: reqwest drops the connection,
    // and hyper drops the handler future the engine call is hanging off.
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/audio/transcriptions"))
        .timeout(std::time::Duration::from_millis(300))
        .multipart(transcription_form(wav_16k_mono(0.1), "a.wav"))
        .send()
        .await;
    assert!(resp.is_err(), "the client was supposed to give up first");

    // Polled rather than asserted outright: the run is still being set up
    // (multipart, decode, engine slot) when the client's timeout fires, so
    // "started" and "cancelled" both arrive shortly after, not before.
    for _ in 0..200 {
        if cancelled.load(Ordering::SeqCst) {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(running.load(Ordering::SeqCst), "the run never started");
    panic!("the run kept going after the client hung up");
}

/// An engine reporting exactly the capabilities a test needs.
struct Capable(ModelInfo);

impl SttEngine for Capable {
    /// Echoes the target it was handed, so a test can assert what reached the
    /// engine rather than only what the HTTP layer accepted.
    fn transcribe(
        &self,
        _pcm: &[f32],
        options: &TranscribeOptions,
        _cancel: &CancelFlag,
    ) -> Result<Transcript, EngineError> {
        Ok(Transcript::text_only(format!(
            "text:to={}",
            options.target_language.as_deref().unwrap_or("none")
        )))
    }

    fn models(&self) -> Vec<ModelInfo> {
        vec![self.0.clone()]
    }

    fn backend(&self) -> String {
        "capable".to_string()
    }
}

/// The audio is deliberately not decodable: if the answer is about
/// translation rather than about corrupt audio, the model was consulted before
/// the upload was decoded -- which is the point, since decoding a 256 MB
/// upload to answer a question the alias already settles is pure waste.
#[tokio::test]
async fn an_impossible_translation_is_refused_before_the_audio_is_decoded() {
    let engine = Arc::new(Capable(ModelInfo {
        id: "ru-only".to_string(),
        supports_translate: false,
        ..ModelInfo::default()
    }));
    let base = spawn_app(engine, auth_keys(&[])).await;
    let form = transcription_form(b"not audio at all".to_vec(), "a.wav");
    let resp = post_audio(&base, "translations", form, None).await;
    assert_eq!(resp.status(), 400);
    let json = json_body(resp).await;
    let message = json["error"]["message"].as_str().expect("message");
    assert!(
        message.contains("cannot translate"),
        "unexpected message: {message}"
    );
}

/// An unknown alias runs on the default model, so the refusal has to name
/// both: the alias the client sent and the model that was actually consulted.
#[tokio::test]
async fn a_refusal_names_the_alias_and_the_model_it_resolved_to() {
    let engine = Arc::new(Capable(ModelInfo {
        id: "gigaam".to_string(),
        supports_translate: false,
        ..ModelInfo::default()
    }));
    let base = spawn_app(engine, auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(0.1), "a.wav").text("model", "whispr");
    let resp = post_audio(&base, "translations", form, None).await;
    assert_eq!(resp.status(), 400);
    let json = json_body(resp).await;
    let message = json["error"]["message"].as_str().expect("message");
    assert!(message.contains("whispr"), "unexpected message: {message}");
    assert!(message.contains("gigaam"), "unexpected message: {message}");
}

/// A target is a language code, not a case-sensitive token: a client sending
/// EN to a model listing en asked for something the model does support.
#[tokio::test]
async fn a_target_language_matches_regardless_of_case_and_spacing() {
    let engine = Arc::new(Capable(ModelInfo {
        id: "en-only".to_string(),
        supports_translate: true,
        translate_target_languages: vec!["en".to_string()],
        ..ModelInfo::default()
    }));
    let base = spawn_app(engine, auth_keys(&[])).await;
    for spelling in ["EN", " en ", "En"] {
        let form = transcription_form(wav_16k_mono(0.1), "a.wav").text("target_language", spelling);
        let resp = post_audio(&base, "translations", form, None).await;
        assert_eq!(resp.status(), 200, "rejected target_language={spelling}");
        let json = json_body(resp).await;
        // The engine gets the model's own spelling, not the caller's: it is
        // the library that decides what code it accepts, and it was never
        // asked about "EN".
        assert_eq!(
            json["text"], "text:to=en",
            "engine got the raw target_language={spelling}"
        );
    }
}

#[tokio::test]
async fn a_target_language_the_model_does_not_list_is_refused() {
    let engine = Arc::new(Capable(ModelInfo {
        id: "en-only".to_string(),
        supports_translate: true,
        translate_target_languages: vec!["en".to_string()],
        ..ModelInfo::default()
    }));
    let base = spawn_app(engine, auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(0.1), "a.wav").text("target_language", "fr");
    let resp = post_audio(&base, "translations", form, None).await;
    assert_eq!(resp.status(), 400);
    let json = json_body(resp).await;
    let message = json["error"]["message"].as_str().expect("message");
    assert!(message.contains("fr"), "unexpected message: {message}");
}

/// A model that advertises no target list has not claimed it has none, so the
/// request goes through and the library decides.
#[tokio::test]
async fn an_unadvertised_target_list_is_not_a_rejection() {
    let engine = Arc::new(Capable(ModelInfo {
        id: "whisper".to_string(),
        supports_translate: true,
        ..ModelInfo::default()
    }));
    let base = spawn_app(engine, auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(0.1), "a.wav").text("target_language", "fr");
    let resp = post_audio(&base, "translations", form, None).await;
    assert_eq!(resp.status(), 200);
}

/// The single advertised target is what a translation without an explicit
/// target comes out in, and verbose_json says so instead of naming the source.
#[tokio::test]
async fn translations_verbose_json_reports_the_produced_language() {
    let engine = Arc::new(Capable(ModelInfo {
        id: "en-only".to_string(),
        supports_translate: true,
        translate_target_languages: vec!["en".to_string()],
        ..ModelInfo::default()
    }));
    let base = spawn_app(engine, auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(0.1), "a.wav")
        .text("language", "ru")
        .text("response_format", "verbose_json");
    let resp = post_audio(&base, "translations", form, None).await;
    assert_eq!(resp.status(), 200);
    let json = json_body(resp).await;
    assert_eq!(json["task"], "translate");
    assert_eq!(json["language"], "en");
}

/// An engine that ignores cancellation and always takes the same time, so a
/// test can watch how many runs the server lets overlap.
/// --parallel bounds how many runs are in flight, and a client hanging up must
/// not hand its slot away while the run it paid for is still going: a family
/// that ignores the abort callback keeps computing, and the next request would
/// walk past the bound only to queue on the model's own lock instead.
#[tokio::test]
async fn an_abandoned_run_keeps_its_engine_slot_until_it_stops() {
    use std::sync::atomic::Ordering;

    let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let engine = common::stub_engine(vec![common::model("slow")], "slow", {
        let active = Arc::clone(&active);
        let peak = Arc::clone(&peak);
        move |_pcm, _options, _cancel| {
            use std::sync::atomic::Ordering;
            let now = active.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(300));
            active.fetch_sub(1, Ordering::SeqCst);
            Ok(Transcript::text_only("slow"))
        }
    });
    let cfg = cfg(&["--parallel", "1"]);
    let base = spawn_app_with_cfg(engine, auth_keys(&[]), cfg).await;

    // The first client gives up while its run is still going.
    let abandoned = reqwest::Client::new()
        .post(format!("{base}/v1/audio/transcriptions"))
        .timeout(std::time::Duration::from_millis(100))
        .multipart(transcription_form(wav_16k_mono(0.1), "a.wav"))
        .send()
        .await;
    assert!(
        abandoned.is_err(),
        "the client was supposed to give up first"
    );

    // The second one arrives while that run is still in the engine.
    let resp =
        post_transcription(&base, transcription_form(wav_16k_mono(0.1), "b.wav"), None).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(
        peak.load(Ordering::SeqCst),
        1,
        "--parallel 1 let two runs overlap"
    );
}

/// An engine with a VAD model that found `speech`.
struct WithVad {
    speech: Vec<std::ops::Range<usize>>,
}

impl SttEngine for WithVad {
    fn transcribe(
        &self,
        pcm: &[f32],
        _options: &TranscribeOptions,
        _cancel: &CancelFlag,
    ) -> Result<Transcript, EngineError> {
        Ok(Transcript::text_only(pcm.len().to_string()))
    }

    fn models(&self) -> Vec<ModelInfo> {
        vec![common::model("vad")]
    }

    fn backend(&self) -> String {
        "vad".to_string()
    }

    fn has_vad(&self) -> bool {
        true
    }

    fn speech_ranges(
        &self,
        pcm: &[f32],
        _parameters: VadParameters,
        _cancel: &CancelFlag,
    ) -> Result<Vec<std::ops::Range<usize>>, EngineError> {
        assert!(!pcm.is_empty(), "a VAD session rejects empty audio");
        Ok(self.speech.clone())
    }
}

async fn spawn_with_vad(speech: Vec<std::ops::Range<usize>>) -> String {
    spawn_app(Arc::new(WithVad { speech }), auth_keys(&[])).await
}

struct CapturingVad {
    captured: Arc<std::sync::Mutex<Option<VadParameters>>>,
}

impl SttEngine for CapturingVad {
    fn transcribe(
        &self,
        pcm: &[f32],
        _options: &TranscribeOptions,
        _cancel: &CancelFlag,
    ) -> Result<Transcript, EngineError> {
        Ok(Transcript::text_only(pcm.len().to_string()))
    }

    fn models(&self) -> Vec<ModelInfo> {
        vec![common::model("capturing-vad")]
    }

    fn backend(&self) -> String {
        "capturing-vad".to_string()
    }

    fn has_vad(&self) -> bool {
        true
    }

    fn speech_ranges(
        &self,
        pcm: &[f32],
        parameters: VadParameters,
        _cancel: &CancelFlag,
    ) -> Result<Vec<std::ops::Range<usize>>, EngineError> {
        *self.captured.lock().unwrap() = Some(parameters);
        Ok(std::iter::once(0..pcm.len()).collect())
    }
}

#[tokio::test]
async fn vad_overrides_reach_the_engine() {
    let captured = Arc::new(std::sync::Mutex::new(None));
    let engine = Arc::new(CapturingVad {
        captured: Arc::clone(&captured),
    });
    let base = spawn_app(engine, auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(1.0), "a.wav")
        .text("vad[threshold]", "0.6")
        .text("vad[neg_threshold]", "auto")
        .text("vad[min_speech_ms]", "300")
        .text("vad[min_silence_ms]", "150")
        .text("vad[speech_pad_ms]", "50")
        .text("vad[max_speech_ms]", "5000");

    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);

    let parameters = captured.lock().unwrap().expect("captured parameters");
    assert_eq!(parameters.threshold, 0.6);
    assert_eq!(parameters.neg_threshold, -1.0);
    assert_eq!(parameters.min_speech_ms, 300);
    assert_eq!(parameters.min_silence_ms, 150);
    assert_eq!(parameters.speech_pad_ms, 50);
    assert_eq!(parameters.max_speech_ms, 5000);
}

#[tokio::test]
async fn repeated_vad_fields_use_the_last_value() {
    let captured = Arc::new(std::sync::Mutex::new(None));
    let engine = Arc::new(CapturingVad {
        captured: Arc::clone(&captured),
    });
    let base = spawn_app(engine, auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(1.0), "a.wav")
        .text("vad[threshold]", "0.7")
        .text("vad[threshold]", "0.6");

    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(captured.lock().unwrap().unwrap().threshold, 0.6);
}

#[tokio::test]
async fn request_threshold_override_respects_the_configured_floor() {
    let captured = Arc::new(std::sync::Mutex::new(None));
    let engine = Arc::new(CapturingVad {
        captured: Arc::clone(&captured),
    });
    let mut config = (*cfg(&[])).clone();
    config.silero_min_override_threshold = 0.25;
    let base = spawn_app_with_cfg(engine, auth_keys(&[]), Arc::new(config)).await;

    let form = transcription_form(wav_16k_mono(1.0), "a.wav").text("vad[threshold]", "0.2");
    assert_eq!(post_transcription(&base, form, None).await.status(), 400);

    let form = transcription_form(wav_16k_mono(1.0), "a.wav").text("vad[threshold]", "0.25");
    assert_eq!(post_transcription(&base, form, None).await.status(), 200);
    assert_eq!(captured.lock().unwrap().unwrap().threshold, 0.25);
}

#[tokio::test]
async fn invalid_vad_overrides_are_400_before_transcription() {
    let base = spawn_with_vad(std::iter::once(0..16_000).collect()).await;

    for (field, value) in [
        ("vad[threshold]", "0"),
        ("vad[threshold]", "0.009"),
        ("vad[neg_threshold]", "0.8"),
        ("vad[min_speech_ms]", "-1"),
        ("vad[min_speech_ms]", "60001"),
        ("vad[unknown]", "1"),
    ] {
        let form = transcription_form(wav_16k_mono(1.0), "a.wav").text(field, value);
        let resp = post_transcription(&base, form, None).await;
        assert_eq!(resp.status(), 400, "field={field} value={value}");
    }
}

#[tokio::test]
async fn vad_parameter_overrides_require_silero_mode_and_a_loaded_model() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(1.0), "a.wav").text("vad[threshold]", "0.6");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 400);
    let json = json_body(resp).await;
    assert_eq!(
        json["error"]["message"],
        "vad parameter overrides require a loaded VAD model"
    );

    let base = spawn_with_vad(std::iter::once(0..16_000).collect()).await;
    let form = transcription_form(wav_16k_mono(1.0), "a.wav")
        .text("vad", "energy")
        .text("vad[threshold]", "0.6");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 400);
    let json = json_body(resp).await;
    assert_eq!(
        json["error"]["message"],
        "vad parameter overrides require Silero mode"
    );
}

#[tokio::test]
async fn malformed_vad_field_names_have_bounded_error_messages() {
    for (field, value) in [
        (format!("vad[{}]", "x".repeat(1024)), "1".to_string()),
        (format!("vad[{}", "x".repeat(1024)), "1".to_string()),
        ("vad".to_string(), "x".repeat(1024)),
    ] {
        let base = spawn_with_vad(std::iter::once(0..16_000).collect()).await;
        let form = transcription_form(wav_16k_mono(1.0), "a.wav").text(field, value);
        let resp = post_transcription(&base, form, None).await;
        assert_eq!(resp.status(), 400);
        let json = json_body(resp).await;
        let message = json["error"]["message"].as_str().expect("error message");
        assert!(message.len() < 160, "message length was {}", message.len());
        assert!(!message.contains(&"x".repeat(100)), "{message}");
    }
}

#[tokio::test]
async fn vad_overrides_can_be_disabled_by_the_operator() {
    let captured = Arc::new(std::sync::Mutex::new(None));
    let engine = Arc::new(CapturingVad {
        captured: Arc::clone(&captured),
    });
    let base = spawn_app_with_cfg(engine, auth_keys(&[]), cfg(&["--vad-overrides", "off"])).await;

    for (field, value) in [
        ("vad", "energy"),
        ("vad", "silero"),
        ("vad[mode]", "energy"),
        ("vad[threshold]", "0.6"),
    ] {
        let form = transcription_form(wav_16k_mono(1.0), "a.wav").text(field, value);
        let resp = post_transcription(&base, form, None).await;
        assert_eq!(resp.status(), 400);
        let json = json_body(resp).await;
        assert_eq!(
            json["error"]["message"],
            "VAD request overrides are disabled"
        );
    }

    let form = transcription_form(wav_16k_mono(1.0), "a.wav");
    assert_eq!(post_transcription(&base, form, None).await.status(), 200);
    let parameters = captured.lock().unwrap().unwrap();
    assert_eq!(parameters, VadParameters::default());
}

#[tokio::test]
async fn invalid_server_vad_configuration_is_internal_error() {
    let captured = Arc::new(std::sync::Mutex::new(None));
    let engine = Arc::new(CapturingVad {
        captured: Arc::clone(&captured),
    });
    let mut config = (*cfg(&[])).clone();
    config.silero_min_speech_ms = 60_001;
    let base = spawn_app_with_cfg(engine, auth_keys(&[]), Arc::new(config)).await;
    let form = transcription_form(wav_16k_mono(1.0), "a.wav").text("vad", "silero");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 500);
}

#[tokio::test]
async fn silero_mode_without_a_model_is_400() {
    let base = spawn_fake_app(auth_keys(&[])).await;
    let form = transcription_form(wav_16k_mono(1.0), "a.wav").text("vad", "silero");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 400);
}

#[tokio::test]
async fn only_speech_reaches_the_model_when_a_vad_model_is_loaded() {
    let speech = vec![16_000..32_000, 128_000..144_000];
    let base = spawn_with_vad(speech).await;
    let form = transcription_form(wav_16k_mono(10.0), "a.wav");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(json_body(resp).await["text"], "16000 16000");

    let form =
        transcription_form(wav_16k_mono(10.0), "a.wav").text("response_format", "verbose_json");
    let json = json_body(post_transcription(&base, form, None).await).await;
    assert_eq!(json["segments"][1]["start"], 8.0, "{json}");
}

#[tokio::test]
async fn audio_without_speech_returns_an_empty_text() {
    let base = spawn_with_vad(Vec::new()).await;
    let form = transcription_form(wav_16k_mono(2.0), "a.wav");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(json_body(resp).await["text"], "");
}

#[tokio::test]
async fn empty_audio_returns_an_empty_text_with_a_vad_model() {
    let base = spawn_with_vad(Vec::new()).await;
    let form = transcription_form(wav_16k_mono(0.0), "a.wav");
    let resp = post_transcription(&base, form, None).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(json_body(resp).await["text"], "");
}

/// Every region is at least one engine call, so a long file full of short
/// utterances must not turn into a call per utterance.
#[tokio::test]
async fn short_utterances_in_a_long_file_do_not_multiply_engine_calls() {
    let speech = (0..60).map(|s| s * 16_000..s * 16_000 + 4_000).collect();
    let base = spawn_with_vad(speech).await;
    let form = transcription_form(wav_16k_mono(60.0), "a.wav");
    let json = json_body(post_transcription(&base, form, None).await).await;
    let calls = json["text"].as_str().expect("text").split(' ').count();
    assert!(calls <= 9, "{calls} engine calls for 60 s of audio");
}

/// The VAD pass holds an engine slot, so a client that hangs up has to stop it.
struct SlowVad {
    cancelled: Arc<std::sync::atomic::AtomicBool>,
}

impl SttEngine for SlowVad {
    fn transcribe(
        &self,
        _pcm: &[f32],
        _options: &TranscribeOptions,
        _cancel: &CancelFlag,
    ) -> Result<Transcript, EngineError> {
        panic!("the VAD pass was cancelled, so nothing may be transcribed")
    }

    fn models(&self) -> Vec<ModelInfo> {
        vec![common::model("slow-vad")]
    }

    fn backend(&self) -> String {
        "slow-vad".to_string()
    }

    fn has_vad(&self) -> bool {
        true
    }

    fn speech_ranges(
        &self,
        _pcm: &[f32],
        _parameters: VadParameters,
        cancel: &CancelFlag,
    ) -> Result<Vec<std::ops::Range<usize>>, EngineError> {
        for _ in 0..1_000 {
            if cancel.is_cancelled() {
                self.cancelled
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                return Err(EngineError::Cancelled);
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        Ok(Vec::new())
    }
}

#[tokio::test]
async fn a_dropped_connection_cancels_the_vad_pass() {
    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let engine = Arc::new(SlowVad {
        cancelled: Arc::clone(&cancelled),
    });
    let base = spawn_app(engine, auth_keys(&[])).await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/audio/transcriptions"))
        .timeout(std::time::Duration::from_millis(300))
        .multipart(transcription_form(wav_16k_mono(0.1), "a.wav"))
        .send()
        .await;
    assert!(resp.is_err(), "the client was supposed to give up first");
    for _ in 0..200 {
        if cancelled.load(std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("the VAD pass kept going after the client hung up");
}
