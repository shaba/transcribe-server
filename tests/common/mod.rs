#![allow(dead_code)]

//! Shared integration-test helpers: spawn the app on an ephemeral port
//! with FakeEngine and configurable auth keys.

use std::sync::Arc;

use clap::Parser;
use transcribe_server::auth::AuthKeys;
use transcribe_server::config::Config;
use transcribe_server::engine::fake::FakeEngine;
use transcribe_server::engine::{
    CancelFlag, EngineError, ModelInfo, SttEngine, TranscribeOptions, Transcript,
};
use transcribe_server::server::{AppState, build_router};

/// Build AuthKeys from a list of accepted keys (empty = auth disabled).
pub fn auth_keys(keys: &[&str]) -> AuthKeys {
    AuthKeys::new(keys.iter().map(|k| k.to_string()))
}

/// Spawn the app on an ephemeral port; returns the base URL.
pub fn cfg(args: &[&str]) -> Arc<Config> {
    let mut argv = vec!["ts"];
    argv.extend_from_slice(args);
    Arc::new(Config::try_parse_from(argv).expect("parse config"))
}

pub async fn spawn_app(engine: Arc<dyn SttEngine>, keys: AuthKeys) -> String {
    spawn_app_with_cfg(engine, keys, cfg(&["--parallel", "2"])).await
}

/// Spawn the app with an explicit Config (for non-default limits etc.).
pub async fn spawn_app_with_cfg(
    engine: Arc<dyn SttEngine>,
    keys: AuthKeys,
    cfg: Arc<Config>,
) -> String {
    let router = build_router(AppState::new(engine, cfg), keys);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve");
    });
    format!("http://{addr}")
}

pub async fn spawn_fake_app(keys: AuthKeys) -> String {
    spawn_app(Arc::new(FakeEngine), keys).await
}

/// Parse a response body as JSON, with one failure message across tests.
pub async fn json_body(resp: reqwest::Response) -> serde_json::Value {
    resp.json().await.expect("JSON body")
}

/// PCM16LE frame: `samples` i16 samples of a 440 Hz sine at half amplitude.
pub fn sine_frame(samples: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples * 2);
    for k in 0..samples {
        let value = (2.0 * std::f64::consts::PI * 440.0 * k as f64 / 16_000.0).sin() * 0.5;
        bytes.extend_from_slice(&((value * 32767.0) as i16).to_le_bytes());
    }
    bytes
}

/// A command for the compiled server binary, with stdout piped for
/// `next_listener`-style tests.
pub fn server_command() -> tokio::process::Command {
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_transcribe-server"));
    command
        .stdout(std::process::Stdio::piped())
        .kill_on_drop(true);
    command
}

/// Closure-driven engine for tests that need one specific behaviour.
pub struct StubEngine<F> {
    models: Vec<ModelInfo>,
    backend: &'static str,
    transcribe: F,
}

pub fn stub_engine<F>(
    models: Vec<ModelInfo>,
    backend: &'static str,
    transcribe: F,
) -> Arc<dyn SttEngine>
where
    F: Fn(&[f32], &TranscribeOptions, &CancelFlag) -> Result<Transcript, EngineError>
        + Send
        + Sync
        + 'static,
{
    Arc::new(StubEngine {
        models,
        backend,
        transcribe,
    })
}

impl<F> SttEngine for StubEngine<F>
where
    F: Fn(&[f32], &TranscribeOptions, &CancelFlag) -> Result<Transcript, EngineError>
        + Send
        + Sync
        + 'static,
{
    fn transcribe(
        &self,
        pcm: &[f32],
        options: &TranscribeOptions,
        cancel: &CancelFlag,
    ) -> Result<Transcript, EngineError> {
        (self.transcribe)(pcm, options, cancel)
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.models.clone()
    }

    fn backend(&self) -> String {
        self.backend.to_string()
    }
}

/// One model info with just an id, for stubs.
pub fn model(id: &str) -> ModelInfo {
    ModelInfo {
        id: id.to_string(),
        ..ModelInfo::default()
    }
}
