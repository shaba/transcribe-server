use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use tracing_subscriber::EnvFilter;

use transcribe_server::auth::{AuthKeys, wipe_secret};
use transcribe_server::config::Config;
use transcribe_server::engine::SttEngine;
use transcribe_server::engine::fake::FakeEngine;
use transcribe_server::server::{AppState, build_router};

#[cfg(unix)]
mod idle_worker;

fn main() -> ExitCode {
    let cfg = Config::parse();
    #[cfg(unix)]
    if let Some(mode) = cfg.on_demand_mode()
        && !cfg.list_devices
    {
        // The supervisor must never initialize Tokio, tracing or native backends.
        return match idle_worker::run(cfg, mode) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        };
    }
    init_tracing(cfg.verbose);
    let outcome = if cfg.list_devices {
        init_native_logging();
        list_devices()
    } else {
        run(cfg)
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            tracing::error!("{message}");
            ExitCode::FAILURE
        }
    }
}

/// Send the native library's diagnostics through the subscriber installed
/// above, so they carry a level and RUST_LOG can filter them. A no-op without
/// the engine, which is the only thing that has a native library to quiet.
fn init_native_logging() {
    #[cfg(feature = "engine-transcribe")]
    transcribe_server::engine::transcribe_cpp::init_logging();
}

/// `--list-devices`: print the enumerated compute devices and exit, without
/// loading a model. Works with or without `-m`, since it never builds an
/// engine. All transcribe-cpp-crate-specific code stays in
/// `engine::transcribe_cpp`; this is the one helper it exposes for main.rs.
fn list_devices() -> Result<(), String> {
    #[cfg(feature = "engine-transcribe")]
    {
        transcribe_server::engine::transcribe_cpp::print_devices().map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "engine-transcribe"))]
    {
        Err(
            "--list-devices needs the engine-transcribe feature; rebuild with \
             --features engine-transcribe"
                .to_string(),
        )
    }
}

/// RUST_LOG overrides everything; otherwise -v selects debug, default info.
fn init_tracing(verbose: bool) {
    let default = if verbose { "debug" } else { "info" };
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

fn auth_keys(cfg: &Config) -> Result<AuthKeys, String> {
    let keys = cfg
        .all_api_keys()
        .map_err(|e| format!("reading API keys: {e}"))?;
    Ok(AuthKeys::new(keys))
}

/// One no-model startup error shared by the eager and the on-demand paths.
#[cfg(any(unix, feature = "engine-transcribe"))]
const NO_MODEL_MSG: &str = "no model specified: pass -m /path/to/model.gguf, --model-file or \
                            --model-dir (or --engine fake for testing)";

#[tokio::main]
async fn run(mut cfg: Config) -> Result<(), String> {
    let keys = auth_keys(&cfg)?;
    // Keep only the hashes past this point: nothing else reads the raw keys,
    // and wiping keeps them out of heap memory a later fork would copy.
    for key in &mut cfg.api_key {
        wipe_secret(key);
    }
    cfg.api_key.clear();
    cfg.vad_parameters()
        .map_err(|e| format!("invalid Silero VAD configuration: {e}"))?;
    if keys.is_empty() {
        tracing::warn!("no API keys configured, authentication is disabled");
    }
    #[cfg(not(unix))]
    if cfg.on_demand_mode().is_some() {
        return Err("on-demand worker mode requires Unix".into());
    }

    init_native_logging();
    let engine = build_engine(&cfg)?;
    tracing::info!(
        backend = %engine.backend(),
        // Ids only: a ModelInfo carries every language the model enumerates,
        // which is a hundred of them for a whisper model.
        models = ?engine.models().iter().map(|m| &m.id).collect::<Vec<_>>(),
        "engine ready"
    );

    let state = AppState::new(engine, Arc::new(cfg));
    let addr = (state.cfg.host.as_str(), state.cfg.port);
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("binding {}:{}: {e}", addr.0, addr.1))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?;
    tracing::info!("listening on http://{local}");

    axum::serve(listener, build_router(state, keys))
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| format!("server error: {e}"))
}

fn build_engine(cfg: &Config) -> Result<Arc<dyn SttEngine>, String> {
    match cfg.engine.as_str() {
        "fake" => Ok(Arc::new(FakeEngine)),
        "transcribe" => {
            #[cfg(feature = "engine-transcribe")]
            {
                if cfg.model.is_empty() && cfg.model_file.is_none() && cfg.model_dir.is_none() {
                    return Err(NO_MODEL_MSG.to_string());
                }
                let specs = cfg
                    .model_specs()
                    .map_err(|e| format!("invalid model configuration: {e}"))?;
                if specs.is_empty() {
                    return Err(NO_MODEL_MSG.to_string());
                }
                let mut engine =
                    transcribe_server::engine::transcribe_cpp::TranscribeCppEngine::load(
                        &specs,
                        transcribe_server::engine::transcribe_cpp::LoadOptions {
                            no_gpu: cfg.no_gpu,
                            threads: cfg.threads,
                            device_index: cfg.device,
                            no_mmap: cfg.no_mmap,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                if let Some(path) = &cfg.vad_model {
                    engine
                        .load_vad(path, cfg.no_mmap)
                        .map_err(|e| e.to_string())?;
                }
                Ok(Arc::new(engine))
            }
            #[cfg(not(feature = "engine-transcribe"))]
            {
                Err(
                    "this binary was built without the engine-transcribe feature; \
                     use --engine fake or rebuild with --features engine-transcribe"
                        .to_string(),
                )
            }
        }
        other => Err(format!(
            "unknown engine: {other} (expected \"transcribe\" or \"fake\")"
        )),
    }
}

async fn shutdown_signal() {
    #[cfg(unix)]
    if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        tokio::select! {
            _ = term.recv() => {},
            _ = tokio::signal::ctrl_c() => {},
        }
        tracing::info!("shutdown signal received, draining connections");
        return;
    }
    if let Err(e) = tokio::signal::ctrl_c().await {
        tracing::error!("failed to install shutdown signal handler: {e}");
        return;
    }
    tracing::info!("shutdown signal received, draining connections");
}
