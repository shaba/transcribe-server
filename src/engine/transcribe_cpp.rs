//! Real STT engine backed by the transcribe-cpp crate (transcribe.cpp / ggml).
//!
//! Concurrency: the 0.x C library allows at most one in-flight compute per
//! model, and the crate's `Session` is Send but not Sync (`run` takes
//! `&mut self`). We therefore keep one long-lived `Session` per model behind a
//! `Mutex`: session init allocates decoder/KV state, so creating one per call
//! would be wasted work, and with a single model `--parallel > 1` serializes
//! on the model's compute lock anyway. Real parallelism would need one loaded
//! model copy per worker; not worth the memory until proven needed.
//!
//! Backend modules: when libtranscribe is a dynamic-backend build (the ggml
//! compute backends are loadable modules rather than compiled in — how the
//! distro packages ship it), the host MUST register them before the first
//! model load, or every load fails with `TRANSCRIBE_ERR_BACKEND` and the
//! library logs "failed to initialize CPU backend". `init_backends_default()`
//! is the portable way to do that: it is a no-op returning `Ok(())` in a
//! compiled-in build, and in a dynamic build it loads the modules from the
//! directory the build pinned (or, failing that, from the directory holding
//! libtranscribe itself). `TranscribeCppEngine::load` does that registration.
//!
//! Logging: `init_logging` redirects the library's own stderr sink into
//! `tracing`; `main` calls it once at startup.

use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};

use transcribe_cpp::Task as CppTask;
use transcribe_cpp::{
    Backend, Device, DeviceType, Feature, Itn, Model, ModelOptions, Pnc, RunOptions, Session,
    SessionOptions, StreamOptions, VadOptions, VadSession, init_backends_default,
};

use crate::chunk::params::VadParameters;
use crate::config::ModelSpec;
use crate::engine::{
    CancelFlag, EngineError, ModelInfo, StreamUpdate, SttEngine, SttStream, Task, TimedSpan,
    TranscribeOptions, Transcript,
};

struct LoadedModel {
    model: Model,
    session: Mutex<Session>,
    /// Read once at load: the library's capabilities are immutable for a
    /// loaded model, and building them costs a String per supported language
    /// (a whisper model lists a hundred). /health, every transcription and
    /// every stream ask for this, so it must not be an FFI read plus an
    /// allocation storm each time.
    info: ModelInfo,
}

/// Model-loading knobs, grouped so call sites do not pass a row of booleans.
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadOptions {
    pub no_gpu: bool,
    pub threads: Option<usize>,
    pub device_index: Option<usize>,
    pub no_mmap: bool,
}

/// Engine holding one loaded model per configured alias; the first spec is
/// the default model (used when the request names no model or an unknown one).
pub struct TranscribeCppEngine {
    models: Vec<LoadedModel>,
    session_options: SessionOptions,
    vad: Option<Mutex<VadSession>>,
}

impl TranscribeCppEngine {
    pub fn load(specs: &[ModelSpec], options: LoadOptions) -> Result<Self, EngineError> {
        if specs.is_empty() {
            return Err(EngineError::Failed(
                "no models configured (use --model)".to_string(),
            ));
        }

        Self::init_backends()?;

        let model_options =
            Self::resolve_model_options(options.no_gpu, options.device_index, options.no_mmap)?;
        let session_options = SessionOptions {
            // 0 = library default thread count.
            n_threads: options
                .threads
                .map_or(0, |t| i32::try_from(t).unwrap_or(i32::MAX)),
            ..SessionOptions::default()
        };

        let mut models = Vec::with_capacity(specs.len());
        for spec in specs {
            let model = Model::load_with(&spec.path, &model_options).map_err(|e| {
                EngineError::Failed(format!(
                    "loading model '{}' from {}: {e}",
                    spec.alias,
                    spec.path.display()
                ))
            })?;
            let session = model.session_with(&session_options).map_err(|e| {
                EngineError::Failed(format!("creating session for model '{}': {e}", spec.alias))
            })?;
            tracing::info!(
                alias = %spec.alias,
                arch = %model.arch(),
                backend = %model.backend(),
                "model loaded"
            );
            let info = model_info(&spec.alias, &model)?;
            models.push(LoadedModel {
                model,
                session: Mutex::new(session),
                info,
            });
        }
        Ok(TranscribeCppEngine {
            models,
            session_options,
            vad: None,
        })
    }

    /// Load a VAD model, which makes `speech_ranges` report where the speech
    /// is. It runs on the CPU: the model is tiny, and a GPU would only be
    /// taken away from transcription.
    pub fn load_vad(&mut self, path: &Path, no_mmap: bool) -> Result<(), EngineError> {
        let failed = |e: transcribe_cpp::Error| {
            EngineError::Failed(format!("loading VAD model from {}: {e}", path.display()))
        };
        let options = ModelOptions {
            backend: Backend::Cpu,
            no_mmap,
            ..ModelOptions::default()
        };
        let model = Model::load_with(path, &options).map_err(failed)?;
        self.vad = Some(Mutex::new(model.vad_session().map_err(failed)?));
        Ok(())
    }

    /// Register the ggml backend modules, once per process, before any model
    /// load or device enumeration. The library is idempotent, but registration
    /// is documented as startup-only and must not race enumeration, so the
    /// `Once` is what makes concurrent callers (two engines, parallel tests)
    /// safe rather than merely tidy. The error is reported with the device
    /// count so a misconfigured module directory is obvious from the log line
    /// alone.
    fn init_backends() -> Result<(), EngineError> {
        // The outcome is cached, not just the call: a `Once` hands the error
        // to whoever ran the closure and `Ok(())` to everyone who raced it,
        // and that second caller would then load a model into a process with
        // no backend registered and get the bare "backend error (status 8)"
        // this exists to prevent.
        static BACKENDS: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
        BACKENDS
            .get_or_init(Self::register_backends)
            .clone()
            .map_err(EngineError::Failed)
    }

    fn register_backends() -> Result<(), String> {
        init_backends_default().map_err(|e| {
            format!(
                "registering ggml backend modules: {e} ({} compute device(s) available); \
                 a dynamic-backend libtranscribe needs its backend modules installed \
                 where the build expects them",
                transcribe_cpp::device_count()
            )
        })
    }

    /// Turn `--no-gpu` / `--device` into `ModelOptions`. Without `--device` the
    /// backend policy is unchanged (`Backend::Auto`, or `Backend::Cpu` under
    /// `--no-gpu`).
    ///
    /// With a device and no `--no-gpu`, the backend stays `Auto`, which
    /// upstream accepts alongside an exact CPU, GPU or integrated-GPU handle
    /// and resolves to that device with no fallback. Naming a backend per
    /// device kind instead would only duplicate what the handle already says,
    /// and would have to keep pace with every kind the registry can report
    /// (`sycl` has no `Backend` variant at all). `--no-gpu` still pins
    /// `Backend::Cpu`, which is why it only accepts a CPU device.
    ///
    /// An out-of-range index is a hard error, never a silent fall-back to
    /// automatic selection: upstream treats a NULL device as "automatic", so
    /// an unchecked bad index would quietly ignore the exact-device request.
    fn resolve_model_options(
        no_gpu: bool,
        device_index: Option<usize>,
        no_mmap: bool,
    ) -> Result<ModelOptions, EngineError> {
        let Some(index) = device_index else {
            return Ok(ModelOptions {
                backend: if no_gpu { Backend::Cpu } else { Backend::Auto },
                no_mmap,
                ..ModelOptions::default()
            });
        };
        let device = Self::pick_device(index)?;
        Self::validate_device(index, &device, no_gpu)?;
        Ok(ModelOptions {
            backend: if no_gpu { Backend::Cpu } else { Backend::Auto },
            device: Some(device),
            no_mmap,
            ..ModelOptions::default()
        })
    }

    /// Exact device lookup by the registry index it carries, not by position:
    /// enumeration skips slots it cannot query, so the two differ exactly when
    /// something is wrong.
    fn pick_device(index: usize) -> Result<Device, EngineError> {
        let devices = transcribe_cpp::devices();
        devices
            .iter()
            .find(|d| d.index == Some(index))
            .cloned()
            .ok_or_else(|| {
                let valid: Vec<String> = devices
                    .iter()
                    .filter_map(|d| d.index.map(|i| i.to_string()))
                    .collect();
                EngineError::Failed(format!(
                    "--device {index} is not a registered compute device; \
                     valid indices: {} (see --list-devices)",
                    if valid.is_empty() {
                        "none".to_string()
                    } else {
                        valid.join(", ")
                    }
                ))
            })
    }

    /// ACCEL devices (BLAS, AMX) cannot be primary; `--no-gpu` cannot accept a
    /// non-CPU device.
    fn validate_device(index: usize, device: &Device, no_gpu: bool) -> Result<(), EngineError> {
        if device.device_type == DeviceType::Accel {
            return Err(EngineError::Failed(format!(
                "--device {index} is an accelerator ('{}'), which cannot run a \
                 model on its own; pick the CPU device instead (see \
                 --list-devices)",
                device.name
            )));
        }
        if no_gpu && device.device_type != DeviceType::Cpu {
            return Err(EngineError::Failed(format!(
                "--device {index} selects a '{}' device, but --no-gpu forces \
                 CPU-only inference; drop --no-gpu or pick a CPU device (see \
                 --list-devices)",
                device.kind
            )));
        }
        Ok(())
    }

    /// Requested alias if known, otherwise the default (first) model. Must
    /// stay the same rule as `SttEngine::resolve_model`, which is what the
    /// HTTP layer consults about the model a request will run on.
    fn resolve(&self, alias: Option<&str>) -> &LoadedModel {
        alias
            .and_then(|a| self.models.iter().find(|m| m.info.id == a))
            .unwrap_or(&self.models[0])
    }
}

/// Map a crate transcript onto the engine-level one: milliseconds relative to
/// the audio handed to `run` become seconds relative to the same audio.
///
/// Only the segment, word and token rows are carried over. Token rows keep
/// their sub-word text because the streaming fallback places an agreed text
/// prefix in the audio with them; the rest of the HTTP layer ignores them.
/// The crate's per-token confidence `p` is dropped: it is NaN for families
/// that produce none and verbose_json has nowhere to put it.
fn convert(transcript: transcribe_cpp::Transcript) -> Transcript {
    fn spans(rows: impl IntoIterator<Item = (i64, i64, String)>) -> Vec<TimedSpan> {
        rows.into_iter()
            .map(|(t0_ms, t1_ms, text)| TimedSpan {
                start: t0_ms as f32 / 1000.0,
                end: t1_ms as f32 / 1000.0,
                text,
            })
            .collect()
    }
    Transcript {
        text: transcript.text,
        language: transcript.language,
        segments: spans(
            transcript
                .segments
                .into_iter()
                .map(|s| (s.t0_ms, s.t1_ms, s.text)),
        ),
        words: spans(
            transcript
                .words
                .into_iter()
                .map(|w| (w.t0_ms, w.t1_ms, w.text)),
        ),
        tokens: spans(
            transcript
                .tokens
                .into_iter()
                .map(|t| (t.t0_ms, t.t1_ms, t.text)),
        ),
    }
}

/// Per-request knobs in the crate's run-options shape, shared by the offline
/// `run` path and the native stream begin call.
fn cpp_run_options(
    entry: &LoadedModel,
    request: &TranscribeOptions,
) -> Result<RunOptions, EngineError> {
    // Probed per call rather than cached at load: the probe is a plain
    // struct read behind the FFI, invisible next to the inference it guards.
    let pnc = resolve_pnc(request.pnc, entry.model.supports(Feature::Pnc));
    let itn = resolve_itn(request.itn, entry.model.supports(Feature::Itn));
    let task = match request.task {
        Task::Transcribe => CppTask::Transcribe,
        Task::Translate => {
            // Asked of the cached capabilities, not of the library: the
            // answer cannot change for a loaded model, and rebuilding it
            // allocates a String per supported language.
            if let Some(refusal) = entry.info.translation_refusal(
                &format!("model '{}'", entry.info.id),
                request.target_language.as_deref(),
            ) {
                return Err(EngineError::Unsupported(refusal));
            }
            CppTask::Translate
        }
    };
    // RunOptions::default() asks for TimestampKind::Auto, i.e. the richest
    // granularity the family supports (token-level for GigaAM, segment for
    // whisper). Which rows actually come back is family-dependent, so the
    // mapping below copies whatever is populated and never assumes.
    Ok(RunOptions {
        task,
        language: request.language.clone(),
        // Only meaningful for a translation; the library documents its
        // meaning on a transcribe run as undefined, so it never travels
        // with one whatever the caller put in the options.
        target_language: match request.task {
            Task::Translate => request.target_language.clone(),
            Task::Transcribe => None,
        },
        pnc,
        itn,
        ..RunOptions::default()
    })
}

/// Map a crate error onto the engine's, preserving the cases the HTTP layer
/// treats differently and naming the alias for everything else.
fn map_cpp_error(alias: &str, error: transcribe_cpp::Error) -> EngineError {
    match error {
        transcribe_cpp::Error::Aborted { .. } => EngineError::Cancelled,
        transcribe_cpp::Error::Busy(message) => EngineError::Busy(message),
        transcribe_cpp::Error::UnsupportedRole(message) => EngineError::Unsupported(message),
        // Truncated and repetition-stopped decodes carry the partial they
        // produced; the HTTP layer keeps the hard error, the streaming layer
        // can deliver that text as a final snapshot.
        error @ (transcribe_cpp::Error::OutputTruncated { .. }
        | transcribe_cpp::Error::OutputRepetition { .. }) => {
            let partial = error.partial().cloned().map(convert).map(Box::new);
            EngineError::Incomplete {
                message: format!("model '{alias}': {error}"),
                partial,
            }
        }
        other => EngineError::Failed(format!("model '{alias}': {other}")),
    }
}

/// Route libtranscribe and ggml diagnostics into `tracing` instead of the
/// library's own stderr sink, once per process. The crate logs through the
/// `log` facade and `tracing-subscriber` installs the log-to-tracing bridge,
/// so the lines arrive under the `transcribe_cpp` target and `RUST_LOG` can
/// filter them (`RUST_LOG=transcribe_cpp=warn` quiets the model-load chatter).
///
/// Called from `main` next to the subscriber setup rather than from
/// [`TranscribeCppEngine::load`]: displacing the library's stderr sink is only
/// an improvement where a subscriber exists to receive the messages, and in a
/// process without one -- a test binary, say -- `log` drops them entirely,
/// which would hide exactly the diagnostics a failing model load needs.
///
/// `transcribe_log_set` is a process-global the library documents as
/// once-at-startup, hence the `Once`.
pub fn init_logging() {
    static LOGGING: std::sync::Once = std::sync::Once::new();
    LOGGING.call_once(transcribe_cpp::init_logging);
}

/// What the library reports about a freshly loaded model.
///
/// Capabilities are ASR-only since 0.4: a VAD, LANGID, TURN or DIARIZE model
/// answers `UnsupportedRole` here, and the server says so at load instead of
/// starting and failing every request.
fn model_info(alias: &str, model: &Model) -> Result<ModelInfo, EngineError> {
    let caps = model.capabilities().map_err(|e| match e {
        transcribe_cpp::Error::UnsupportedRole(_) => EngineError::Failed(format!(
            "model '{alias}' does not serve the ASR role; this server transcribes audio"
        )),
        other => EngineError::Failed(format!("reading capabilities of model '{alias}': {other}")),
    })?;
    Ok(ModelInfo {
        id: alias.to_string(),
        arch: model.arch(),
        languages: caps.languages,
        supports_translate: caps.supports_translate,
        translate_target_languages: caps.translate_target_languages,
        // The library reports 0 for "no limit of its own".
        max_audio_sec: (caps.max_audio_ms > 0).then(|| caps.max_audio_ms as f64 / 1000.0),
        supports_streaming: caps.supports_streaming,
        supports_long_form: model.supports(Feature::LongForm),
    })
}

/// Resolve a tri-state request toggle against what the loaded model can
/// actually switch at run time, so a family without the switch is asked for
/// its own default.
///
/// The library tolerates the explicit value either way -- it transcribes with
/// the family default and logs one WARN per run telling the caller to
/// pre-check `transcribe_model_supports`. This is that pre-check: it keeps a
/// server-wide `--pnc` from filling the log with one warning per request for
/// every model that has no such switch.
fn resolve_pnc(requested: Option<bool>, supported: bool) -> Pnc {
    match (requested, supported) {
        (Some(true), true) => Pnc::On,
        (Some(false), true) => Pnc::Off,
        _ => Pnc::Default,
    }
}

/// Convert resolved VAD parameters into the crate's options struct.
fn vad_options(parameters: VadParameters) -> VadOptions {
    VadOptions {
        threshold: parameters.threshold,
        neg_threshold: parameters.neg_threshold,
        min_speech_ms: parameters.min_speech_ms,
        min_silence_ms: parameters.min_silence_ms,
        speech_pad_ms: parameters.speech_pad_ms,
        max_speech_ms: parameters.max_speech_ms,
    }
}

/// [`resolve_pnc`] for the ITN switch; the two crate enums are distinct types.
fn resolve_itn(requested: Option<bool>, supported: bool) -> Itn {
    match (requested, supported) {
        (Some(true), true) => Itn::On,
        (Some(false), true) => Itn::Off,
        _ => Itn::Default,
    }
}

/// `--list-devices`: enumerate compute devices and print them to stdout, then
/// return. Registers backend modules first (see [`TranscribeCppEngine::init_backends`])
/// so the registry is populated the same way a real model load would see it;
/// no model is loaded. This is the only entry point `src/main.rs` needs, so
/// crate-specific types stay confined to this module.
pub fn print_devices() -> Result<(), EngineError> {
    TranscribeCppEngine::init_backends()?;
    let devices = transcribe_cpp::devices();
    if devices.is_empty() {
        println!("no compute devices registered");
        return Ok(());
    }
    println!(
        "{:<5} {:<7} {:<8} {:<24} {:>10} {:>10}",
        "INDEX", "TYPE", "KIND", "NAME", "MEM_TOT", "MEM_FREE"
    );
    for device in &devices {
        println!(
            "{:<5} {:<7} {:<8} {:<24} {:>10} {:>10}",
            device
                .index
                .map_or_else(|| "?".to_string(), |i| i.to_string()),
            device_type_label(device.device_type),
            device.kind,
            device.name,
            format_memory(device.memory_total),
            format_memory(device.memory_free),
        );
        if !device.description.is_empty() {
            println!("      {}", device.description);
        }
    }
    Ok(())
}

fn device_type_label(device_type: DeviceType) -> &'static str {
    match device_type {
        DeviceType::Cpu => "cpu",
        DeviceType::Gpu => "gpu",
        DeviceType::Igpu => "igpu",
        DeviceType::Accel => "accel",
        DeviceType::Unknown => "unknown",
    }
}

fn format_memory(bytes: u64) -> String {
    if bytes == 0 {
        "-".to_string()
    } else {
        format!("{} MiB", bytes / (1024 * 1024))
    }
}

enum StreamCommand {
    Feed(Vec<f32>),
    Finalize,
    Abort,
}

/// A native stream driven by a dedicated thread: the crate's `Stream<'_>`
/// borrows its `Session`, so both must live in the same closure rather than in
/// a self-referential struct. `feed`/`finalize` block on a reply channel; the
/// WebSocket layer runs them on a blocking task.
struct NativeCppStream {
    commands: mpsc::Sender<StreamCommand>,
    events: mpsc::Receiver<Result<StreamUpdate, EngineError>>,
}

impl SttStream for NativeCppStream {
    fn feed(&mut self, pcm: &[f32]) -> Result<StreamUpdate, EngineError> {
        self.commands
            .send(StreamCommand::Feed(pcm.to_vec()))
            .map_err(|_| EngineError::Failed("stream worker exited".to_string()))?;
        self.events
            .recv()
            .unwrap_or_else(|_| Err(EngineError::Failed("stream worker exited".to_string())))
    }

    fn finalize(&mut self) -> Result<StreamUpdate, EngineError> {
        self.commands
            .send(StreamCommand::Finalize)
            .map_err(|_| EngineError::Failed("stream worker exited".to_string()))?;
        self.events
            .recv()
            .unwrap_or_else(|_| Err(EngineError::Failed("stream worker exited".to_string())))
    }
}

impl Drop for NativeCppStream {
    fn drop(&mut self) {
        // The thread may already have exited after finalize; ignore that.
        let _ = self.commands.send(StreamCommand::Abort);
    }
}

fn stream_update(
    text: transcribe_cpp::StreamText,
    update: &transcribe_cpp::StreamUpdate,
    is_final: bool,
) -> StreamUpdate {
    StreamUpdate {
        full: text.full,
        committed: text.committed,
        tentative: text.tentative,
        committed_changed: update.committed_changed,
        tentative_changed: update.tentative_changed,
        is_final,
    }
}

/// The partial a truncated/repeating decode kept, mapped into our transcript.
fn incomplete_transcript(error: &transcribe_cpp::Error) -> Option<Transcript> {
    error.partial().cloned().map(convert)
}

fn incomplete_stream_update(transcript: Transcript) -> StreamUpdate {
    StreamUpdate {
        full: transcript.text.clone(),
        committed: transcript.text,
        tentative: String::new(),
        committed_changed: true,
        tentative_changed: false,
        is_final: true,
    }
}

fn spawn_native_stream(
    entry: &LoadedModel,
    session_options: SessionOptions,
    run_options: RunOptions,
) -> Result<NativeCppStream, EngineError> {
    let (command_tx, command_rx) = mpsc::channel();
    let (event_tx, event_rx) = mpsc::channel();
    let (ready_tx, ready_rx) = mpsc::channel();
    let model = entry.model.clone();
    let alias = entry.info.id.clone();
    std::thread::Builder::new()
        .name("transcribe-stream".to_string())
        .spawn(move || {
            let mut session = match model.session_with(&session_options) {
                Ok(session) => session,
                Err(e) => {
                    let _ = ready_tx.send(Err(EngineError::Failed(format!(
                        "creating stream session for model '{alias}': {e}"
                    ))));
                    return;
                }
            };
            let mut stream = match session.stream(&run_options, &StreamOptions::default()) {
                Ok(stream) => stream,
                Err(e) => {
                    let _ = ready_tx.send(Err(map_cpp_error(&alias, e)));
                    return;
                }
            };
            if ready_tx.send(Ok(())).is_err() {
                return;
            }
            while let Ok(command) = command_rx.recv() {
                match command {
                    StreamCommand::Feed(pcm) => match stream.feed(&pcm) {
                        Ok(update) => {
                            let text = stream.text();
                            if event_tx
                                .send(Ok(stream_update(text, &update, false)))
                                .is_err()
                            {
                                break;
                            }
                        }
                        Err(e) => match incomplete_transcript(&e) {
                            Some(transcript) => {
                                let _ = event_tx.send(Ok(incomplete_stream_update(transcript)));
                            }
                            None => {
                                let _ = event_tx.send(Err(map_cpp_error(&alias, e)));
                            }
                        },
                    },
                    StreamCommand::Finalize => {
                        match stream.finalize() {
                            Ok(update) => {
                                let text = stream.text();
                                let _ = event_tx.send(Ok(stream_update(text, &update, false)));
                            }
                            Err(e) => {
                                let _ = event_tx.send(Err(map_cpp_error(&alias, e)));
                            }
                        }
                        break;
                    }
                    StreamCommand::Abort => {
                        stream.reset();
                        break;
                    }
                }
            }
        })
        .map_err(|e| EngineError::Failed(format!("starting stream thread: {e}")))?;
    match ready_rx.recv() {
        Ok(Ok(())) => Ok(NativeCppStream {
            commands: command_tx,
            events: event_rx,
        }),
        Ok(Err(e)) => Err(e),
        Err(_) => Err(EngineError::Failed(
            "stream worker exited during setup".to_string(),
        )),
    }
}

impl SttEngine for TranscribeCppEngine {
    fn transcribe(
        &self,
        pcm: &[f32],
        request: &TranscribeOptions,
        cancel: &CancelFlag,
    ) -> Result<Transcript, EngineError> {
        let entry = self.resolve(request.model.as_deref());
        let options = cpp_run_options(entry, request)?;
        // A poisoned lock means a previous run panicked; the session itself
        // stays usable (the crate recovers its own locks the same way).
        let mut session = crate::lock_unpoisoned(&entry.session);
        // run() blocks for the whole inference, so the only way to stop it is
        // the library's abort callback, polled between decode steps. A token
        // per call, cleared after: a token left installed would let a later
        // cancel abort an unrelated run on this session. (Families that do not
        // honor the callback simply run to completion; the library reports
        // that as Feature::Cancellation.)
        let token = transcribe_cpp::CancelToken::new();
        session.set_cancel_token(&token);
        let guard = cancel.on_cancel(Arc::new(move || token.cancel()));
        // A cancel that landed while this call was being set up must be seen
        // here: the caller is already gone, and starting the run would burn
        // the engine slot on an answer nobody reads.
        let result = if cancel.is_cancelled() {
            Err(transcribe_cpp::Error::Aborted {
                message: "cancelled before the run started".to_string(),
                partial: None,
            })
        } else {
            session.run(pcm, &options)
        };
        drop(guard);
        session.clear_cancel_token();
        result
            .map(convert)
            .map_err(|e| map_cpp_error(&entry.info.id, e))
    }

    fn has_vad(&self) -> bool {
        self.vad.is_some()
    }

    fn speech_ranges(
        &self,
        pcm: &[f32],
        parameters: VadParameters,
        cancel: &CancelFlag,
    ) -> Result<Vec<Range<usize>>, EngineError> {
        let Some(vad) = &self.vad else {
            return Ok(Vec::new());
        };
        let options = vad_options(parameters);
        let mut session = crate::lock_unpoisoned(vad);
        // Same abort path as `transcribe`, including the check for a cancel
        // that landed before the abort action was installed.
        let token = transcribe_cpp::CancelToken::new();
        session.set_cancel_token(&token);
        let guard = cancel.on_cancel(Arc::new(move || token.cancel()));
        let result = if cancel.is_cancelled() {
            Err(transcribe_cpp::Error::Aborted {
                message: "cancelled before the VAD pass started".to_string(),
                partial: None,
            })
        } else {
            session.run(pcm, &options)
        };
        drop(guard);
        session.clear_cancel_token();
        let result = result.map_err(|e| map_cpp_error("vad", e))?;
        let sample = |s: i64| usize::try_from(s).unwrap_or(0).min(pcm.len());
        Ok(result
            .segments
            .iter()
            .map(|s| sample(s.start_sample)..sample(s.end_sample))
            .collect())
    }

    fn start_stream(
        &self,
        request: &TranscribeOptions,
    ) -> Result<Option<Box<dyn SttStream>>, EngineError> {
        let entry = self.resolve(request.model.as_deref());
        if !entry.info.supports_streaming {
            return Ok(None);
        }
        let run_options = cpp_run_options(entry, request)?;
        let stream = spawn_native_stream(entry, self.session_options.clone(), run_options)?;
        Ok(Some(Box::new(stream)))
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.models.iter().map(|entry| entry.info.clone()).collect()
    }

    fn resolve_model(&self, alias: Option<&str>) -> Option<ModelInfo> {
        // Overridden so the common path clones one entry instead of the whole
        // list, and so the fallback stays literally the one `resolve` applies.
        Some(self.resolve(alias).info.clone())
    }

    fn backend(&self) -> String {
        // What the library actually bound for the default model, e.g.
        // "cpu", "metal", "cuda" (detects CPU fallback after a GPU request).
        self.models[0].model.backend()
    }
}

#[cfg(test)]
mod tests {
    use super::{LoadOptions, TranscribeCppEngine, convert, resolve_itn, resolve_pnc, vad_options};
    use crate::chunk::params::VadParameters;
    use crate::config::ModelSpec;
    use crate::engine::{CancelFlag, SttEngine, TranscribeOptions};
    use transcribe_cpp::{Backend, Itn, Pnc};

    #[test]
    fn toggles_apply_only_to_models_that_switch_them() {
        assert_eq!(resolve_pnc(Some(true), true), Pnc::On);
        assert_eq!(resolve_pnc(Some(false), true), Pnc::Off);
        assert_eq!(resolve_itn(Some(true), true), Itn::On);
        assert_eq!(resolve_itn(Some(false), true), Itn::Off);
        // Unset stays the family default whatever the model supports, and an
        // explicit value on a family without the switch does too.
        for supported in [true, false] {
            assert_eq!(resolve_pnc(None, supported), Pnc::Default);
            assert_eq!(resolve_itn(None, supported), Itn::Default);
        }
        for requested in [Some(true), Some(false)] {
            assert_eq!(resolve_pnc(requested, false), Pnc::Default);
            assert_eq!(resolve_itn(requested, false), Itn::Default);
        }
    }

    #[test]
    fn vad_options_maps_every_parameter() {
        let options = vad_options(VadParameters {
            threshold: 0.6,
            neg_threshold: 0.45,
            min_speech_ms: 300,
            min_silence_ms: 150,
            speech_pad_ms: 50,
            max_speech_ms: 5000,
        });
        assert_eq!(options.threshold, 0.6);
        assert_eq!(options.neg_threshold, 0.45);
        assert_eq!(options.min_speech_ms, 300);
        assert_eq!(options.min_silence_ms, 150);
        assert_eq!(options.speech_pad_ms, 50);
        assert_eq!(options.max_speech_ms, 5000);
    }

    #[test]
    fn convert_maps_milliseconds_to_seconds() {
        let crate_transcript = transcribe_cpp::Transcript {
            text: "hello world".to_string(),
            language: Some("en".to_string()),
            segments: vec![transcribe_cpp::Segment {
                t0_ms: 40,
                t1_ms: 1_240,
                text: "hello world".to_string(),
                ..Default::default()
            }],
            words: vec![
                transcribe_cpp::Word {
                    t0_ms: 40,
                    t1_ms: 520,
                    text: "hello".to_string(),
                    ..Default::default()
                },
                transcribe_cpp::Word {
                    t0_ms: 560,
                    t1_ms: 1_240,
                    text: "world".to_string(),
                    ..Default::default()
                },
            ],
            tokens: vec![
                transcribe_cpp::Token {
                    t0_ms: 40,
                    t1_ms: 200,
                    text: "\u{2581}hello".to_string(),
                    ..Default::default()
                },
                transcribe_cpp::Token {
                    t0_ms: 200,
                    t1_ms: 440,
                    text: "\u{2581}world".to_string(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let result = convert(crate_transcript);
        assert_eq!(result.text, "hello world");
        assert_eq!(result.language.as_deref(), Some("en"));
        assert_eq!(result.segments.len(), 1);
        assert_eq!(result.segments[0].start, 0.04);
        assert_eq!(result.segments[0].end, 1.24);
        assert_eq!(result.segments[0].text, "hello world");
        let words: Vec<(f32, f32, &str)> = result
            .words
            .iter()
            .map(|w| (w.start, w.end, w.text.as_str()))
            .collect();
        assert_eq!(
            words,
            [(0.04, 0.52, "hello"), (0.56, 1.24, "world")],
            "word rows must keep order and text"
        );
        let tokens: Vec<(f32, f32, &str)> = result
            .tokens
            .iter()
            .map(|t| (t.start, t.end, t.text.as_str()))
            .collect();
        assert_eq!(
            tokens,
            [(0.04, 0.2, "\u{2581}hello"), (0.2, 0.44, "\u{2581}world")],
            "token rows must keep their sub-word text"
        );
    }

    #[test]
    fn convert_without_timestamp_rows_yields_text_only() {
        let result = convert(transcribe_cpp::Transcript {
            text: "no rows".to_string(),
            ..Default::default()
        });
        assert_eq!(result.text, "no rows");
        assert!(result.segments.is_empty());
        assert!(result.words.is_empty());
        assert!(result.language.is_none());
    }

    #[test]
    fn load_without_specs_fails() {
        let err = TranscribeCppEngine::load(
            &[],
            LoadOptions {
                no_gpu: true,
                ..LoadOptions::default()
            },
        )
        .err()
        .expect("load must fail without specs");
        assert!(err.to_string().contains("no models configured"));
    }

    #[test]
    fn load_with_missing_file_fails() {
        let specs = [ModelSpec {
            alias: "missing".to_string(),
            path: "/nonexistent/model.gguf".into(),
        }];
        let err = TranscribeCppEngine::load(
            &specs,
            LoadOptions {
                no_gpu: true,
                ..LoadOptions::default()
            },
        )
        .err()
        .expect("load must fail for a missing file");
        let msg = err.to_string();
        assert!(msg.contains("missing"), "unexpected error: {msg}");
    }

    /// An out-of-range --device index must fail outright, never fall back to
    /// automatic selection: upstream treats a NULL device as "automatic", so
    /// silently ignoring a bad index would quietly defeat the exact-device
    /// request. The rejection must also point at --list-devices.
    #[test]
    fn load_rejects_out_of_range_device_index() {
        let specs = [ModelSpec {
            alias: "missing".to_string(),
            path: "/nonexistent/model.gguf".into(),
        }];
        // Register backends first so device_count() below reflects reality;
        // load() would do this itself, but the index needs to be computed
        // to guarantee it is out of range regardless of the environment.
        let _ = TranscribeCppEngine::init_backends();
        let bad_index = transcribe_cpp::device_count() + 1000;
        let err = TranscribeCppEngine::load(
            &specs,
            LoadOptions {
                device_index: Some(bad_index),
                ..LoadOptions::default()
            },
        )
        .err()
        .expect("out-of-range device index must fail");
        let msg = err.to_string();
        assert!(msg.contains("not a registered"), "unexpected error: {msg}");
        assert!(msg.contains("--list-devices"), "unexpected error: {msg}");
    }

    /// The index is the registry index the device carries, which is what
    /// --list-devices prints. Enumeration skips slots it cannot query, so a
    /// position-based lookup would select the wrong device the moment the two
    /// diverge -- the exact silent mis-selection --device exists to prevent.
    #[test]
    fn a_selected_device_is_the_one_that_index_names() {
        let _ = TranscribeCppEngine::init_backends();
        let devices = transcribe_cpp::devices();
        let Some(expected) = devices.first() else {
            return; // No compute device registered in this environment.
        };
        let index = expected.index.expect("enumerated devices carry an index");
        let options = TranscribeCppEngine::resolve_model_options(false, Some(index), false)
            .expect("a listed device must resolve");
        let selected = options.device.expect("an exact device was requested");
        assert_eq!(selected.index, Some(index));
        assert_eq!(selected.name, expected.name);
        // Auto is what upstream pairs with an exact CPU/GPU/iGPU handle.
        assert_eq!(options.backend, Backend::Auto);
    }

    /// --no-gpu means strict CPU, so it can only be combined with a CPU
    /// device; the two must not silently override each other.
    #[test]
    fn no_gpu_keeps_the_cpu_backend_for_a_cpu_device() {
        let _ = TranscribeCppEngine::init_backends();
        let devices = transcribe_cpp::devices();
        let Some(cpu) = devices
            .iter()
            .find(|d| d.device_type == transcribe_cpp::DeviceType::Cpu)
        else {
            return; // No CPU device registered in this environment.
        };
        let index = cpu.index.expect("enumerated devices carry an index");
        let options = TranscribeCppEngine::resolve_model_options(true, Some(index), false)
            .expect("a CPU device must be compatible with --no-gpu");
        assert_eq!(options.backend, Backend::Cpu);
        assert!(options.device.is_some());
    }

    /// A dynamic-backend libtranscribe registers no compute device until the
    /// host asks for it, and every model load then fails with a bare "backend
    /// error (status 8)". `load` must do that registration itself: after it
    /// runs, the process has at least one device. Repeated calls stay fine
    /// (the library call is idempotent), which is what lets `load` run it
    /// unconditionally rather than behind a `Once` of its own.
    #[test]
    fn load_registers_backend_modules() {
        // Any load attempt reaches init_backends() — a missing model file
        // fails later, at model load, not before.
        let specs = [ModelSpec {
            alias: "missing".to_string(),
            path: "/nonexistent/model.gguf".into(),
        }];
        let _ = TranscribeCppEngine::load(
            &specs,
            LoadOptions {
                no_gpu: true,
                ..LoadOptions::default()
            },
        );
        assert!(
            transcribe_cpp::device_count() > 0,
            "no compute device registered after load(); backend modules were not loaded"
        );
        TranscribeCppEngine::init_backends().expect("init_backends must be idempotent");
    }

    /// A cancel that arrives before the run starts must be honored without
    /// touching the model: with a real model loaded this is the path a client
    /// that hangs up during the queue wait takes.
    #[test]
    #[ignore = "needs TS_TEST_MODEL pointing at a real GGUF model"]
    fn test_real_model_cancelled_before_run() {
        let path = std::env::var("TS_TEST_MODEL").expect("TS_TEST_MODEL not set");
        let specs = [ModelSpec {
            alias: "test".to_string(),
            path: path.into(),
        }];
        let engine = TranscribeCppEngine::load(
            &specs,
            LoadOptions {
                no_gpu: true,
                ..LoadOptions::default()
            },
        )
        .expect("load model");
        let cancel = CancelFlag::new();
        cancel.cancel();
        let err = engine
            .transcribe(
                &vec![0.0f32; 16_000],
                &TranscribeOptions::default(),
                &cancel,
            )
            .expect_err("a cancelled call must not transcribe");
        assert!(
            matches!(err, crate::engine::EngineError::Cancelled),
            "{err}"
        );
    }

    /// Native streaming smoke: needs TS_TEST_STREAMING_MODEL (a model whose
    /// capabilities advertise streaming, e.g. moonshine-streaming) and
    /// TS_TEST_AUDIO (a WAV readable by libav/hound).
    #[test]
    #[ignore = "needs TS_TEST_STREAMING_MODEL and TS_TEST_AUDIO"]
    fn test_real_model_native_stream() {
        let model_path =
            std::env::var("TS_TEST_STREAMING_MODEL").expect("TS_TEST_STREAMING_MODEL not set");
        let audio_path = std::env::var("TS_TEST_AUDIO").expect("TS_TEST_AUDIO not set");
        let data = std::fs::read(audio_path).expect("read audio");
        let pcm = crate::audio::decode_to_pcm_16k(&data).expect("decode audio");
        let specs = [ModelSpec {
            alias: "stream".to_string(),
            path: model_path.into(),
        }];
        let engine = TranscribeCppEngine::load(
            &specs,
            LoadOptions {
                no_gpu: true,
                ..LoadOptions::default()
            },
        )
        .expect("load model");
        let options = TranscribeOptions {
            model: Some("stream".to_string()),
            ..TranscribeOptions::default()
        };
        let mut stream = engine
            .start_stream(&options)
            .expect("start stream")
            .expect("model must advertise streaming");
        let mut last = String::new();
        for chunk in pcm.chunks(1600) {
            let update = stream.feed(chunk).expect("feed");
            if !update.full.is_empty() {
                last = update.full;
            }
        }
        let update = stream.finalize().expect("finalize");
        let text = if update.full.trim().is_empty() {
            last
        } else {
            update.full
        };
        assert!(!text.trim().is_empty(), "native stream produced no text");
    }

    /// Audio past the 25 s training window must be accepted, not rejected:
    /// 0.5 windows it inside one run (GigaAM) or otherwise has no cap.
    #[test]
    #[ignore = "needs TS_TEST_MODEL pointing at a real GGUF model"]
    fn test_real_model_long_form_audio() {
        let path = std::env::var("TS_TEST_MODEL").expect("TS_TEST_MODEL not set");
        let specs = [ModelSpec {
            alias: "test".to_string(),
            path: path.into(),
        }];
        let engine = TranscribeCppEngine::load(
            &specs,
            LoadOptions {
                no_gpu: true,
                ..LoadOptions::default()
            },
        )
        .expect("load model");
        let cancel = CancelFlag::new();
        let pcm = vec![0.0f32; 40 * 16_000];
        let options = TranscribeOptions {
            model: Some("test".to_string()),
            ..TranscribeOptions::default()
        };
        let result = engine
            .transcribe(&pcm, &options, &cancel)
            .expect("40 s must not be rejected as input too long");
        for span in result.segments.iter().chain(result.words.iter()) {
            assert!(
                span.start >= 0.0 && span.end <= 40.5 && span.start <= span.end,
                "row outside the 40 s buffer: {span:?}"
            );
        }
    }

    /// Real-model smoke test: TS_TEST_MODEL=/path/to/model.gguf cargo test \
    ///   --features engine-transcribe -- --ignored
    #[test]
    #[ignore = "needs TS_TEST_MODEL pointing at a real GGUF model"]
    fn test_real_model_smoke() {
        let path = std::env::var("TS_TEST_MODEL").expect("TS_TEST_MODEL not set");
        let specs = [ModelSpec {
            alias: "test".to_string(),
            path: path.into(),
        }];
        let engine = TranscribeCppEngine::load(
            &specs,
            LoadOptions {
                no_gpu: true,
                ..LoadOptions::default()
            },
        )
        .expect("load model");
        let models = engine.models();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "test");
        assert!(!models[0].arch.is_empty());
        assert!(!engine.backend().is_empty());
        if models[0].arch == "gigaam" {
            // 0.5 reports no practical audio limit because it stitches
            // overlapping encoder windows, and it still has no stream API.
            assert!(models[0].supports_long_form, "gigaam is long-form");
            assert!(
                models[0].max_audio_sec.is_none(),
                "gigaam advertises no cap"
            );
            assert!(!models[0].supports_streaming, "gigaam has no native stream");
        }
        // 1 second of silence at 16 kHz; any text (possibly empty) is fine.
        let pcm = vec![0.0f32; 16000];
        let options = |alias: &str| TranscribeOptions {
            model: Some(alias.to_string()),
            ..TranscribeOptions::default()
        };
        let cancel = CancelFlag::new();
        let result = engine
            .transcribe(&pcm, &options("test"), &cancel)
            .expect("transcribe silence");
        // Unknown alias falls back to the default (first) model.
        let result2 = engine
            .transcribe(&pcm, &options("no-such-alias"), &cancel)
            .expect("transcribe with unknown alias");
        assert_eq!(result.text.is_empty(), result2.text.is_empty());
        // Timestamp rows, when the family produces them, stay inside the audio.
        for span in result.segments.iter().chain(result.words.iter()) {
            assert!(
                span.start >= 0.0 && span.end <= 1.1 && span.start <= span.end,
                "row outside the 1 s buffer: {span:?}"
            );
        }
    }
}
