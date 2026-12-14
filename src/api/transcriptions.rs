//! POST /v1/audio/transcriptions and /v1/audio/translations: OpenAI-compatible
//! multipart speech-to-text.
//!
//! The transcriptions route is the dictation contract every OpenAI STT client
//! sends: multipart fields `file` (required), `model`, `language`,
//! `response_format` (json|verbose_json|text, default json). Unknown extra
//! fields are ignored, like the OpenAI API does. The translations route takes
//! the same fields and asks the model to translate instead; both share one
//! handler because only the task differs.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::multipart::MultipartError;
use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use crate::api::error::ApiError;
use crate::api::exec::{speech_regions, transcribe_range};
use crate::api::verbose::{self, Chunk};
use crate::audio::{AudioError, decode_to_pcm_16k, samples_to_sec};
use crate::chunk::chunk_ranges;
use crate::chunk::params::{VadMode, VadOverrides, VadParameters, truncate_for_error};
use crate::config::toggle;
use crate::engine::{ModelInfo, Task, TranscribeOptions};
use crate::server::AppState;

/// Hard ceiling on one decode. libav can block indefinitely on crafted input,
/// and nothing interrupts a codec once it is inside its decode loop: the
/// `AVIOInterruptCB` only aborts stream I/O, which here reads an in-memory
/// cursor and never blocks. The deadline covers a worker picking up the job and
/// the decode itself. A request that cannot finish in time gives up on its
/// result, and the thread is abandoned, since libav cannot be cancelled.
const DECODE_HARD_TIMEOUT: Duration = Duration::from_secs(120);

enum ResponseFormat {
    Json,
    VerboseJson,
    Text,
}

pub async fn transcribe(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    handle(state, multipart, Task::Transcribe).await
}

/// POST /v1/audio/translations: same request shape, translated output. The
/// target language is the model's own (English for whisper); the
/// `target_language` field picks one on families that offer a choice.
pub async fn translate(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    handle(state, multipart, Task::Translate).await
}

/// Raw multipart fields, before any validation or decoding.
struct RawParams {
    file: Option<axum::body::Bytes>,
    model: Option<String>,
    language: Option<String>,
    response_format: Option<String>,
    pnc: Option<String>,
    itn: Option<String>,
    target_language: Option<String>,
    vad_fields: Vec<(String, String)>,
}

/// Validated request, with the resolved model and output format.
struct Params {
    file: axum::body::Bytes,
    model: Option<String>,
    language: Option<String>,
    format: ResponseFormat,
    pnc: Option<bool>,
    itn: Option<bool>,
    target_language: Option<String>,
    model_info: Option<ModelInfo>,
    vad_mode: VadMode,
    vad_parameters: VadParameters,
}

async fn handle(state: AppState, multipart: Multipart, task: Task) -> Result<Response, ApiError> {
    let raw = collect_params(multipart, state.cfg.max_upload_mb).await?;
    let params = validate_params(raw, task, &state)?;
    let pcm = decode_upload(&state, params.file).await?;
    let language = params
        .language
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .or_else(|| state.cfg.language.clone());
    // Request wins over the server-wide default; neither set leaves the model
    // family's own behavior untouched.
    let options = Arc::new(TranscribeOptions {
        model: params.model.clone(),
        task,
        language: language.clone(),
        target_language: params.target_language.clone(),
        pnc: params.pnc.or(state.cfg.pnc),
        itn: params.itn.or(state.cfg.itn),
    });
    let chunks = transcribe_chunks(
        &state,
        &pcm,
        Arc::clone(&options),
        params.model_info.as_ref(),
        params.vad_mode,
        params.vad_parameters,
    )
    .await?;
    Ok(render(
        &chunks,
        task,
        params.format,
        language,
        options.target_language.clone(),
        params.model_info.as_ref(),
        samples_to_sec(pcm.len()),
    ))
}

/// Drain every multipart field before validating anything. Returning early
/// from inside the loop drops the Multipart while the client is still
/// streaming the file, and the peer sees a reset connection instead of the
/// error JSON -- and field order is the client's choice, so a bad toggle can
/// arrive before a 256 MB upload.
async fn collect_params(mut multipart: Multipart, limit_mb: usize) -> Result<RawParams, ApiError> {
    let mut raw = RawParams {
        file: None,
        model: None,
        language: None,
        response_format: None,
        pnc: None,
        itn: None,
        target_language: None,
        vad_fields: Vec::new(),
    };
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| multipart_error(e, limit_mb))?
    {
        match field.name().unwrap_or("") {
            "file" => {
                raw.file = Some(
                    field
                        .bytes()
                        .await
                        .map_err(|e| multipart_error(e, limit_mb))?,
                );
            }
            "model" => raw.model = Some(text_field(field, limit_mb).await?),
            "language" => raw.language = Some(text_field(field, limit_mb).await?),
            "response_format" => raw.response_format = Some(text_field(field, limit_mb).await?),
            "target_language" => raw.target_language = Some(text_field(field, limit_mb).await?),
            "pnc" => raw.pnc = Some(text_field(field, limit_mb).await?),
            "itn" => raw.itn = Some(text_field(field, limit_mb).await?),
            name if name == "vad" || name.starts_with("vad[") => {
                raw.vad_fields
                    .push((name.to_string(), text_field(field, limit_mb).await?));
            }
            _ => {} // ignore unknown fields (temperature, prompt, ...)
        }
    }
    Ok(raw)
}

fn resolve_vad(raw: &RawParams, state: &AppState) -> Result<(VadMode, VadParameters), ApiError> {
    if !state.cfg.vad_overrides && !raw.vad_fields.is_empty() {
        return Err(ApiError::bad_request("VAD request overrides are disabled"));
    }

    let mut overrides = VadOverrides::default();
    let mut mode: Option<VadMode> = None;
    let mut has_parameter_overrides = false;

    for (name, value) in &raw.vad_fields {
        if name == "vad" {
            mode = Some(
                VadMode::parse(value)
                    .map_err(|e| ApiError::bad_request(format!("invalid vad field: {e}")))?,
            );
            continue;
        }
        let key = name
            .strip_prefix("vad[")
            .and_then(|name| name.strip_suffix(']'))
            .ok_or_else(|| {
                ApiError::bad_request(format!("invalid vad field: {}", truncate_for_error(name)))
            })?;
        if key == "mode" {
            mode = Some(
                VadMode::parse(value)
                    .map_err(|e| ApiError::bad_request(format!("invalid vad mode: {e}")))?,
            );
        } else {
            overrides
                .parse_field(key, value)
                .map_err(|e| ApiError::bad_request(format!("invalid vad parameter: {e}")))?;
            has_parameter_overrides = true;
        }
    }

    let resolved_mode = mode.unwrap_or(if state.engine.has_vad() {
        VadMode::Silero
    } else {
        VadMode::Energy
    });
    if has_parameter_overrides && resolved_mode != VadMode::Silero {
        return Err(ApiError::bad_request(
            "vad parameter overrides require Silero mode",
        ));
    }
    if has_parameter_overrides && !state.engine.has_vad() {
        return Err(ApiError::bad_request(
            "vad parameter overrides require a loaded VAD model",
        ));
    }
    if resolved_mode == VadMode::Silero && !state.engine.has_vad() {
        return Err(ApiError::bad_request(
            "Silero VAD is requested but no VAD model is loaded",
        ));
    }
    let defaults = state
        .cfg
        .vad_parameters()
        .map_err(|e| ApiError::internal(format!("invalid Silero VAD configuration: {e}")))?;
    let resolved = overrides
        .apply(defaults)
        .map_err(|e| ApiError::bad_request(format!("invalid vad parameter: {e}")))?;
    if overrides
        .threshold
        .is_some_and(|threshold| threshold < state.cfg.silero_min_override_threshold)
    {
        return Err(ApiError::bad_request(format!(
            "threshold override must be at least {}",
            state.cfg.silero_min_override_threshold
        )));
    }
    Ok((resolved_mode, resolved))
}

fn validate_params(mut raw: RawParams, task: Task, state: &AppState) -> Result<Params, ApiError> {
    let (vad_mode, vad_parameters) = resolve_vad(&raw, state)?;
    let pnc = parse_toggle_field("pnc", raw.pnc)?;
    let itn = parse_toggle_field("itn", raw.itn)?;
    let format = match raw.response_format.as_deref() {
        None | Some("json") => ResponseFormat::Json,
        Some("verbose_json") => ResponseFormat::VerboseJson,
        Some("text") => ResponseFormat::Text,
        Some(other) => {
            return Err(ApiError::bad_request(format!(
                "unsupported response_format: {other} (expected json, verbose_json or text)"
            )));
        }
    };
    let file = raw
        .file
        .take()
        .ok_or_else(|| ApiError::bad_request("missing required field: file"))?;
    // The model this request will run on, resolved once: it answers whether a
    // translation is possible at all and what language the answer will be in.
    let model_info = state.engine.resolve_model(raw.model.as_deref());
    let target_language = resolve_target_language(
        task,
        raw.model.as_deref(),
        model_info.as_ref(),
        raw.target_language,
    )?;
    Ok(Params {
        file,
        model: raw.model,
        language: raw.language,
        format,
        pnc,
        itn,
        target_language,
        model_info,
        vad_mode,
        vad_parameters,
    })
}

fn resolve_target_language(
    task: Task,
    requested_model: Option<&str>,
    model_info: Option<&ModelInfo>,
    target_language: Option<String>,
) -> Result<Option<String>, ApiError> {
    match task {
        Task::Transcribe => Ok(None),
        Task::Translate => {
            reject_impossible_translation(requested_model, model_info, target_language.as_deref())?;
            // Normalized once, here: the check above accepts " EN " for a
            // model listing "en", and everything downstream -- the engine's
            // own check, the library, the language the response reports --
            // has to see the same spelling that was accepted.
            Ok(target_language.map(|target| match model_info {
                Some(info) => info.canonical_translate_target(&target).to_string(),
                None => target.trim().to_string(),
            }))
        }
    }
}

/// Decoding (libav) is CPU/IO-bound: keep it off the async runtime threads.
/// A `decode_threads` permit is moved into the blocking closure and released
/// only when the thread really returns. That caps stranded decode threads at
/// the pool capacity (which has headroom over the request bound); an exhausted
/// pool answers 503 instead of piling onto the shared blocking pool.
async fn decode_upload(state: &AppState, file: axum::body::Bytes) -> Result<Vec<f32>, ApiError> {
    let thread_permit = state
        .decode_threads
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::busy())?;
    match bounded_blocking(DECODE_HARD_TIMEOUT, move || {
        // Released only when the thread really returns, even after this
        // request has stopped waiting for it.
        let _thread_permit = thread_permit;
        decode_to_pcm_16k(&file)
    })
    .await
    {
        Some(Ok(Ok(pcm))) => Ok(pcm),
        Some(Ok(Err(e))) => Err(match e {
            AudioError::Unavailable => ApiError::internal(e.to_string()),
            AudioError::Decode(detail) => {
                // libav messages can carry decoder details; keep them in the log.
                tracing::debug!(%detail, "audio decode failed");
                ApiError::bad_request("unsupported or corrupt audio")
            }
        }),
        Some(Err(join)) => Err(ApiError::internal(format!("decode task failed: {join}"))),
        None => Err(ApiError::internal("audio decode timed out")),
    }
}

/// Run `work` on the blocking pool, giving up after `timeout` once it starts.
/// `None` means the deadline passed. The abandoned thread keeps running and
/// keeps whatever permit its closure holds.
async fn bounded_blocking<T, F>(
    timeout: Duration,
    work: F,
) -> Option<Result<T, tokio::task::JoinError>>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let mut task = tokio::task::spawn_blocking(move || {
        let _ = started_tx.send(Instant::now());
        work()
    });
    // The deadline starts when the closure actually runs: a decode waiting for
    // a blocking thread must not spend its budget waiting.
    let started = match tokio::time::timeout(timeout, started_rx).await {
        Ok(Ok(started)) => started,
        // The task was dropped before it ran (shutdown); surface the join error.
        Ok(Err(_)) => return Some(task.await),
        // Never got a thread within the whole deadline.
        Err(_) => {
            tracing::error!(
                ?timeout,
                "audio decode never started within its deadline; abandoning it"
            );
            return None;
        }
    };
    let remaining = timeout.saturating_sub(started.elapsed());
    match tokio::time::timeout(remaining, &mut task).await {
        Ok(joined) => Some(joined),
        Err(_) => {
            tracing::error!(
                ?timeout,
                "audio decode exceeded its deadline; abandoning the thread"
            );
            None
        }
    }
}

pub(super) async fn transcribe_chunks(
    state: &AppState,
    pcm: &[f32],
    options: Arc<TranscribeOptions>,
    model_info: Option<&ModelInfo>,
    vad_mode: VadMode,
    vad_parameters: VadParameters,
) -> Result<Vec<Chunk>, ApiError> {
    let max_sec = state.chunk_max_sec_for_model(model_info);
    // Shared so per-chunk blocking tasks borrow ranges without copying PCM.
    let pcm = Arc::new(pcm.to_vec());
    let mut chunks: Vec<Chunk> = Vec::new();
    for region in speech_regions(state, Arc::clone(&pcm), max_sec, vad_mode, vad_parameters).await?
    {
        for range in chunk_ranges(&pcm[region.clone()], max_sec, state.cfg.vad_threshold) {
            let range = region.start + range.start..region.start + range.end;
            let span = samples_to_sec(range.start)..samples_to_sec(range.end);
            let transcript =
                transcribe_range(state, Arc::clone(&pcm), range, Arc::clone(&options), false)
                    .await?;
            chunks.push(Chunk { span, transcript });
        }
    }
    Ok(chunks)
}

fn render(
    chunks: &[Chunk],
    task: Task,
    format: ResponseFormat,
    language: Option<String>,
    target_language: Option<String>,
    model_info: Option<&ModelInfo>,
    duration: f32,
) -> Response {
    match format {
        ResponseFormat::Json => {
            axum::Json(json!({ "text": verbose::joined_text(chunks) })).into_response()
        }
        ResponseFormat::VerboseJson => {
            let reported = match task {
                Task::Transcribe => language,
                // The text is in the target language, so saying the source
                // language here would label English output as Russian.
                Task::Translate => target_language.or_else(|| single_translate_target(model_info)),
            };
            axum::Json(verbose::body(chunks, task, duration, reported.as_deref())).into_response()
        }
        ResponseFormat::Text => verbose::joined_text(chunks).into_response(),
    }
}

/// Refuse a translation the model cannot produce, before anything expensive
/// happens. The rule itself lives on [`ModelInfo`], which is also what the
/// engine asks right before the run.
fn reject_impossible_translation(
    requested: Option<&str>,
    model: Option<&ModelInfo>,
    target: Option<&str>,
) -> Result<(), ApiError> {
    let Some(model) = model else {
        return Ok(()); // No model loaded: the engine reports that, not this.
    };
    // An unknown alias runs on the default model, so the message names the one
    // that was actually consulted; saying only "model 'x' cannot translate"
    // about a model the client never asked for reads as a different bug.
    let named = match requested {
        Some(alias) if alias != model.id => format!("model '{alias}' resolves to '{}'", model.id),
        _ => format!("model '{}'", model.id),
    };
    match model.translation_refusal(&named, target) {
        Some(refusal) => Err(ApiError::bad_request(refusal)),
        None => Ok(()),
    }
}

/// The language a translation will come out in when the caller named none:
/// knowable only when the model advertises exactly one target.
fn single_translate_target(model: Option<&ModelInfo>) -> Option<String> {
    match model?.translate_target_languages.as_slice() {
        [only] => Some(only.clone()),
        _ => None,
    }
}

/// A boolean request field, spelled exactly like its `--pnc`/`--itn` flag.
fn parse_toggle_field(name: &str, value: Option<String>) -> Result<Option<bool>, ApiError> {
    value
        .map(|text| {
            toggle(&text).map_err(|_| {
                // The value is echoed truncated: a field is only bounded by
                // --max-upload-mb, and a 200 MB error body would defeat the
                // limit that exists to bound memory.
                let mut shown: String = text.chars().take(32).collect();
                if shown.len() < text.len() {
                    shown.push_str("...");
                }
                ApiError::bad_request(format!("{name}: expected on or off, got: {shown}"))
            })
        })
        .transpose()
}

async fn text_field(
    field: axum::extract::multipart::Field<'_>,
    limit_mb: usize,
) -> Result<String, ApiError> {
    field.text().await.map_err(|e| multipart_error(e, limit_mb))
}

/// Body-over-limit surfaces while reading multipart; keep our error shape.
fn multipart_error(err: MultipartError, limit_mb: usize) -> ApiError {
    match err.status() {
        StatusCode::PAYLOAD_TOO_LARGE => ApiError::too_large(limit_mb),
        StatusCode::REQUEST_TIMEOUT => ApiError::timeout("request body timed out"),
        _ => ApiError::bad_request(format!("invalid multipart body: {}", err.body_text())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::fake::FakeEngine;
    use clap::Parser;

    /// A decode that never returns is abandoned after the deadline, while its
    /// thread retains the permit that bounds how many can be stranded.
    #[tokio::test]
    async fn a_stuck_decode_is_abandoned_and_keeps_its_thread_permit() {
        let threads = Arc::new(tokio::sync::Semaphore::new(1));
        let thread_permit = threads.clone().acquire_owned().await.expect("permit");
        // The closure blocks until the test releases it, so only the deadline
        // can end the wait.
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let result = bounded_blocking(Duration::from_millis(50), move || {
            let _thread_permit = thread_permit;
            let _ = release_rx.recv();
        })
        .await;
        assert!(result.is_none(), "the deadline did not fire");
        assert!(
            threads.clone().try_acquire_owned().is_err(),
            "the stranded thread must keep its thread permit"
        );
        drop(release_tx);
        let reclaimed =
            tokio::time::timeout(Duration::from_secs(2), threads.clone().acquire_owned()).await;
        assert!(
            reclaimed.is_ok(),
            "the finished thread must release its permit"
        );
    }

    /// A decode that finishes inside its deadline releases its permit.
    #[tokio::test]
    async fn a_finished_decode_releases_its_permit() {
        let threads = Arc::new(tokio::sync::Semaphore::new(1));
        let thread_permit = threads.clone().acquire_owned().await.expect("permit");
        let result = bounded_blocking(Duration::from_secs(1), move || {
            let _thread_permit = thread_permit;
            Ok::<_, String>(7)
        })
        .await;
        assert!(matches!(result, Some(Ok(Ok(7)))));
        assert!(
            threads.clone().try_acquire_owned().is_ok(),
            "the finished thread must release its permit"
        );
    }

    /// With every decode thread stuck, a new upload answers 503 instead of
    /// piling onto the shared blocking pool.
    #[tokio::test]
    async fn an_exhausted_thread_pool_answers_busy() {
        let cfg = Arc::new(crate::config::Config::try_parse_from(["ts"]).expect("config"));
        let state = crate::server::AppState::new(Arc::new(FakeEngine), cfg);
        let held: Vec<_> = (0..state.decode_threads.available_permits())
            .map(|_| {
                state
                    .decode_threads
                    .clone()
                    .try_acquire_owned()
                    .expect("permit")
            })
            .collect();
        let err = decode_upload(&state, axum::body::Bytes::new())
            .await
            .expect_err("decode must be refused");
        assert_eq!(err.status, StatusCode::SERVICE_UNAVAILABLE);
        drop(held);
    }
}
