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

use axum::extract::multipart::MultipartError;
use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use crate::api::error::ApiError;
use crate::api::exec::transcribe_range;
use crate::api::verbose::{self, Chunk};
use crate::audio::{AudioError, decode_to_pcm_16k, samples_to_sec};
use crate::chunk::chunk_ranges;
use crate::config::toggle;
use crate::engine::{ModelInfo, Task, TranscribeOptions};
use crate::server::AppState;

/// How long an upload may wait for a decode permit before 503.
const DECODE_QUEUE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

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
            _ => {} // ignore unknown fields (temperature, prompt, ...)
        }
    }
    Ok(raw)
}

fn validate_params(raw: RawParams, task: Task, state: &AppState) -> Result<Params, ApiError> {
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

/// Decoding (tempfile + libav) is CPU/IO-bound: keep it off the async runtime
/// threads. The permit bounds concurrent tempfiles and buffered decoded audio;
/// the engine permit is taken only after this.
async fn decode_upload(state: &AppState, file: axum::body::Bytes) -> Result<Vec<f32>, ApiError> {
    let decode_permit = tokio::time::timeout(
        DECODE_QUEUE_TIMEOUT,
        state.decode_sem.clone().acquire_owned(),
    )
    .await
    .map_err(|_| ApiError::busy())?
    .map_err(|_| ApiError::internal("decode queue closed"))?;
    tokio::task::spawn_blocking(move || {
        let _permit = decode_permit;
        decode_to_pcm_16k(&file)
    })
    .await
    .map_err(|e| ApiError::internal(format!("decode task failed: {e}")))?
    .map_err(|e| match e {
        AudioError::Unavailable => ApiError::internal(e.to_string()),
        AudioError::Decode(detail) => {
            // libav messages can carry tempfile paths; keep them in the log.
            tracing::debug!(%detail, "audio decode failed");
            ApiError::bad_request("unsupported or corrupt audio")
        }
    })
}

async fn transcribe_chunks(
    state: &AppState,
    pcm: &[f32],
    options: Arc<TranscribeOptions>,
    model_info: Option<&ModelInfo>,
) -> Result<Vec<Chunk>, ApiError> {
    let ranges = chunk_ranges(
        pcm,
        state.chunk_max_sec_for_model(model_info),
        state.cfg.vad_threshold,
    );
    // Shared so per-chunk blocking tasks borrow ranges without copying PCM.
    let pcm = Arc::new(pcm.to_vec());
    let mut chunks: Vec<Chunk> = Vec::with_capacity(ranges.len());
    for range in ranges {
        let span = samples_to_sec(range.start)..samples_to_sec(range.end);
        let transcript =
            transcribe_range(state, Arc::clone(&pcm), range, Arc::clone(&options), false).await?;
        chunks.push(Chunk { span, transcript });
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
