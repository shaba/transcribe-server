//! Shared engine execution discipline: bounded wait for an engine slot,
//! then run the blocking transcribe call on the blocking pool.

use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::OwnedSemaphorePermit;

use crate::api::error::ApiError;
use crate::audio::samples_to_sec;
use crate::chunk::params::{VadMode, VadParameters};
use crate::chunk::{join_speech, window_samples};
use crate::engine::cancel::CancelOnDrop;
use crate::engine::{CancelFlag, EngineError, TranscribeOptions, Transcript};
use crate::server::AppState;

/// How long a request may wait for a free engine slot before 503.
const QUEUE_TIMEOUT: Duration = Duration::from_secs(60);

async fn engine_slot(state: &AppState) -> Result<OwnedSemaphorePermit, ApiError> {
    tokio::time::timeout(QUEUE_TIMEOUT, Arc::clone(&state.sem).acquire_owned())
        .await
        .map_err(|_| ApiError::busy())?
        .map_err(|e| ApiError::internal(format!("semaphore closed: {e}")))
}

/// The parts of `pcm` worth transcribing: all of it without a VAD model, else
/// the regions that contain speech, so silence and noise never reach the
/// model. Waits for an engine slot like any other engine call, and is
/// cancelled when the caller goes away.
///
/// `max_sec` is the chunk length, which bounds the number of regions.
pub(crate) async fn speech_regions(
    state: &AppState,
    pcm: Arc<Vec<f32>>,
    max_sec: f32,
    mode: VadMode,
    parameters: VadParameters,
) -> Result<Vec<Range<usize>>, ApiError> {
    let len = pcm.len();
    if len == 0 || mode == VadMode::Energy || !state.engine.has_vad() {
        return Ok(std::iter::once(0..len).collect());
    }
    let permit = engine_slot(state).await?;
    let engine = Arc::clone(&state.engine);
    let cancel = CancelFlag::new();
    let guard = CancelOnDrop::new(cancel.clone());
    let segments = tokio::task::spawn_blocking(move || {
        let segments = engine.speech_ranges(&pcm, parameters, &cancel);
        drop(permit);
        segments
    })
    .await
    .map_err(|e| ApiError::internal(format!("speech detection task failed: {e}")))?
    .map_err(engine_error)?;
    guard.disarm();
    // At most two regions per chunk the plain path would have made.
    let chunks = len.div_ceil(window_samples(max_sec));
    Ok(join_speech(segments, 2 * chunks))
}

/// Transcribe pcm[range]: acquire a semaphore permit (bounded wait),
/// then call the engine via spawn_blocking. pcm and the options are shared so
/// callers can transcribe several ranges without copying samples or rebuilding
/// the same request options per chunk.
///
/// The engine times its rows from the start of the slice it was handed, so
/// this is where `range.start` is added back: the returned transcript is
/// timed relative to the start of `pcm`, whatever sub-range was transcribed.
/// Applying the offset here rather than in the callers keeps it applied
/// exactly once, on every path.
pub(crate) async fn transcribe_range(
    state: &AppState,
    pcm: Arc<Vec<f32>>,
    range: Range<usize>,
    options: Arc<TranscribeOptions>,
    allow_partial: bool,
) -> Result<Transcript, ApiError> {
    let offset = samples_to_sec(range.start);
    // Owned, and moved into the blocking task below: a permit tied to this
    // future would be released the moment a client hangs up, while the run it
    // paid for is still winding down (and on a family that ignores the abort
    // callback, still running to the end). The next request would then walk
    // past --parallel and its bounded wait straight into the model's own lock.
    let permit = engine_slot(state).await?;
    let engine = Arc::clone(&state.engine);
    // A blocking task runs to completion whatever the runtime does with the
    // future waiting on it, so a client that hangs up mid-request would keep a
    // core and the engine slot busy transcribing an answer nobody will read.
    // The guard turns dropping this future into a cancel the engine can act on.
    let cancel = CancelFlag::new();
    let guard = CancelOnDrop::new(cancel.clone());
    let result = tokio::task::spawn_blocking(move || {
        let result = engine.transcribe(&pcm[range], &options, &cancel);
        drop(permit);
        result
    })
    .await
    .map_err(|e| ApiError::internal(format!("transcription task failed: {e}")))?;
    let mut transcript = match result {
        Ok(transcript) => transcript,
        Err(EngineError::Incomplete { message, partial }) if allow_partial => {
            let Some(partial) = partial else {
                return Err(engine_error(EngineError::Incomplete {
                    message,
                    partial: None,
                }));
            };
            tracing::warn!(
                %message,
                chars = partial.text.chars().count(),
                "delivering the incomplete transcript as final"
            );
            *partial
        }
        Err(error) => return Err(engine_error(error)),
    };
    guard.disarm();
    transcript.shift(offset);
    Ok(transcript)
}

fn engine_error(err: EngineError) -> ApiError {
    match err {
        EngineError::Unsupported(_) => ApiError::bad_request(err.to_string()),
        // Only reachable when the caller is already gone, so this response is
        // built for the log and never delivered; 499 is the status the rest of
        // the world uses for it.
        EngineError::Cancelled => ApiError::cancelled(),
        EngineError::Busy(_) => ApiError::busy(),
        EngineError::Incomplete { message, partial } => {
            tracing::warn!(
                %message,
                partial_chars = partial.as_ref().map_or(0, |t| t.text.chars().count()),
                "incomplete transcription"
            );
            ApiError::internal("transcription incomplete")
        }
        // Native errors can carry model paths and library text; keep the detail
        // in the log and give the client a stable message.
        EngineError::Failed(detail) => {
            tracing::error!(%detail, "transcription failed");
            ApiError::internal("transcription failed")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;

    #[test]
    fn engine_errors_map_to_the_http_status_they_mean() {
        let busy = engine_error(EngineError::Busy("stream active".to_string()));
        assert_eq!(busy.status, StatusCode::SERVICE_UNAVAILABLE);
        let unsupported = engine_error(EngineError::Unsupported("no translation".to_string()));
        assert_eq!(unsupported.status, StatusCode::BAD_REQUEST);
    }
}
