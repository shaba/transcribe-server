pub mod error;
pub(crate) mod exec;
pub mod health;
pub mod models;
pub mod realtime;
pub mod stream;
pub mod transcriptions;
pub(crate) mod verbose;

use axum::Router;
use axum::middleware;
use axum::routing::MethodRouter;

use crate::auth::{AuthKeys, require_api_key};

/// The v1 route table. Both the eager and the on-demand server build their
/// state-specific handlers and pass them here, so paths and the auth layer
/// are listed once.
pub fn v1_routes<S>(
    models: MethodRouter<S>,
    transcribe: MethodRouter<S>,
    translate: MethodRouter<S>,
    stream: MethodRouter<S>,
    realtime: MethodRouter<S>,
    keys: AuthKeys,
) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/v1/models", models)
        .route("/v1/audio/transcriptions", transcribe)
        .route("/v1/audio/translations", translate)
        .route("/v1/audio/stream", stream)
        .route("/v1/realtime", realtime)
        .layer(middleware::from_fn_with_state(keys, require_api_key))
}

/// Join chunk transcripts with single spaces, skipping chunks for which the
/// engine returned an empty string (so they do not produce double spaces).
pub(crate) fn join_parts<'a>(parts: impl IntoIterator<Item = &'a str>) -> String {
    parts
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::join_parts;

    #[test]
    fn joins_with_single_spaces() {
        assert_eq!(join_parts(["a", "b", "c"]), "a b c");
    }

    #[test]
    fn skips_empty_parts() {
        assert_eq!(join_parts(["a", "", "b", ""]), "a b");
    }

    #[test]
    fn all_empty_yields_empty() {
        assert_eq!(join_parts(["", ""]), "");
        assert_eq!(join_parts([]), "");
    }

    #[test]
    fn trims_surrounding_whitespace() {
        assert_eq!(join_parts([" a ", "b"]), "a  b");
        assert_eq!(join_parts([" a "]), "a");
    }
}
