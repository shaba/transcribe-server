use axum::Json;
use axum::extract::State;
use serde_json::{Value, json};

use crate::server::AppState;

/// GET /health -> {"status":"ok"} by default.
///
/// Backend and model ids are only included with `--health-details`: the
/// endpoint is unauthenticated, so the default response says nothing about what
/// is loaded.
pub async fn health(State(state): State<AppState>) -> Json<Value> {
    if !state.cfg.health_details {
        return Json(json!({"status": "ok"}));
    }
    Json(json!({
        "status": "ok",
        "backend": state.engine.backend(),
        "models": state.engine.models().iter().map(|m| &m.id).collect::<Vec<_>>(),
    }))
}
