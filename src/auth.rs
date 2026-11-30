//! Optional Bearer API-key auth middleware (llama.cpp style).

use std::collections::HashSet;
use std::sync::Arc;

use sha2::{Digest, Sha256};

/// Shared set of accepted API keys. An empty set disables auth entirely.
///
/// Keys are stored as SHA-256 digests, so the lookup does not compare the
/// secret bytes and a timing probe cannot learn a key prefix.
#[derive(Clone)]
pub struct AuthKeys {
    hashes: Arc<HashSet<[u8; 32]>>,
}

/// Overwrite a secret before its allocation is released. `String::clear` only
/// sets the length, leaving the bytes in freed heap memory; the on-demand
/// supervisor forks after reading keys, and a fork copies the whole heap.
pub fn wipe_secret(secret: &mut String) {
    // SAFETY: zero is a valid UTF-8 byte (U+0000), and the string is cleared
    // right after, so no invalid UTF-8 is ever observed.
    unsafe { secret.as_bytes_mut().fill(0) };
    secret.clear();
}

impl AuthKeys {
    pub fn new(keys: impl IntoIterator<Item = String>) -> Self {
        let hashes = keys
            .into_iter()
            .map(|mut key| {
                let digest = Sha256::digest(key.as_bytes());
                wipe_secret(&mut key);
                let mut hash = [0u8; 32];
                hash.copy_from_slice(&digest);
                hash
            })
            .collect();
        Self {
            hashes: Arc::new(hashes),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }

    fn accepts(&self, key: &str) -> bool {
        let digest = Sha256::digest(key.as_bytes());
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&digest);
        self.hashes.contains(&hash)
    }
}

pub async fn require_api_key(
    axum::extract::State(keys): axum::extract::State<AuthKeys>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Result<axum::response::Response, crate::api::error::ApiError> {
    if keys.is_empty() {
        return Ok(next.run(req).await);
    }
    let authorized = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .is_some_and(|key| keys.accepts(key));
    if authorized {
        Ok(next.run(req).await)
    } else {
        Err(crate::api::error::ApiError::unauthorized())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use axum::middleware;
    use axum::routing::get;
    use tower::ServiceExt;

    fn app(keys: &[&str]) -> Router {
        let keys = AuthKeys::new(keys.iter().map(|k| k.to_string()));
        Router::new()
            .route("/ping", get(|| async { "pong" }))
            .layer(middleware::from_fn_with_state(keys, require_api_key))
    }

    async fn send(app: Router, auth: Option<&str>) -> axum::response::Response {
        let mut builder = Request::builder().uri("/ping");
        if let Some(value) = auth {
            builder = builder.header("authorization", value);
        }
        app.oneshot(builder.body(Body::empty()).unwrap())
            .await
            .unwrap()
    }

    async fn body_string(resp: axum::response::Response) -> String {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("read body");
        String::from_utf8(bytes.to_vec()).expect("utf8 body")
    }

    #[tokio::test]
    async fn empty_key_set_allows_all_requests() {
        let resp = send(app(&[]), None).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_string(resp).await, "pong");
    }

    #[tokio::test]
    async fn missing_header_yields_401_openai_error_json() {
        let resp = send(app(&["k1"]), None).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let json: serde_json::Value =
            serde_json::from_str(&body_string(resp).await).expect("JSON body");
        assert_eq!(json["error"]["message"], "invalid or missing API key");
        assert_eq!(json["error"]["type"], "authentication_error");
    }

    #[tokio::test]
    async fn wrong_key_yields_401() {
        let resp = send(app(&["k1"]), Some("Bearer nope")).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn correct_bearer_key_passes() {
        let resp = send(app(&["k1", "k2"]), Some("Bearer k1")).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_string(resp).await, "pong");
    }

    #[test]
    fn wipe_secret_zeroes_the_bytes_before_clearing() {
        let mut key = String::from("secret");
        let ptr = key.as_ptr();
        wipe_secret(&mut key);
        assert!(key.is_empty());
        // The buffer is still allocated until the String drops; the bytes used
        // to hold the key must already be zero.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, 6) };
        assert_eq!(bytes, &[0u8; 6]);
    }

    #[tokio::test]
    async fn lowercase_bearer_scheme_is_rejected() {
        let resp = send(app(&["k1"]), Some("bearer k1")).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }
}
