use std::{
    pin::Pin,
    task::{Context, Poll},
};

use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode, Uri, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures::{Stream, stream::BoxStream};
use serde_json::{Value, json};

use crate::manager::{AcquireError, Lease, Manager};

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone)]
struct AppState {
    manager: Manager,
    upstream: reqwest::Client,
}

pub(crate) fn router(manager: Manager, upstream: reqwest::Client) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(proxy))
        .route("/v1/completions", post(proxy))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(AppState { manager, upstream })
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

async fn list_models(State(state): State<AppState>) -> Json<Value> {
    let data: Vec<Value> = state
        .manager
        .config()
        .models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "created": 0,
                "owned_by": "model-service",
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

async fn proxy(
    State(state): State<AppState>,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let request: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid_request(format!("request body is not valid JSON: {e}")))?;
    let model = request
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid_request("missing string field `model`".into()))?;
    let idx = state.manager.model_index(model).ok_or_else(|| ApiError {
        status: StatusCode::NOT_FOUND,
        kind: "invalid_request_error",
        code: "model_not_found",
        message: format!("model {model:?} does not exist"),
    })?;
    let lease = state.manager.acquire(idx).await.map_err(|e| {
        let code = match e {
            AcquireError::ShuttingDown => "engine_unavailable",
            AcquireError::LoadFailed(_) | AcquireError::Timeout(_) => "model_load_failed",
        };
        ApiError::unavailable(code, format!("model {model:?}: {e}"))
    })?;

    let url = format!("http://127.0.0.1:{}{}", lease.port, uri.path());
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or(HeaderValue::from_static("application/json"));
    let mut upstream = state
        .upstream
        .post(url)
        .header(header::CONTENT_TYPE, content_type);
    if let Some(accept) = headers.get(header::ACCEPT) {
        upstream = upstream.header(header::ACCEPT, accept);
    }
    let resp = upstream.body(body).send().await.map_err(|e| {
        ApiError::unavailable(
            "engine_unavailable",
            format!("model {model:?}: engine request failed: {e}"),
        )
    })?;

    let mut builder = Response::builder().status(resp.status());
    for (name, value) in resp.headers() {
        if !is_hop_by_hop(name) {
            builder = builder.header(name, value);
        }
    }
    let body = Body::from_stream(LeasedStream {
        inner: Box::pin(resp.bytes_stream()),
        _lease: lease,
    });
    builder.body(body).map_err(|e| ApiError {
        status: StatusCode::BAD_GATEWAY,
        kind: "server_error",
        code: "engine_unavailable",
        message: format!("invalid engine response: {e}"),
    })
}

fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "content-length"
    )
}

/// Holds the model lease for exactly as long as the response body is alive.
struct LeasedStream {
    inner: BoxStream<'static, reqwest::Result<Bytes>>,
    _lease: Lease,
}

impl Stream for LeasedStream {
    type Item = reqwest::Result<Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

struct ApiError {
    status: StatusCode,
    kind: &'static str,
    code: &'static str,
    message: String,
}

impl ApiError {
    fn invalid_request(message: String) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            code: "invalid_request",
            message,
        }
    }

    fn unavailable(code: &'static str, message: String) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            kind: "server_error",
            code,
            message,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "error": { "message": self.message, "type": self.kind, "code": self.code }
        });
        (self.status, Json(body)).into_response()
    }
}
