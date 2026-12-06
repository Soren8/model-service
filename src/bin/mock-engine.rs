use std::{convert::Infallible, path::PathBuf, process::ExitCode, sync::Arc, time::Duration};

use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::State,
    http::header,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use tokio::signal::unix::{SignalKind, signal};

struct Args {
    host: String,
    port: u16,
    name: String,
    startup_delay_ms: u64,
    fail_start: bool,
    chunk_delay_ms: u64,
    chunks: usize,
    pid_file: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut host = None;
    let mut port = None;
    let mut args = Args {
        host: String::new(),
        port: 0,
        name: "mock".into(),
        startup_delay_ms: 0,
        fail_start: false,
        chunk_delay_ms: 0,
        chunks: 3,
        pid_file: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "--fail-start" {
            args.fail_start = true;
            continue;
        }
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} requires a value"))?;
        let number = |v: &str| v.parse::<u64>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            "--host" => host = Some(value),
            "--port" => port = Some(value.parse::<u16>().map_err(|e| format!("{flag}: {e}"))?),
            "--name" => args.name = value,
            "--startup-delay-ms" => args.startup_delay_ms = number(&value)?,
            "--chunk-delay-ms" => args.chunk_delay_ms = number(&value)?,
            "--chunks" => args.chunks = number(&value)? as usize,
            "--pid-file" => args.pid_file = Some(value.into()),
            _ => return Err(format!("unknown argument {flag:?}")),
        }
    }
    args.host = host.ok_or("--host is required")?;
    args.port = port.ok_or("--port is required")?;
    Ok(args)
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("mock-engine: {e}");
            return ExitCode::from(2);
        }
    };
    if args.fail_start {
        eprintln!("mock-engine: failing on purpose");
        return ExitCode::FAILURE;
    }
    let mut term = signal(SignalKind::terminate()).expect("install SIGTERM handler");
    tokio::time::sleep(Duration::from_millis(args.startup_delay_ms)).await;
    let listener = match tokio::net::TcpListener::bind((args.host.as_str(), args.port)).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("mock-engine: bind {}:{}: {e}", args.host, args.port);
            return ExitCode::FAILURE;
        }
    };
    if let Some(path) = &args.pid_file
        && let Err(e) = std::fs::write(path, format!("{}\n", std::process::id()))
    {
        eprintln!("mock-engine: writing {}: {e}", path.display());
        return ExitCode::FAILURE;
    }
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/chat/completions", post(completions))
        .route("/v1/completions", post(completions))
        .with_state(Arc::new(args));
    tokio::select! {
        result = axum::serve(listener, app) => {
            if let Err(e) = result {
                eprintln!("mock-engine: {e}");
                return ExitCode::FAILURE;
            }
        }
        _ = term.recv() => {}
    }
    ExitCode::SUCCESS
}

async fn completions(State(args): State<Arc<Args>>, body: Bytes) -> Response {
    let request: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    if request.get("stream").and_then(Value::as_bool) != Some(true) {
        return Json(json!({
            "model": args.name,
            "tag": std::env::var("MOCK_ENGINE_TAG").ok(),
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": format!("hello from {}", args.name) },
            }],
        }))
        .into_response();
    }
    let stream = futures::stream::unfold(0usize, move |i| {
        let args = args.clone();
        async move {
            if i > args.chunks {
                return None;
            }
            if i > 0 && args.chunk_delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(args.chunk_delay_ms)).await;
            }
            let event = if i < args.chunks {
                let chunk = json!({
                    "choices": [{ "index": 0, "delta": { "content": format!("{}-{i}", args.name) } }],
                });
                format!("data: {chunk}\n\n")
            } else {
                "data: [DONE]\n\n".to_string()
            };
            Some((Ok::<_, Infallible>(Bytes::from(event)), i + 1))
        }
    });
    (
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        Body::from_stream(stream),
    )
        .into_response()
}
