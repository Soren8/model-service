use std::{future::IntoFuture, path::PathBuf};

use anyhow::{Context, bail};
use model_service::Config;
use tokio::signal::unix::{SignalKind, signal};
use tracing::info;
use tracing_subscriber::EnvFilter;

const DEFAULT_CONFIG_PATH: &str = "/etc/model-service/config.toml";

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let path = config_path()?;
    let config =
        Config::load(&path).with_context(|| format!("loading config {}", path.display()))?;
    let listen = config.server.listen;
    let (app, handle) = model_service::build(config);
    let listener = tokio::net::TcpListener::bind(listen)
        .await
        .with_context(|| format!("binding {listen}"))?;
    info!(%listen, config = %path.display(), "listening");

    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let mut server = tokio::spawn(
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stop_rx.await;
            })
            .into_future(),
    );
    tokio::select! {
        result = &mut server => {
            handle.shutdown().await;
            result.context("server task failed")?.context("server failed")?;
            bail!("server stopped unexpectedly");
        }
        result = shutdown_signal() => result?,
    }
    info!("shutting down");
    let _ = stop_tx.send(());
    handle.shutdown().await;
    server
        .await
        .context("server task failed")?
        .context("server failed")?;
    Ok(())
}

fn config_path() -> anyhow::Result<PathBuf> {
    let mut args = std::env::args().skip(1);
    let mut path = None;
    while let Some(arg) = args.next() {
        if arg == "--config" {
            path = Some(args.next().context("--config requires a path")?);
        } else if let Some(value) = arg.strip_prefix("--config=") {
            path = Some(value.to_string());
        } else {
            bail!("unknown argument {arg:?}; usage: model-service [--config <path>]");
        }
    }
    Ok(path
        .or_else(|| std::env::var("MODEL_SERVICE_CONFIG").ok())
        .unwrap_or_else(|| DEFAULT_CONFIG_PATH.to_string())
        .into())
}

async fn shutdown_signal() -> anyhow::Result<()> {
    let mut term = signal(SignalKind::terminate()).context("installing SIGTERM handler")?;
    let mut int = signal(SignalKind::interrupt()).context("installing SIGINT handler")?;
    tokio::select! {
        _ = term.recv() => {}
        _ = int.recv() => {}
    }
    Ok(())
}
