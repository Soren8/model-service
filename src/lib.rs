mod api;
mod config;
mod manager;

use std::time::Duration;

pub use config::{Config, ConfigError, EngineConfig, GpuConfig, ModelConfig, ServerConfig};

const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Stops the engines started by the service built alongside it.
#[derive(Clone)]
pub struct ServiceHandle {
    manager: manager::Manager,
}

impl ServiceHandle {
    /// Rejects new requests and stops every engine, waiting for in-progress loads to finish.
    pub async fn shutdown(&self) {
        self.manager.shutdown().await;
    }
}

/// Builds the HTTP router and its lifecycle handle. Must be called within a Tokio runtime.
pub fn build(config: Config) -> (axum::Router, ServiceHandle) {
    // No overall timeout: generations can run for a long time. Engines only ever listen on
    // loopback, so system proxies are bypassed; idle pooling is off because an engine can be
    // restarted on the same port.
    let http = reqwest::Client::builder()
        .connect_timeout(UPSTREAM_CONNECT_TIMEOUT)
        .no_proxy()
        .pool_max_idle_per_host(0)
        .build()
        .expect("reqwest client configuration is static");
    let manager = manager::Manager::new(config, http.clone());
    (
        api::router(manager.clone(), http),
        ServiceHandle { manager },
    )
}
