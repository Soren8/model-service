use std::{
    path::PathBuf,
    sync::atomic::{AtomicU16, Ordering},
    time::{Duration, Instant},
};

use model_service::{Config, ServiceHandle};
use nix::{sys::signal::Signal, unistd::Pid};
use serde_json::{Value, json};
use tempfile::TempDir;

const MOCK: &str = env!("CARGO_BIN_EXE_mock-engine");
const PORTS_PER_TEST: u16 = 10;

static NEXT_RANGE: AtomicU16 = AtomicU16::new(0);

struct Model<'a> {
    id: &'a str,
    vram_mib: u64,
    args: &'a [&'a str],
    idle_unload_secs: Option<u64>,
    aliases: &'a [&'a str],
    env: &'a [(&'a str, &'a str)],
}

impl<'a> Model<'a> {
    fn new(id: &'a str, vram_mib: u64) -> Self {
        Self {
            id,
            vram_mib,
            args: &[],
            idle_unload_secs: None,
            aliases: &[],
            env: &[],
        }
    }

    fn aliases(mut self, aliases: &'a [&'a str]) -> Self {
        self.aliases = aliases;
        self
    }

    fn env(mut self, env: &'a [(&'a str, &'a str)]) -> Self {
        self.env = env;
        self
    }

    fn args(mut self, args: &'a [&'a str]) -> Self {
        self.args = args;
        self
    }

    fn idle(mut self, secs: u64) -> Self {
        self.idle_unload_secs = Some(secs);
        self
    }
}

struct Service {
    base: String,
    handle: ServiceHandle,
    server: tokio::task::JoinHandle<()>,
    dir: TempDir,
    client: reqwest::Client,
    ports: (u16, u16),
}

fn q(s: &str) -> String {
    format!("{s:?}")
}

impl Service {
    async fn start(budget: u64, models: &[Model<'_>]) -> Self {
        Self::start_with(budget, models, |_| vec![MOCK.to_string()]).await
    }

    /// `command` receives the temp dir and returns the engine argv prefix.
    async fn start_with(
        budget: u64,
        models: &[Model<'_>],
        command: impl FnOnce(&std::path::Path) -> Vec<String>,
    ) -> Self {
        let dir = TempDir::new().unwrap();
        let lo = 21000 + NEXT_RANGE.fetch_add(1, Ordering::SeqCst) * PORTS_PER_TEST;
        let hi = lo + PORTS_PER_TEST - 1;
        let command: Vec<String> = command(dir.path()).iter().map(|s| q(s)).collect();
        let mut toml = format!(
            "[server]\nlisten = \"127.0.0.1:0\"\nidle_unload_secs = 300\nload_timeout_secs = 20\n\
             stop_grace_secs = 5\nengine_port_range = [{lo}, {hi}]\n\n\
             [gpu]\nvram_budget_mib = {budget}\n\n\
             [engines.mock]\ncommand = [{}]\nenv = {{ MOCK_ENGINE_TAG = \"engine\" }}\n",
            command.join(", ")
        );
        for m in models {
            let pid_file = dir.path().join(format!("{}.pid", m.id));
            let mut args = vec![
                q("--name"),
                q(m.id),
                q("--pid-file"),
                q(pid_file.to_str().unwrap()),
            ];
            args.extend(m.args.iter().map(|a| q(a)));
            toml.push_str(&format!(
                "\n[[models]]\nid = {}\nengine = \"mock\"\nvram_mib = {}\nargs = [{}]\n",
                q(m.id),
                m.vram_mib,
                args.join(", ")
            ));
            if let Some(idle) = m.idle_unload_secs {
                toml.push_str(&format!("idle_unload_secs = {idle}\n"));
            }
            if !m.aliases.is_empty() {
                let aliases: Vec<String> = m.aliases.iter().map(|a| q(a)).collect();
                toml.push_str(&format!("aliases = [{}]\n", aliases.join(", ")));
            }
            if !m.env.is_empty() {
                let env: Vec<String> = m.env.iter().map(|(k, v)| format!("{k} = {}", q(v))).collect();
                toml.push_str(&format!("env = {{ {} }}\n", env.join(", ")));
            }
        }
        let config = Config::from_toml_str(&toml).unwrap();
        let (app, handle) = model_service::build(config);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(60))
            .build()
            .unwrap();
        Self {
            base,
            handle,
            server,
            dir,
            client,
            ports: (lo, hi),
        }
    }

    async fn post(&self, path: &str, body: Value) -> reqwest::Response {
        self.client
            .post(format!("{}{path}", self.base))
            .json(&body)
            .send()
            .await
            .unwrap()
    }

    async fn chat(&self, model: &str) -> reqwest::Response {
        self.post(
            "/v1/chat/completions",
            json!({ "model": model, "messages": [{ "role": "user", "content": "hi" }] }),
        )
        .await
    }

    async fn chat_ok(&self, model: &str) -> Value {
        let resp = self.chat(model).await;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap();
        assert_eq!(status, 200, "{body}");
        body
    }

    async fn stream(&self, model: &str) -> reqwest::Response {
        let resp = self
            .post(
                "/v1/chat/completions",
                json!({ "model": model, "stream": true, "messages": [] }),
            )
            .await;
        assert_eq!(resp.status(), 200);
        resp
    }

    fn pid_path(&self, model: &str) -> PathBuf {
        self.dir.path().join(format!("{model}.pid"))
    }

    fn pid(&self, model: &str) -> i32 {
        std::fs::read_to_string(self.pid_path(model))
            .unwrap()
            .trim()
            .parse()
            .unwrap()
    }

    async fn stop(self) {
        self.handle.shutdown().await;
        self.server.abort();
    }
}

/// A zombie counts as gone once all of its threads have exited: the leader of a
/// multi-threaded process turns `Z` while its other threads (and open sockets) linger.
fn alive(pid: i32) -> bool {
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return false;
    };
    let zombie = stat
        .rsplit_once(") ")
        .is_some_and(|(_, rest)| rest.starts_with('Z'));
    let threads = std::fs::read_dir(format!("/proc/{pid}/task")).map_or(0, |d| d.count());
    !zombie || threads > 1
}

async fn wait_until(timeout: Duration, mut cond: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    cond()
}

fn assert_error_shape(body: &Value, code: &str) {
    let error = &body["error"];
    assert!(
        error["message"].as_str().is_some_and(|m| !m.is_empty()),
        "{body}"
    );
    assert!(error["type"].is_string(), "{body}");
    assert_eq!(error["code"], code, "{body}");
}

#[tokio::test]
async fn models_are_listed_in_config_order_without_loading() {
    let svc = Service::start(
        100,
        &[
            Model::new("zeta", 10),
            Model::new("alpha", 10),
            Model::new("mid", 10),
        ],
    )
    .await;
    let body: Value = svc
        .client
        .get(format!("{}/v1/models", svc.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["object"], "list");
    let ids: Vec<&str> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["zeta", "alpha", "mid"]);
    assert_eq!(body["data"][0]["object"], "model");
    assert_eq!(body["data"][0]["owned_by"], "model-service");

    let health: Value = svc
        .client
        .get(format!("{}/health", svc.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health, json!({ "status": "ok" }));

    tokio::time::sleep(Duration::from_millis(300)).await;
    for id in ["zeta", "alpha", "mid"] {
        assert!(!svc.pid_path(id).exists(), "{id} was loaded");
    }
    svc.stop().await;
}

#[tokio::test]
async fn first_request_loads_on_demand() {
    let svc = Service::start(100, &[Model::new("a", 10)]).await;
    let body = svc.chat_ok("a").await;
    assert_eq!(body["model"], "a");
    assert_eq!(body["choices"][0]["message"]["content"], "hello from a");

    let mut healthy = 0;
    for port in svc.ports.0..=svc.ports.1 {
        let ok = svc
            .client
            .get(format!("http://127.0.0.1:{port}/health"))
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success());
        healthy += usize::from(ok);
    }
    assert_eq!(healthy, 1);
    let pid = svc.pid("a");
    assert!(alive(pid));

    let body = svc
        .post("/v1/completions", json!({ "model": "a", "prompt": "x" }))
        .await;
    assert_eq!(body.status(), 200);
    assert_eq!(svc.pid("a"), pid, "second request must reuse the engine");

    svc.stop().await;
    assert!(!alive(pid), "shutdown must stop engines");
}

#[tokio::test]
async fn aliases_route_to_their_model_and_are_not_listed() {
    let svc = Service::start(
        100,
        &[
            Model::new("a", 10),
            Model::new("b", 10).aliases(&["local", "local-model"]),
        ],
    )
    .await;
    for name in ["local", "local-model", "b"] {
        let body = svc.chat_ok(name).await;
        assert_eq!(body["model"], "b", "{name}");
    }
    assert!(!svc.pid_path("a").exists(), "an alias of b must not load a");

    let body: Value = svc
        .client
        .get(format!("{}/v1/models", svc.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<&str> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["a", "b"]);
    svc.stop().await;
}

#[tokio::test]
async fn model_env_is_set_over_engine_env() {
    let svc = Service::start(
        100,
        &[
            Model::new("plain", 10),
            Model::new("tuned", 10).env(&[("MOCK_ENGINE_TAG", "model")]),
        ],
    )
    .await;
    assert_eq!(svc.chat_ok("plain").await["tag"], "engine");
    assert_eq!(svc.chat_ok("tuned").await["tag"], "model");
    svc.stop().await;
}

#[tokio::test]
async fn streaming_is_forwarded_incrementally() {
    let svc = Service::start(
        100,
        &[Model::new("s", 10).args(&["--chunk-delay-ms", "400", "--chunks", "3"])],
    )
    .await;
    let mut resp = svc.stream("s").await;
    assert_eq!(
        resp.headers()["content-type"].to_str().unwrap(),
        "text/event-stream"
    );
    let mut text = String::new();
    let mut first_at = None;
    while let Some(chunk) = resp.chunk().await.unwrap() {
        first_at.get_or_insert_with(Instant::now);
        text.push_str(std::str::from_utf8(&chunk).unwrap());
    }
    let elapsed = first_at.unwrap().elapsed();
    assert!(
        elapsed >= Duration::from_millis(900),
        "body was buffered: last chunk {elapsed:?} after first"
    );
    for i in 0..3 {
        assert!(text.contains(&format!("\"s-{i}\"")), "{text}");
    }
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    svc.stop().await;
}

#[tokio::test]
async fn bad_requests_use_openai_error_shape() {
    let svc = Service::start(100, &[Model::new("a", 10)]).await;

    let resp = svc.chat("nope").await;
    assert_eq!(resp.status(), 404);
    assert_error_shape(&resp.json().await.unwrap(), "model_not_found");

    let resp = svc
        .post("/v1/chat/completions", json!({ "messages": [] }))
        .await;
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    assert_error_shape(&body, "invalid_request");
    assert_eq!(body["error"]["type"], "invalid_request_error");

    let resp = svc
        .client
        .post(format!("{}/v1/completions", svc.base))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    assert_error_shape(&resp.json().await.unwrap(), "invalid_request");

    assert!(!svc.pid_path("a").exists());
    svc.stop().await;
}

#[tokio::test]
async fn loading_a_model_evicts_an_idle_one_over_budget() {
    let svc = Service::start(100, &[Model::new("a", 60), Model::new("b", 60)]).await;
    svc.chat_ok("a").await;
    let pid_a = svc.pid("a");
    assert!(alive(pid_a));

    assert_eq!(svc.chat_ok("b").await["model"], "b");
    let pid_b = svc.pid("b");
    assert!(!alive(pid_a), "a must be stopped before b starts");
    assert!(alive(pid_b));

    assert_eq!(svc.chat_ok("a").await["model"], "a");
    assert_ne!(svc.pid("a"), pid_a);
    assert!(!alive(pid_b));
    svc.stop().await;
}

#[tokio::test]
async fn models_that_fit_stay_loaded_together() {
    let svc = Service::start(100, &[Model::new("a", 40), Model::new("b", 40)]).await;
    svc.chat_ok("a").await;
    svc.chat_ok("b").await;
    let (pid_a, pid_b) = (svc.pid("a"), svc.pid("b"));
    assert!(alive(pid_a) && alive(pid_b));
    svc.chat_ok("a").await;
    assert_eq!(svc.pid("a"), pid_a);
    assert!(alive(pid_b));
    svc.stop().await;
}

#[tokio::test]
async fn idle_models_are_unloaded_unless_in_flight() {
    let svc = Service::start(
        100,
        &[Model::new("a", 10)
            .idle(1)
            .args(&["--chunk-delay-ms", "800", "--chunks", "4"])],
    )
    .await;
    svc.chat_ok("a").await;
    let pid = svc.pid("a");
    assert!(
        wait_until(Duration::from_secs(10), || !alive(pid)).await,
        "idle model was not unloaded"
    );

    let mut resp = svc.stream("a").await;
    let pid = svc.pid("a");
    resp.chunk().await.unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(2500)).await;
    assert!(alive(pid), "model unloaded while a stream was in flight");
    while resp.chunk().await.unwrap().is_some() {}
    assert!(
        wait_until(Duration::from_secs(10), || !alive(pid)).await,
        "idle model was not unloaded after the stream ended"
    );
    svc.stop().await;
}

#[tokio::test]
async fn busy_models_are_not_evicted() {
    let svc = Service::start(
        100,
        &[
            Model::new("a", 60).args(&["--chunk-delay-ms", "700", "--chunks", "4"]),
            Model::new("b", 60),
        ],
    )
    .await;
    let mut resp = svc.stream("a").await;
    resp.chunk().await.unwrap().unwrap();
    let pid_a = svc.pid("a");

    let base = svc.base.clone();
    let client = svc.client.clone();
    let b = tokio::spawn(async move {
        let resp = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({ "model": "b", "messages": [] }))
            .send()
            .await
            .unwrap();
        (resp.status(), Instant::now())
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    while resp.chunk().await.unwrap().is_some() {
        assert!(alive(pid_a), "a was evicted mid-stream");
    }
    let a_done = Instant::now();
    assert!(!b.is_finished(), "b loaded while a was busy");

    let (status, b_done) = b.await.unwrap();
    assert_eq!(status, 200);
    assert!(b_done >= a_done);
    assert!(!alive(pid_a));
    assert!(alive(svc.pid("b")));
    svc.stop().await;
}

#[tokio::test]
async fn failed_start_returns_503_and_retries() {
    let svc = Service::start_with(100, &[Model::new("f", 10)], |dir| {
        let flag = dir.join("allow-start");
        vec![
            "/bin/sh".into(),
            "-c".into(),
            format!(
                "if [ -e '{}' ]; then exec '{MOCK}' \"$@\"; else exec '{MOCK}' --fail-start \"$@\"; fi",
                flag.display()
            ),
            "sh".into(),
        ]
    })
    .await;
    let resp = svc.chat("f").await;
    assert_eq!(resp.status(), 503);
    let body: Value = resp.json().await.unwrap();
    assert_error_shape(&body, "model_load_failed");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("exited during startup"),
        "{body}"
    );

    std::fs::write(svc.dir.path().join("allow-start"), "").unwrap();
    assert_eq!(svc.chat_ok("f").await["model"], "f");
    svc.stop().await;
}

#[tokio::test]
async fn concurrent_first_requests_launch_once() {
    let svc = Service::start_with(
        100,
        &[Model::new("c", 10).args(&["--startup-delay-ms", "500"])],
        |dir| {
            let marker = dir.join("launches");
            vec![
                "/bin/sh".into(),
                "-c".into(),
                format!(
                    "echo launch >> '{}'; exec '{MOCK}' \"$@\"",
                    marker.display()
                ),
                "sh".into(),
            ]
        },
    )
    .await;
    let results = futures::future::join_all((0..6).map(|_| svc.chat("c"))).await;
    for resp in results {
        assert_eq!(resp.status(), 200);
    }
    let launches = std::fs::read_to_string(svc.dir.path().join("launches")).unwrap();
    assert_eq!(launches.lines().count(), 1, "{launches}");
    svc.stop().await;
}

#[tokio::test]
async fn crashed_engine_is_relaunched() {
    let svc = Service::start(100, &[Model::new("a", 10)]).await;
    svc.chat_ok("a").await;
    let pid = svc.pid("a");
    nix::sys::signal::kill(Pid::from_raw(pid), Signal::SIGKILL).unwrap();
    assert!(wait_until(Duration::from_secs(5), || !alive(pid)).await);

    assert_eq!(svc.chat_ok("a").await["model"], "a");
    let new_pid = svc.pid("a");
    assert_ne!(new_pid, pid);
    assert!(alive(new_pid));
    svc.stop().await;
}
