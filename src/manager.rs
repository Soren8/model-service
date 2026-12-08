use std::{
    collections::HashSet,
    process::Stdio,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};

use nix::{
    sys::signal::{Signal, killpg},
    unistd::Pid,
};
use tokio::{
    process::{Child, Command},
    sync::{Notify, watch},
};
use tracing::{info, warn};

use crate::config::Config;

const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(250);
const HEALTH_REQUEST_TIMEOUT: Duration = Duration::from_secs(2);
const SUPERVISE_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Debug, thiserror::Error)]
pub(crate) enum AcquireError {
    #[error("failed to load model: {0}")]
    LoadFailed(String),
    #[error("timed out after {0}s waiting for the model to load")]
    Timeout(u64),
    #[error("service is shutting down")]
    ShuttingDown,
}

#[derive(Clone)]
pub(crate) struct Manager {
    inner: Arc<Inner>,
}

struct Inner {
    config: Config,
    state: Mutex<State>,
    changed: Notify,
    shutdown: watch::Sender<bool>,
    http: reqwest::Client,
}

struct State {
    slots: Vec<Slot>,
    shutting_down: bool,
}

struct Slot {
    phase: Phase,
    in_flight: usize,
    last_used: Instant,
    load_gen: u64,
    last_failure: Option<(u64, String)>,
}

enum Phase {
    Unloaded,
    Loading { port: u16 },
    Loaded { port: u16, child: Child },
    Stopping { port: u16 },
}

impl Phase {
    fn port(&self) -> Option<u16> {
        match self {
            Phase::Unloaded => None,
            Phase::Loading { port } | Phase::Loaded { port, .. } | Phase::Stopping { port } => {
                Some(*port)
            }
        }
    }
}

/// Keeps the model counted as in use until dropped.
pub(crate) struct Lease {
    inner: Arc<Inner>,
    idx: usize,
    pub(crate) port: u16,
}

impl Drop for Lease {
    fn drop(&mut self) {
        {
            let mut st = self.inner.lock();
            let slot = &mut st.slots[self.idx];
            slot.in_flight -= 1;
            slot.last_used = Instant::now();
        }
        self.inner.changed.notify_waiters();
    }
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn model_id(&self, idx: usize) -> &str {
        &self.config.models[idx].id
    }

    fn grace(&self) -> Duration {
        Duration::from_secs(self.config.server.stop_grace_secs)
    }
}

impl Manager {
    /// Spawns the supervisor task, so it must be called within a Tokio runtime.
    pub(crate) fn new(config: Config, http: reqwest::Client) -> Self {
        let now = Instant::now();
        let slots = config
            .models
            .iter()
            .map(|_| Slot {
                phase: Phase::Unloaded,
                in_flight: 0,
                last_used: now,
                load_gen: 0,
                last_failure: None,
            })
            .collect();
        let manager = Self {
            inner: Arc::new(Inner {
                config,
                state: Mutex::new(State {
                    slots,
                    shutting_down: false,
                }),
                changed: Notify::new(),
                shutdown: watch::Sender::new(false),
                http,
            }),
        };
        tokio::spawn(manager.clone().supervise());
        manager
    }

    pub(crate) fn config(&self) -> &Config {
        &self.inner.config
    }

    pub(crate) fn model_index(&self, id: &str) -> Option<usize> {
        self.inner
            .config
            .models
            .iter()
            .position(|m| m.id == id || m.aliases.iter().any(|a| a == id))
    }

    pub(crate) async fn acquire(&self, idx: usize) -> Result<Lease, AcquireError> {
        let timeout_secs = self.inner.config.server.load_timeout_secs;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);
        let mut awaited_gen = None;
        loop {
            let notified = self.inner.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(result) = self.try_acquire(idx, &mut awaited_gen) {
                return result;
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return Err(AcquireError::Timeout(timeout_secs));
            }
        }
    }

    fn try_acquire(
        &self,
        idx: usize,
        awaited_gen: &mut Option<u64>,
    ) -> Option<Result<Lease, AcquireError>> {
        let inner = &self.inner;
        let mut st = inner.lock();
        if st.shutting_down {
            return Some(Err(AcquireError::ShuttingDown));
        }
        if reap_if_exited(&mut st.slots[idx], inner.model_id(idx)) {
            inner.changed.notify_waiters();
        }
        let slot = &mut st.slots[idx];
        match &slot.phase {
            Phase::Loaded { port, .. } => {
                let port = *port;
                slot.in_flight += 1;
                return Some(Ok(Lease {
                    inner: inner.clone(),
                    idx,
                    port,
                }));
            }
            Phase::Loading { .. } => {
                *awaited_gen = Some(slot.load_gen);
                return None;
            }
            Phase::Stopping { .. } => return None,
            Phase::Unloaded => {}
        }
        if let (Some(awaited), Some((failed, msg))) = (*awaited_gen, &slot.last_failure)
            && awaited == *failed
        {
            return Some(Err(AcquireError::LoadFailed(msg.clone())));
        }
        let victims = plan_admission(&st, &inner.config, idx)?;
        let port = pick_port(&st, inner.config.server.engine_port_range)?;
        let mut evictions = Vec::with_capacity(victims.len());
        for j in victims {
            if let Some(child) = take_loaded(&mut st.slots[j]) {
                evictions.push((j, child));
            }
        }
        let slot = &mut st.slots[idx];
        slot.load_gen += 1;
        slot.phase = Phase::Loading { port };
        *awaited_gen = Some(slot.load_gen);
        drop(st);
        tokio::spawn(self.clone().run_load(idx, port, evictions));
        None
    }

    async fn run_load(self, idx: usize, port: u16, evictions: Vec<(usize, Child)>) {
        for (j, child) in evictions {
            self.clone().stop_slot(j, child, "evicted").await;
        }
        let model = self.inner.model_id(idx).to_string();
        info!(model = %model, port, "loading model");
        let started = Instant::now();
        let result = self.launch(idx, port).await;
        let discarded = {
            let mut st = self.inner.lock();
            let shutting_down = st.shutting_down;
            let slot = &mut st.slots[idx];
            match result {
                Ok(child) if !shutting_down => {
                    slot.phase = Phase::Loaded { port, child };
                    slot.last_used = Instant::now();
                    info!(
                        model = %model,
                        port,
                        load_ms = started.elapsed().as_millis() as u64,
                        "model ready"
                    );
                    None
                }
                Ok(child) => {
                    slot.phase = Phase::Stopping { port };
                    Some(child)
                }
                Err(msg) => {
                    warn!(model = %model, error = %msg, "model failed to load");
                    slot.phase = Phase::Unloaded;
                    slot.last_failure = Some((slot.load_gen, msg));
                    None
                }
            }
        };
        match discarded {
            Some(child) => self.stop_slot(idx, child, "shutdown").await,
            None => self.inner.changed.notify_waiters(),
        }
    }

    async fn launch(&self, idx: usize, port: u16) -> Result<Child, String> {
        let config = &self.inner.config;
        let model = &config.models[idx];
        let engine = &config.engines[&model.engine];
        let port_arg = port.to_string();
        let mut cmd = Command::new(&engine.command[0]);
        cmd.args(&engine.command[1..])
            .args(&model.args)
            .args(
                engine
                    .listen_args
                    .iter()
                    .map(|a| a.replace("{port}", &port_arg)),
            )
            .envs(&engine.env)
            .envs(&model.env)
            .stdin(Stdio::null())
            .process_group(0)
            .kill_on_drop(true);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn engine {:?}: {e}", engine.command[0]))?;

        let url = format!("http://127.0.0.1:{port}{}", engine.health_path);
        let timeout_secs = config.server.load_timeout_secs;
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let mut shutdown = self.inner.shutdown.subscribe();
        let outcome = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Err(format!("engine exited during startup ({status})")),
                Err(e) => break Err(format!("failed to poll engine process: {e}")),
                Ok(None) => {}
            }
            if *shutdown.borrow() {
                break Err("service is shutting down".to_string());
            }
            if Instant::now() >= deadline {
                break Err(format!(
                    "engine did not become healthy within {timeout_secs}s"
                ));
            }
            let healthy = self
                .inner
                .http
                .get(&url)
                .timeout(HEALTH_REQUEST_TIMEOUT)
                .send()
                .await
                .is_ok_and(|r| r.status().is_success());
            if healthy {
                break Ok(());
            }
            tokio::select! {
                () = tokio::time::sleep(HEALTH_POLL_INTERVAL) => {}
                _ = shutdown.changed() => {}
            }
        };
        match outcome {
            Ok(()) => Ok(child),
            Err(msg) => {
                stop_child(child, self.inner.grace()).await;
                Err(msg)
            }
        }
    }

    async fn stop_slot(self, idx: usize, child: Child, reason: &'static str) {
        stop_child(child, self.inner.grace()).await;
        self.inner.lock().slots[idx].phase = Phase::Unloaded;
        info!(model = %self.inner.model_id(idx), reason, "model unloaded");
        self.inner.changed.notify_waiters();
    }

    async fn supervise(self) {
        let mut shutdown = self.inner.shutdown.subscribe();
        let mut tick = tokio::time::interval(SUPERVISE_INTERVAL);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = tick.tick() => {}
                _ = shutdown.changed() => return,
            }
            let config = &self.inner.config;
            let mut idle = Vec::new();
            let mut crashed = false;
            {
                let mut st = self.inner.lock();
                if st.shutting_down {
                    return;
                }
                for (i, slot) in st.slots.iter_mut().enumerate() {
                    if reap_if_exited(slot, &config.models[i].id) {
                        crashed = true;
                        continue;
                    }
                    let limit = config.idle_limit_secs(&config.models[i]);
                    let expired = slot.in_flight == 0
                        && limit > 0
                        && slot.last_used.elapsed() >= Duration::from_secs(limit);
                    if expired && let Some(child) = take_loaded(slot) {
                        idle.push((i, child));
                    }
                }
            }
            if crashed {
                self.inner.changed.notify_waiters();
            }
            for (i, child) in idle {
                tokio::spawn(self.clone().stop_slot(i, child, "idle"));
            }
        }
    }

    pub(crate) async fn shutdown(&self) {
        let children: Vec<(usize, Child)> = {
            let mut st = self.inner.lock();
            st.shutting_down = true;
            st.slots
                .iter_mut()
                .enumerate()
                .filter_map(|(i, slot)| take_loaded(slot).map(|child| (i, child)))
                .collect()
        };
        self.inner.shutdown.send_replace(true);
        self.inner.changed.notify_waiters();
        futures::future::join_all(
            children
                .into_iter()
                .map(|(i, child)| self.clone().stop_slot(i, child, "shutdown")),
        )
        .await;
        loop {
            let notified = self.inner.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let all_unloaded = self
                .inner
                .lock()
                .slots
                .iter()
                .all(|s| matches!(s.phase, Phase::Unloaded));
            if all_unloaded {
                return;
            }
            notified.await;
        }
    }
}

/// Moves a loaded slot to `Stopping`, keeping its VRAM and port reserved until the caller
/// has stopped the returned process.
fn take_loaded(slot: &mut Slot) -> Option<Child> {
    if !matches!(slot.phase, Phase::Loaded { .. }) {
        return None;
    }
    match std::mem::replace(&mut slot.phase, Phase::Unloaded) {
        Phase::Loaded { port, child } => {
            slot.phase = Phase::Stopping { port };
            Some(child)
        }
        _ => unreachable!(),
    }
}

fn reap_if_exited(slot: &mut Slot, model: &str) -> bool {
    let Phase::Loaded { child, .. } = &mut slot.phase else {
        return false;
    };
    match child.try_wait() {
        Ok(Some(status)) => {
            info!(model, reason = "crashed", %status, "model unloaded");
            slot.phase = Phase::Unloaded;
            true
        }
        _ => false,
    }
}

/// Returns the idle models to evict (least recently used first) so that `idx` fits the
/// VRAM budget, or `None` if the space is held by busy, loading or stopping models.
fn plan_admission(st: &State, config: &Config, idx: usize) -> Option<Vec<usize>> {
    let vram = |i: usize| config.models[i].vram_mib;
    let budget = config.gpu.vram_budget_mib;
    let used: u64 = st
        .slots
        .iter()
        .enumerate()
        .filter(|(_, s)| !matches!(s.phase, Phase::Unloaded))
        .map(|(i, _)| vram(i))
        .sum();
    let need = vram(idx);
    if used + need <= budget {
        return Some(Vec::new());
    }
    let mut candidates: Vec<usize> = st
        .slots
        .iter()
        .enumerate()
        .filter(|(i, s)| *i != idx && s.in_flight == 0 && matches!(s.phase, Phase::Loaded { .. }))
        .map(|(i, _)| i)
        .collect();
    candidates.sort_by_key(|&i| st.slots[i].last_used);
    let mut freed = 0;
    let mut victims = Vec::new();
    for i in candidates {
        victims.push(i);
        freed += vram(i);
        if used - freed + need <= budget {
            return Some(victims);
        }
    }
    None
}

fn pick_port(st: &State, [lo, hi]: [u16; 2]) -> Option<u16> {
    let taken: HashSet<u16> = st.slots.iter().filter_map(|s| s.phase.port()).collect();
    (lo..=hi).find(|p| !taken.contains(p) && std::net::TcpListener::bind(("127.0.0.1", *p)).is_ok())
}

async fn stop_child(mut child: Child, grace: Duration) {
    // `id()` is `None` once the child has been reaped; its pid may then belong to someone else.
    let Some(pid) = child.id() else {
        return;
    };
    let group = Pid::from_raw(pid as i32);
    let _ = killpg(group, Signal::SIGTERM);
    if tokio::time::timeout(grace, child.wait()).await.is_err() {
        let _ = killpg(group, Signal::SIGKILL);
        let _ = child.wait().await;
    }
}
