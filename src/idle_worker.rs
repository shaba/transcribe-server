//! The supervisor only owns the listener and reaps children. All HTTP, async
//! runtime and native library initialization happens after fork, in the child.
use std::collections::HashMap;
use std::io::{self, Read};
use std::net::TcpListener;
use std::os::fd::AsRawFd;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{Query, Request, State, WebSocketUpgrade};
use axum::handler::Handler;
use axum::http::{HeaderValue, Method, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use tokio::sync::watch;
use transcribe_server::api::{
    error::ApiError,
    models::{alias_object, list_models},
    realtime::{Params, realtime_with_guard},
    stream::stream_with_guard,
    transcriptions,
};
use transcribe_server::auth::{AuthKeys, wipe_secret};
use transcribe_server::config::{Config, WorkerMode};
use transcribe_server::engine::{SttEngine, fake::FakeEngine};
use transcribe_server::server::{AppState, common_layers};

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(super) fn run(mut cfg: Config, mode: WorkerMode) -> Result<(), String> {
    let aliases = match cfg.engine.as_str() {
        "fake" => FakeEngine.models().into_iter().map(|m| m.id).collect(),
        "transcribe"
            if cfg.model.is_empty() && cfg.model_file.is_none() && cfg.model_dir.is_none() =>
        {
            return Err(super::NO_MODEL_MSG.into());
        }
        "transcribe" if !cfg!(feature = "engine-transcribe") => {
            return Err(
                "on-demand transcription requires the engine-transcribe build feature".into(),
            );
        }
        "transcribe" => {
            let specs = cfg
                .model_specs()
                .map_err(|e| format!("invalid model configuration: {e}"))?;
            if specs.is_empty() {
                return Err(super::NO_MODEL_MSG.into());
            }
            specs.into_iter().map(|s| s.alias).collect()
        }
        other => return Err(format!("unknown engine: {other}")),
    };
    // Validate the key configuration before binding or forking: a refused
    // inline key must be one startup error, not a child that exits on every
    // probe. Only the hashes are kept from here on.
    let keys = super::auth_keys(&cfg)?;
    for key in &mut cfg.api_key {
        wipe_secret(key);
    }
    cfg.api_key.clear();
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port))
        .map_err(|e| format!("binding listener: {e}"))?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    match mode {
        WorkerMode::Supervised => parent(cfg, keys, aliases, listener),
        WorkerMode::Direct => {
            super::init_tracing(cfg.verbose);
            tracing::info!(
                "listening on http://{} (direct worker)",
                listener.local_addr().map_err(|e| e.to_string())?
            );
            serve(cfg, keys, aliases, listener)
        }
    }
    .map_err(|e| format!("on-demand server: {e}"))
}

// No child exists here. Unblock termination during the indefinite wait; the
// installed handler exits even if the signal arrives just before poll(). Block
// again before fork so the parent can forward signals and reap a live child.
fn wait_for_connection(listener: &TcpListener, signals: &libc::sigset_t) -> io::Result<()> {
    let mut fd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    if unsafe { libc::sigprocmask(libc::SIG_UNBLOCK, signals, std::ptr::null_mut()) } < 0 {
        return Err(io::Error::last_os_error());
    }
    loop {
        let rc = unsafe { libc::poll(&mut fd, 1, -1) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if fd.revents & libc::POLLIN != 0 {
            break;
        }
        return Err(io::Error::other(format!(
            "listener poll error: {}",
            fd.revents
        )));
    }
    if unsafe { libc::sigprocmask(libc::SIG_BLOCK, signals, std::ptr::null_mut()) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn parent(
    cfg: Config,
    keys: AuthKeys,
    aliases: Vec<String>,
    listener: TcpListener,
) -> io::Result<()> {
    // Synchronous signal waiting avoids handlers, threads and the race between
    // checking a flag and sleeping in waitpid. Children restore the old mask.
    extern "C" fn caught(sig: libc::c_int) {
        if sig == libc::SIGTERM || sig == libc::SIGINT {
            // Only unblocked while idle. _exit is async-signal-safe.
            unsafe {
                libc::_exit(0);
            }
        }
    }
    let (signals, old) = unsafe {
        let mut set = std::mem::zeroed();
        let mut old = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for sig in [libc::SIGCHLD, libc::SIGTERM, libc::SIGINT] {
            libc::sigaddset(&mut set, sig);
        }
        if libc::sigprocmask(libc::SIG_BLOCK, &set, &mut old) < 0 {
            return Err(io::Error::last_os_error());
        }
        // Explicit dispositions also let a container PID 1 receive TERM/INT
        // and undo an inherited SIGCHLD ignore (which would auto-reap).
        for sig in [libc::SIGCHLD, libc::SIGTERM, libc::SIGINT] {
            if libc::signal(sig, caught as *const () as libc::sighandler_t) == libc::SIG_ERR {
                return Err(io::Error::last_os_error());
            }
        }
        (set, old)
    };
    let local = listener.local_addr()?;
    loop {
        println!("listening on http://{local} (waiting for connection)");
        wait_for_connection(&listener, &signals)?;
        // Linked native libraries can start threads before main. Don't run
        // Rust in the child of a known multithreaded process.
        #[cfg(target_os = "linux")]
        if std::fs::read_dir("/proc/self/task")?.count() != 1 {
            return Err(io::Error::other(
                "on-demand fork requires a single-threaded supervisor",
            ));
        }
        let (mut death, writer) = io::pipe()?;
        // SAFETY: this binary enters parent() directly from main, before
        // starting any threads or initializing tracing, Tokio or the engine.
        let pid = unsafe { libc::fork() };
        if pid < 0 {
            return Err(io::Error::last_os_error());
        }
        if pid == 0 {
            drop(writer);
            for sig in [libc::SIGCHLD, libc::SIGTERM, libc::SIGINT] {
                unsafe {
                    libc::signal(sig, libc::SIG_DFL);
                }
            }
            if unsafe { libc::sigprocmask(libc::SIG_SETMASK, &old, std::ptr::null_mut()) } < 0 {
                return Err(io::Error::last_os_error());
            }
            std::thread::Builder::new()
                .name("parent-watch".into())
                .spawn(move || {
                    loop {
                        match death.read(&mut [0]) {
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            _ => break,
                        }
                    }
                    // Do not run native atexit hooks during active inference.
                    unsafe {
                        libc::_exit(0);
                    }
                })?;
            super::init_tracing(cfg.verbose);
            return serve(cfg, keys, aliases, listener);
        }
        drop(death);
        let mut stopping = false;
        loop {
            let mut status = 0;
            let rc = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
            if rc == pid {
                if stopping {
                    return Ok(());
                }
                if !libc::WIFEXITED(status) || libc::WEXITSTATUS(status) != 0 {
                    let detail = if libc::WIFEXITED(status) {
                        format!("exit code {}", libc::WEXITSTATUS(status))
                    } else if libc::WIFSIGNALED(status) {
                        format!("signal {}", libc::WTERMSIG(status))
                    } else {
                        format!("wait status {status}")
                    };
                    eprintln!("worker exited unexpectedly ({detail}); backing off");
                    std::thread::sleep(Duration::from_secs(1));
                }
                break;
            }
            if rc < 0 {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e);
            }
            let mut sig = 0;
            let rc = unsafe { libc::sigwait(&signals, &mut sig) };
            if rc != 0 {
                return Err(io::Error::from_raw_os_error(rc));
            }
            if sig != libc::SIGCHLD {
                stopping = true;
                unsafe {
                    libc::kill(pid, libc::SIGTERM);
                }
            }
        }
        drop(writer);
    }
}

type LoadAttempt = watch::Receiver<Option<Result<AppState, String>>>;

enum SlotState {
    Usable,
    RetryNow,
    RetryLater,
}

/// Decide what the cached load attempt means without holding any lock beyond
/// the caller's `ready` guard; the `failed_at` read is the only nested one.
fn slot_state(slot: Option<&LoadAttempt>, failed_at: &Mutex<Option<Instant>>) -> SlotState {
    let Some(rx) = slot else {
        return SlotState::Usable;
    };
    match &*rx.borrow() {
        Some(Err(_)) => {
            if lock_unpoisoned(failed_at).is_some_and(|at| at.elapsed() < LOAD_RETRY_DELAY) {
                SlotState::RetryLater
            } else {
                SlotState::RetryNow
            }
        }
        None if rx.has_changed().is_err() => SlotState::RetryNow,
        _ => SlotState::Usable,
    }
}

/// How long a failed model load is cached before the next request retries it.
const LOAD_RETRY_DELAY: Duration = Duration::from_secs(5);

struct Worker {
    cfg: Arc<Config>,
    aliases: Vec<String>,
    ready: Mutex<Option<LoadAttempt>>,
    failed_at: Mutex<Option<Instant>>,
    activity: Mutex<Activity>,
}
struct Activity {
    active: usize,
    idle_since: Instant,
    models_loaded: bool,
    retiring: bool,
}
struct Lease(Arc<Worker>);
impl Drop for Lease {
    fn drop(&mut self) {
        let mut a = lock_unpoisoned(&self.0.activity);
        a.active -= 1;
        if a.active == 0 {
            a.idle_since = Instant::now();
        }
    }
}
impl Worker {
    fn lease(self: &Arc<Self>) -> Result<Arc<Lease>, ApiError> {
        let mut a = lock_unpoisoned(&self.activity);
        if a.retiring {
            return Err(ApiError::busy());
        }
        a.active += 1;
        Ok(Arc::new(Lease(self.clone())))
    }
    async fn acquire(self: &Arc<Self>) -> Result<(AppState, Arc<Lease>), ApiError> {
        let lease = self.lease()?;
        // The load belongs to the process, not the first HTTP request. A
        // disconnected caller must neither cancel nor duplicate a native load.
        let mut rx = {
            let mut slot = lock_unpoisoned(&self.ready);
            // A failed load is retried, but not on every request: a persistent
            // misconfiguration would otherwise run a full native load per call.
            match slot_state(slot.as_ref(), &self.failed_at) {
                SlotState::RetryLater => {
                    return Err(ApiError::unavailable("model load failed; retry shortly"));
                }
                SlotState::RetryNow => *slot = None,
                SlotState::Usable => {}
            }
            slot.get_or_insert_with(|| {
                let (tx, rx) = watch::channel(None);
                let cfg = self.cfg.clone();
                let loading = lease.clone();
                tokio::task::spawn_blocking(move || {
                    super::init_native_logging();
                    tracing::info!("loading inference engine");
                    let result = super::build_engine(&cfg).map(|e| AppState::new(e, cfg));
                    match &result {
                        Ok(_) => {
                            lock_unpoisoned(&loading.0.activity).models_loaded = true;
                            *lock_unpoisoned(&loading.0.failed_at) = None;
                        }
                        Err(e) => {
                            tracing::error!(%e, "engine initialization failed");
                            *lock_unpoisoned(&loading.0.failed_at) = Some(Instant::now());
                        }
                    }
                    tx.send_replace(Some(result));
                    drop(loading);
                });
                rx
            })
            .clone()
        };
        let ready = rx
            .wait_for(|value| value.is_some())
            .await
            .map_err(|_| ApiError::unavailable("model load failed"))?;
        Ok((
            ready
                .as_ref()
                .unwrap()
                .as_ref()
                .map_err(|_| ApiError::unavailable("model load failed"))?
                .clone(),
            lease,
        ))
    }
    async fn idle(&self) {
        let unloaded = self.cfg.idle_seconds(false);
        let loaded = self.cfg.idle_seconds(true);
        if unloaded == 0 && loaded == 0 {
            return std::future::pending().await;
        }
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let mut a = lock_unpoisoned(&self.activity);
            if a.active != 0 {
                continue;
            }
            let seconds = if a.models_loaded { loaded } else { unloaded };
            if seconds != 0 && a.idle_since.elapsed() >= Duration::from_secs(seconds) {
                a.retiring = true;
                return;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum StopReason {
    Idle,
    Signal,
}

#[tokio::main(flavor = "current_thread")]
async fn serve(
    cfg: Config,
    keys: AuthKeys,
    aliases: Vec<String>,
    listener: TcpListener,
) -> io::Result<()> {
    // `run` has already validated and hashed the keys and cleared the raw
    // ones, so neither the supervisor nor this child holds the secrets.
    if keys.is_empty() {
        tracing::warn!("no API keys configured, authentication is disabled");
    }
    let listener = tokio::net::TcpListener::from_std(listener)?;

    let worker = Arc::new(Worker {
        cfg: Arc::new(cfg),
        aliases,
        ready: Mutex::default(),
        failed_at: Mutex::default(),
        activity: Mutex::new(Activity {
            active: 0,
            models_loaded: false,
            idle_since: Instant::now(),
            retiring: false,
        }),
    });
    let v1 = transcribe_server::api::v1_routes(
        get(models),
        post(infer_transcribe),
        post(infer_translate),
        get(stream),
        get(realtime),
        keys,
    );
    let router = common_layers(
        Router::new().route("/health", get(health)).merge(v1),
        &worker.cfg,
    )
    .with_state(worker.clone());
    tracing::info!(pid = std::process::id(), "HTTP worker ready");

    // Graceful shutdown waits for every connection, and a stalled client can
    // hold one open forever. Cap the wait so the supervisor can fork a fresh
    // worker: idle retirement has nothing legitimate left to drain, while a
    // signal may be waiting for an in-flight transcription.
    let (stop_tx, mut stop_rx) = watch::channel(None::<StopReason>);
    let graceful = async move {
        let reason = tokio::select! {
            _ = super::shutdown_signal() => StopReason::Signal,
            _ = worker.idle() => StopReason::Idle,
        };
        let _ = stop_tx.send(Some(reason));
    };
    let hard_stop = async move {
        let reason = match stop_rx.wait_for(|value| value.is_some()).await {
            Ok(value) => (*value).unwrap(),
            Err(_) => StopReason::Signal,
        };
        let limit = match reason {
            StopReason::Idle => Duration::from_secs(5),
            StopReason::Signal => Duration::from_secs(60),
        };
        tokio::time::sleep(limit).await;
        tracing::warn!(
            ?reason,
            "graceful shutdown did not finish; exiting without draining"
        );
        unsafe { libc::_exit(0) }
    };
    tokio::select! {
        result = axum::serve(listener, router).with_graceful_shutdown(graceful) => result,
        _ = hard_stop => unreachable!(),
    }
}
async fn health(State(w): State<Arc<Worker>>) -> Json<Value> {
    if !w.cfg.health_details {
        return Json(json!({"status":"ok"}));
    }
    Json(json!({"status":"ok","backend":"on-demand","models":w.aliases}))
}
async fn models(
    State(w): State<Arc<Worker>>,
    method: Method,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if method == Method::GET && query.contains_key("wakeup") {
        let mut res = match w.acquire().await {
            Ok((s, _lease)) => list_models(State(s)).await.into_response(),
            Err(e) => e.into_response(),
        };
        res.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        return res;
    }
    // Identity only: a capability is unknown until the model loads, and
    // reporting it as false would be a different claim.
    let data: Vec<_> = w.aliases.iter().map(|id| alias_object(id)).collect();
    Json(json!({"object":"list","data":data})).into_response()
}
async fn infer_transcribe(
    State(w): State<Arc<Worker>>,
    req: Request,
) -> Result<Response, ApiError> {
    let (s, _lease) = w.acquire().await?;
    Ok(transcriptions::transcribe.call(req, s).await)
}
async fn infer_translate(State(w): State<Arc<Worker>>, req: Request) -> Result<Response, ApiError> {
    let (s, _lease) = w.acquire().await?;
    Ok(transcriptions::translate.call(req, s).await)
}
async fn stream(State(w): State<Arc<Worker>>, ws: WebSocketUpgrade) -> Result<Response, ApiError> {
    let (s, lease) = w.acquire().await?;
    Ok(stream_with_guard(s, ws, lease))
}
async fn realtime(
    State(w): State<Arc<Worker>>,
    Query(params): Query<Params>,
    ws: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    let (s, lease) = w.acquire().await?;
    realtime_with_guard(s, params, ws, lease)
}
