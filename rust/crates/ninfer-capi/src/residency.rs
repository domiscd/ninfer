//! Rust port of `src/serve/model_residency.h`: port-up idle unload & single-flight reload.
//!
//! - Use leases (`acquire()`) keep the model resident and reset the idle timer on release.
//! - Status leases (`peek()`) read an already-resident model without triggering a load or
//!   resetting the idle clock (so `/health` & `/metrics` polling cannot prevent unloading).
//! - Concurrent requests arriving while unloaded coalesce onto a single `BackendFactory::load`.
//! - When idle timeout expires, waits for all status leases to drain, drops the `Arc<B>`
//!   (running `ninfer_engine_destroy`), then calls `post_unload_reclaim()` (`cudaMemPoolTrimTo(0)`).

use crate::backend::{BackendFactory, InferenceBackend, LoadCause};
use crate::error::BackendError;
use serde::Serialize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyState {
    Loading,
    Loaded,
    Unloading,
    Unloaded,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResidencyStatus {
    pub state: ResidencyState,
    pub idle_unload_ms: u32,
    pub loads: u64,
    pub unloads: u64,
    pub leases: usize,
    pub last_load_seconds: f64,
    pub last_unload_seconds: f64,
    pub last_load_error: Option<String>,
}

struct ResidencyInner<B: InferenceBackend> {
    state: ResidencyState,
    backend: Option<Arc<B>>,
    idle_unload_ms: u32,
    leases: usize,
    use_leases: usize,
    stopping: bool,
    last_use: Instant,
    load_attempt: u64,
    failed_attempt: u64,
    failed_error: String,
    last_load_error: Option<String>,
    loads: u64,
    unloads: u64,
    last_load_seconds: f64,
    last_unload_seconds: f64,
}

pub struct ModelResidency<F: BackendFactory> {
    factory: Arc<F>,
    inner: Mutex<ResidencyInner<F::Backend>>,
    changed: Notify,
}

pub struct ResidencyLease<F: BackendFactory> {
    owner: Arc<ModelResidency<F>>,
    backend: Arc<F::Backend>,
    is_use: bool,
}

impl<F: BackendFactory> ResidencyLease<F> {
    pub fn backend(&self) -> &Arc<F::Backend> {
        &self.backend
    }
}

impl<F: BackendFactory> Drop for ResidencyLease<F> {
    fn drop(&mut self) {
        self.owner.release_lease(self.is_use);
    }
}

impl<F: BackendFactory> ModelResidency<F> {
    pub fn new(factory: Arc<F>, idle_unload_ms: u32) -> Arc<Self> {
        Arc::new(Self {
            factory,
            inner: Mutex::new(ResidencyInner {
                state: ResidencyState::Unloaded,
                backend: None,
                idle_unload_ms,
                leases: 0,
                use_leases: 0,
                stopping: false,
                last_use: Instant::now(),
                load_attempt: 0,
                failed_attempt: 0,
                failed_error: String::new(),
                last_load_error: None,
                loads: 0,
                unloads: 0,
                last_load_seconds: 0.0,
                last_unload_seconds: 0.0,
            }),
            changed: Notify::new(),
        })
    }

    pub async fn load_at_startup(self: &Arc<Self>) -> Result<(), BackendError> {
        let attempt = {
            let mut st = self.inner.lock().unwrap();
            if st.state != ResidencyState::Unloaded || st.backend.is_some() {
                return Err(BackendError::InvalidArgument("model residency already loaded".into()));
            }
            st.state = ResidencyState::Loading;
            st.load_attempt += 1;
            st.load_attempt
        };
        self.run_load(attempt, LoadCause::Startup).await
    }

    pub async fn acquire(self: &Arc<Self>) -> Result<ResidencyLease<F>, BackendError> {
        loop {
            enum Action<B> {
                Granted(Arc<B>),
                RunLoad(u64),
                WaitLoading(u64),
                WaitUnloading,
                Stopped,
            }

            let action = {
                let mut st = self.inner.lock().unwrap();
                if st.stopping {
                    Action::Stopped
                } else {
                    match st.state {
                        ResidencyState::Loaded => {
                            st.leases += 1;
                            st.use_leases += 1;
                            Action::Granted(Arc::clone(st.backend.as_ref().unwrap()))
                        }
                        ResidencyState::Unloaded => {
                            st.state = ResidencyState::Loading;
                            st.load_attempt += 1;
                            Action::RunLoad(st.load_attempt)
                        }
                        ResidencyState::Loading => Action::WaitLoading(st.load_attempt),
                        ResidencyState::Unloading => Action::WaitUnloading,
                    }
                }
            };

            match action {
                Action::Granted(backend) => {
                    return Ok(ResidencyLease {
                        owner: Arc::clone(self),
                        backend,
                        is_use: true,
                    });
                }
                Action::Stopped => {
                    return Err(BackendError::Unavailable("the server is stopping".into()));
                }
                Action::RunLoad(attempt) => {
                    self.run_load(attempt, LoadCause::Request).await?;
                }
                Action::WaitLoading(attempt) => {
                    let notified = self.changed.notified();
                    {
                        let st = self.inner.lock().unwrap();
                        if st.stopping {
                            return Err(BackendError::Unavailable("the server is stopping".into()));
                        }
                        if st.failed_attempt == attempt {
                            return Err(BackendError::Unavailable(format!(
                                "the model failed to load: {}",
                                st.failed_error
                            )));
                        }
                        if st.state != ResidencyState::Loading || st.load_attempt != attempt {
                            continue;
                        }
                    }
                    notified.await;
                    let st = self.inner.lock().unwrap();
                    if !st.stopping && st.failed_attempt == attempt {
                        return Err(BackendError::Unavailable(format!(
                            "the model failed to load: {}",
                            st.failed_error
                        )));
                    }
                }
                Action::WaitUnloading => {
                    let notified = self.changed.notified();
                    {
                        let st = self.inner.lock().unwrap();
                        if st.stopping || st.state != ResidencyState::Unloading {
                            continue;
                        }
                    }
                    notified.await;
                }
            }
        }
    }

    /// Non-blocking status lease (never loads, never resets idle timer).
    pub fn peek(self: &Arc<Self>) -> Option<ResidencyLease<F>> {
        let mut st = self.inner.lock().unwrap();
        if st.state != ResidencyState::Loaded {
            return None;
        }
        let backend = Arc::clone(st.backend.as_ref()?);
        st.leases += 1;
        Some(ResidencyLease {
            owner: Arc::clone(self),
            backend,
            is_use: false,
        })
    }

    pub fn status(&self) -> ResidencyStatus {
        let st = self.inner.lock().unwrap();
        ResidencyStatus {
            state: st.state,
            idle_unload_ms: st.idle_unload_ms,
            loads: st.loads,
            unloads: st.unloads,
            leases: st.leases,
            last_load_seconds: st.last_load_seconds,
            last_unload_seconds: st.last_unload_seconds,
            last_load_error: st.last_load_error.clone(),
        }
    }

    pub fn set_idle_unload_ms(&self, ms: u32) {
        {
            let mut st = self.inner.lock().unwrap();
            st.idle_unload_ms = ms;
        }
        self.changed.notify_waiters();
    }

    pub fn stop(&self) {
        let resident = {
            let mut st = self.inner.lock().unwrap();
            st.stopping = true;
            if st.state == ResidencyState::Loaded {
                st.backend.clone()
            } else {
                None
            }
        };
        self.changed.notify_waiters();
        if let Some(b) = resident {
            b.request_stop();
        }
    }

    /// Evaluates idle deadline once (useful for deterministic unit tests and background unloader).
    /// Returns `true` if an unload occurred.
    pub async fn try_unload_if_idle(self: &Arc<Self>) -> bool {
        let backend = {
            let mut st = self.inner.lock().unwrap();
            if st.stopping
                || st.state != ResidencyState::Loaded
                || st.use_leases != 0
                || st.idle_unload_ms == 0
            {
                return false;
            }
            if st.last_use.elapsed() < Duration::from_millis(st.idle_unload_ms as u64) {
                return false;
            }
            st.state = ResidencyState::Unloading;
            if st.leases == 0 {
                st.backend.take()
            } else {
                None
            }
        };

        let to_drop = match backend {
            Some(b) => b,
            None => loop {
                let notified = self.changed.notified();
                {
                    let mut st = self.inner.lock().unwrap();
                    if st.leases == 0 {
                        break st.backend.take().expect("backend present during Unloading");
                    }
                }
                notified.await;
            },
        };

        let started = Instant::now();
        drop(to_drop);
        let _ = self.factory.post_unload_reclaim().await;
        let elapsed = started.elapsed().as_secs_f64();

        {
            let mut st = self.inner.lock().unwrap();
            st.state = ResidencyState::Unloaded;
            st.last_unload_seconds = elapsed;
            st.unloads += 1;
        }
        self.changed.notify_waiters();
        true
    }

    async fn run_load(&self, attempt: u64, cause: LoadCause) -> Result<(), BackendError> {
        let started = Instant::now();
        let res = self.factory.load(cause).await;
        let elapsed = started.elapsed().as_secs_f64();

        let mut st = self.inner.lock().unwrap();
        match res {
            Ok(backend) => {
                st.backend = Some(backend);
                st.state = ResidencyState::Loaded;
                st.last_use = Instant::now();
                st.last_load_seconds = elapsed;
                st.last_load_error = None;
                st.loads += 1;
                drop(st);
                self.changed.notify_waiters();
                Ok(())
            }
            Err(e) => {
                let msg = e.to_string();
                st.state = ResidencyState::Unloaded;
                st.failed_attempt = attempt;
                st.failed_error = msg.clone();
                st.last_load_error = Some(msg);
                drop(st);
                self.changed.notify_waiters();
                Err(e)
            }
        }
    }

    fn release_lease(&self, is_use: bool) {
        {
            let mut st = self.inner.lock().unwrap();
            st.leases = st.leases.saturating_sub(1);
            if is_use {
                st.use_leases = st.use_leases.saturating_sub(1);
                st.last_use = Instant::now();
            }
        }
        self.changed.notify_waiters();
    }
}
