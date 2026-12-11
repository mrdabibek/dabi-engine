//! Dabi Engine job system (Tier 1): a scoped, reusable thread pool.
//!
//! # Scope of this slice (v1)
//!
//! Master spec §5 calls for a job system with scoped work stealing on
//! capable native targets, a dependency DAG, read/write `AccessSets` with
//! conflict detection, cancellation, and completion/error propagation,
//! avoiding global locks and arbitrary thread creation.
//!
//! This first slice delivers the foundation those features build on:
//! a fixed set of reusable worker threads (spawned once at construction,
//! never per job) plus structured scopes with cooperative cancellation
//! and panic/error propagation through handles. It deliberately does
//! **not** yet implement work stealing (workers pull from one shared
//! queue), a dependency DAG, or `AccessSets` — those are future slices.
//!
//! # Semantics
//!
//! - [`JobPool::scope`] is a structured scope: it returns only after
//!   every task spawned in it has finished, even if the closure panics
//!   (the panic is re-raised after the wait).
//! - [`Scope::spawn`] returns a [`JobHandle`]. `join()` is the only
//!   error channel: a panicking task yields `Err(JobError::Panicked)`
//!   (the panic payload is dropped in v1).
//! - Dropping a handle without joining **detaches** the task: it still
//!   runs to completion, the scope still waits for it, but its result —
//!   and any panic — is discarded. Joining is the only way to observe
//!   failures.
//! - [`Scope::spawn_cancellable`] hands the task a clone of the scope's
//!   [`JobToken`]; cancellation is cooperative, tasks must poll
//!   `is_cancelled()`.
//! - After [`JobPool::shutdown`], spawning executes the task inline on
//!   the calling thread and returns an already-completed handle.
//! - A task may spawn into the same pool via a cloned [`JobPool`], but
//!   if every worker blocks joining subtasks queued behind them the
//!   pool deadlocks (no work stealing in v1). Keep at least one worker
//!   free or join from outside a task.
//!
//! # Contention note (v1)
//!
//! Workers share one queue behind `Arc<Mutex<mpsc::Receiver<Job>>>`:
//! only one worker can be blocked in `recv` at a time, so dispatch
//! contends on that mutex. Task *execution* never happens under the
//! lock, and submission serializes briefly on the sender lock. This is
//! the standard safe pool shape; a work-stealing deque replaces it in a
//! later slice.

#![forbid(unsafe_code)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{
    Arc, Condvar, Mutex, MutexGuard,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread::{self, JoinHandle, ThreadId};

/// A unit of work executed by a pool worker: a one-shot task that
/// captures its own completion slot and scope bookkeeping.
pub type Job = Box<dyn FnOnce() + Send + 'static>;

/// Errors reported by [`JobPool`] and [`JobHandle::join`].
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum JobError {
    /// `JobPool::new` was called with zero workers.
    #[error("worker count must be at least 1")]
    InvalidWorkerCount,

    /// The job panicked. The panic payload is dropped (v1 limitation);
    /// the worker thread survives and the pool stays usable. A panic in
    /// a detached (never joined) job is swallowed at scope end.
    #[error("job panicked (payload not retained in v1)")]
    Panicked,

    /// The operating system refused to spawn a worker thread.
    #[error("failed to spawn worker thread: {0}")]
    WorkerSpawnFailed(String),
}

/// Cooperative cancellation token for a [`Scope`].
///
/// Cheap to clone. [`cancel`](JobToken::cancel) is idempotent and
/// one-way: once cancelled, every clone observes it. Cancellation never
/// interrupts a running task by force; long tasks must poll
/// [`is_cancelled`](JobToken::is_cancelled).
#[derive(Clone, Debug, Default)]
pub struct JobToken {
    cancelled: Arc<AtomicBool>,
}

impl JobToken {
    /// Marks the token cancelled. All clones observe it immediately.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Whether [`cancel`](JobToken::cancel) has been called on any clone.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// Handle to a spawned job's outcome.
///
/// Dropping the handle without [`join`](JobHandle::join) detaches the
/// job: it runs to completion (the enclosing scope still waits for it)
/// but its result and any panic are discarded.
#[must_use = "dropping a JobHandle detaches the job and discards its result; call join() to observe the outcome"]
pub struct JobHandle<T> {
    completion: Option<Arc<Completion<T>>>,
}

impl<T> JobHandle<T> {
    const fn from_completion(completion: Arc<Completion<T>>) -> Self {
        Self {
            completion: Some(completion),
        }
    }

    /// Blocks until the job finishes and returns its outcome.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::Panicked`] if the job panicked (payload
    /// dropped in v1).
    pub fn join(mut self) -> Result<T, JobError> {
        match self.completion.take() {
            Some(completion) => completion.take_waiting(),
            // Unreachable by construction: the slot is only ever taken
            // here, and `join` consumes `self`.
            None => Err(JobError::Panicked),
        }
    }
}

/// Structured scope created by [`JobPool::scope`].
///
/// Tasks spawned here are `'static` (they own everything they use);
/// the scope guarantees only that it does not return until they finish.
pub struct Scope<'pool> {
    pool: &'pool JobPool,
    tracker: Arc<Tracker>,
    token: JobToken,
}

impl Scope<'_> {
    /// Returns a clone of this scope's cancellation token.
    pub fn token(&self) -> JobToken {
        self.token.clone()
    }

    /// Spawns `task` on the pool and returns a handle to its outcome.
    ///
    /// After pool shutdown the task runs inline on the calling thread
    /// and the returned handle is already complete.
    pub fn spawn<F, T>(&self, task: F) -> JobHandle<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        self.submit(task)
    }

    /// Like [`spawn`](Scope::spawn), but the task receives a clone of
    /// this scope's [`JobToken`] so it can poll for cancellation
    /// cooperatively.
    pub fn spawn_cancellable<F, T>(&self, task: F) -> JobHandle<T>
    where
        F: FnOnce(JobToken) -> T + Send + 'static,
        T: Send + 'static,
    {
        let token = self.token.clone();
        self.submit(move || task(token))
    }

    fn submit<F, T>(&self, task: F) -> JobHandle<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        let completion = Arc::new(Completion::new());
        // Hold the sender lock across the send so `shutdown` cannot
        // take the sender (and try to join workers) in the window
        // between checking availability and enqueueing. The send is
        // non-blocking (unbounded channel), so the lock is held only
        // briefly; task execution never happens under it except for
        // the inline fallback below, which runs after the lock drops.
        let recovered: Option<Job>;
        {
            let sender_guard = lock(&self.pool.shared.sender);
            match sender_guard.as_ref() {
                None => {
                    drop(sender_guard);
                    completion.complete(run_task(task));
                    return JobHandle::from_completion(completion);
                }
                Some(sender) => {
                    self.tracker.inc();
                    let completion_for_job = Arc::clone(&completion);
                    let tracker_for_job = Arc::clone(&self.tracker);
                    let job: Job = Box::new(move || {
                        completion_for_job.complete(run_task(task));
                        tracker_for_job.dec();
                    });
                    match sender.send(job) {
                        Ok(()) => return JobHandle::from_completion(completion),
                        Err(error) => recovered = Some(error.0),
                    }
                }
            }
        }
        // The channel was closed while the sender lock was held (only
        // possible if every receiver vanished). Run the recovered job
        // inline, now that the sender lock is released.
        if let Some(job) = recovered {
            job();
        }
        JobHandle::from_completion(completion)
    }
}

/// Runs a task, converting a panic into [`JobError::Panicked`].
fn run_task<F, T>(task: F) -> Result<T, JobError>
where
    F: FnOnce() -> T,
{
    match catch_unwind(AssertUnwindSafe(task)) {
        Ok(value) => Ok(value),
        Err(_payload) => Err(JobError::Panicked),
    }
}

/// One task's outcome slot, shared between the worker and the handle.
struct Completion<T> {
    state: Mutex<Option<Result<T, JobError>>>,
    ready: Condvar,
}

impl<T> Completion<T> {
    const fn new() -> Self {
        Self {
            state: Mutex::new(None),
            ready: Condvar::new(),
        }
    }

    fn complete(&self, result: Result<T, JobError>) {
        {
            *lock(&self.state) = Some(result);
        }
        self.ready.notify_all();
    }

    fn take_waiting(&self) -> Result<T, JobError> {
        let mut guard = lock(&self.state);
        while guard.is_none() {
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        guard.take().unwrap_or_else(|| Err(JobError::Panicked))
    }
}

/// Counts a scope's in-flight tasks so `scope` can wait for all of them.
struct Tracker {
    pending: Mutex<usize>,
    empty: Condvar,
}

impl Tracker {
    const fn new() -> Self {
        Self {
            pending: Mutex::new(0),
            empty: Condvar::new(),
        }
    }

    fn inc(&self) {
        let mut guard = lock(&self.pending);
        *guard = guard.saturating_add(1);
    }

    fn dec(&self) {
        let became_empty = {
            let mut guard = lock(&self.pending);
            *guard = guard.saturating_sub(1);
            *guard == 0
        };
        if became_empty {
            self.empty.notify_all();
        }
    }

    fn wait_empty(&self) {
        let mut guard = lock(&self.pending);
        while *guard > 0 {
            guard = self
                .empty
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

struct PoolShared {
    receiver: Arc<Mutex<mpsc::Receiver<Job>>>,
    sender: Mutex<Option<mpsc::Sender<Job>>>,
    handles: Mutex<Vec<(ThreadId, JoinHandle<()>)>>,
    worker_count: usize,
}

impl PoolShared {
    fn shutdown_inner(&self) {
        let sender = lock(&self.sender).take();
        drop(sender);
        let handles = std::mem::take(&mut *lock(&self.handles));
        let current = thread::current().id();
        for (id, handle) in handles {
            if id == current {
                // `shutdown` called from a worker task: detaching our
                // own handle avoids self-join deadlock; this worker
                // exits after its current task when it sees the closed
                // channel.
                drop(handle);
            } else {
                match handle.join() {
                    Ok(()) => {}
                    Err(_payload) => {}
                }
            }
        }
    }

    fn is_shutdown(&self) -> bool {
        lock(&self.sender).is_none()
    }
}

impl Drop for PoolShared {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn worker_loop(receiver: &Arc<Mutex<mpsc::Receiver<Job>>>) {
    loop {
        let job = {
            let guard = lock(receiver);
            guard.recv().ok()
        };
        match job {
            Some(job) => job(),
            None => break,
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A reusable pool of worker threads with structured scopes.
///
/// Cloning is cheap (one `Arc`) and every clone shares the same
/// workers: shutting down through one clone shuts down all of them.
/// Workers are spawned by [`new`](JobPool::new) /
/// [`with_default_workers`](JobPool::with_default_workers) and live
/// until [`shutdown`](JobPool::shutdown) or the last clone is dropped.
#[derive(Clone)]
pub struct JobPool {
    shared: Arc<PoolShared>,
}

impl JobPool {
    /// Creates a pool with `worker_count` worker threads, spawned
    /// immediately.
    ///
    /// # Errors
    ///
    /// Returns [`JobError::InvalidWorkerCount`] for `worker_count == 0`,
    /// or [`JobError::WorkerSpawnFailed`] if the OS refuses a thread
    /// (already-spawned workers are shut down before returning).
    pub fn new(worker_count: usize) -> Result<Self, JobError> {
        if worker_count == 0 {
            return Err(JobError::InvalidWorkerCount);
        }
        let (sender, receiver) = mpsc::channel::<Job>();
        let shared = Arc::new(PoolShared {
            receiver: Arc::new(Mutex::new(receiver)),
            sender: Mutex::new(Some(sender)),
            handles: Mutex::new(Vec::new()),
            worker_count,
        });
        for index in 0..worker_count {
            let worker_receiver = Arc::clone(&shared.receiver);
            let spawned = thread::Builder::new()
                .name(format!("dabi_jobs-worker-{index}"))
                .spawn(move || worker_loop(&worker_receiver));
            match spawned {
                Ok(handle) => {
                    let id = handle.thread().id();
                    lock(&shared.handles).push((id, handle));
                }
                Err(error) => {
                    shared.shutdown_inner();
                    return Err(JobError::WorkerSpawnFailed(error.to_string()));
                }
            }
        }
        Ok(Self { shared })
    }

    /// Creates a pool sized from `std::thread::available_parallelism`,
    /// clamped to `1..=32`. Falls back to 1 worker if parallelism
    /// detection fails.
    ///
    /// # Panics
    ///
    /// Panics only if the OS cannot spawn even a single worker thread.
    pub fn with_default_workers() -> Self {
        let detected = thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .clamp(1, 32);
        Self::new(detected)
            .or_else(|_| Self::new(1))
            .expect("dabi_jobs: failed to spawn even one worker thread")
    }

    /// Number of worker threads this pool was created with.
    pub fn worker_count(&self) -> usize {
        self.shared.worker_count
    }

    /// Whether [`shutdown`](JobPool::shutdown) has been called.
    pub fn is_shutdown(&self) -> bool {
        self.shared.is_shutdown()
    }

    /// Runs `f` in a structured scope and returns its result.
    ///
    /// The scope waits for every spawned task before returning —
    /// including detached (never joined) tasks — even if `f` panics,
    /// in which case the panic propagates after the wait. Tasks
    /// spawned after [`shutdown`](JobPool::shutdown) run inline on the
    /// calling thread.
    ///
    /// # Examples
    ///
    /// ```
    /// use dabi_jobs::JobPool;
    ///
    /// let pool = JobPool::new(2).expect("workers spawn");
    /// let answer = pool.scope(|scope| {
    ///     let handle = scope.spawn(|| 20 + 22);
    ///     handle.join().unwrap_or_default()
    /// });
    /// assert_eq!(answer, 42);
    /// ```
    pub fn scope<R>(&self, f: impl FnOnce(&mut Scope<'_>) -> R) -> R {
        let tracker = Arc::new(Tracker::new());
        let mut scope = Scope {
            pool: self,
            tracker: Arc::clone(&tracker),
            token: JobToken::default(),
        };
        let result = catch_unwind(AssertUnwindSafe(|| f(&mut scope)));
        tracker.wait_empty();
        match result {
            Ok(value) => value,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    /// Shuts the pool down: drops the queue sender and joins every
    /// worker after it drains queued jobs.
    ///
    /// Idempotent; subsequent calls are no-ops. Affects all clones.
    /// After shutdown, [`scope`](JobPool::scope) still works — tasks
    /// run inline on the calling thread. Calling `shutdown` from a
    /// worker task detaches the calling worker instead of joining it.
    /// Dropping the last clone performs the same shutdown.
    pub fn shutdown(&self) {
        self.shared.shutdown_inner();
    }

    /// Alias for [`shutdown`](JobPool::shutdown).
    pub fn close(&self) {
        self.shared.shutdown_inner();
    }
}
