//! Integration tests for the `dabi_jobs` scoped thread pool (v1).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};

use dabi_jobs::{JobError, JobHandle, JobPool};

#[test]
fn parallel_map_sum_collected_via_handles() {
    let pool = JobPool::new(4).expect("pool");
    let data: Arc<Vec<i64>> = Arc::new((0..800).collect());
    let mut total: i64 = 0;
    let results = pool.scope(|scope| {
        let mut handles: Vec<JobHandle<i64>> = Vec::new();
        for chunk in data.chunks(100) {
            let chunk: Vec<i64> = chunk.to_vec();
            handles.push(scope.spawn(move || chunk.iter().sum()));
        }
        handles
    });
    assert_eq!(results.len(), 8);
    // Chunk k holds 100k..100k+100, summing to 10000*k + 4950.
    let expected: Vec<i64> = vec![
        4_950, 14_950, 24_950, 34_950, 44_950, 54_950, 64_950, 74_950,
    ];
    for (handle, expected_sum) in results.into_iter().zip(expected) {
        let sum = handle.join().expect("chunk job");
        assert_eq!(sum, expected_sum);
        total += sum;
    }
    assert_eq!(total, 319_600);
}

#[test]
fn pool_reused_across_sequential_scopes() {
    let pool = JobPool::new(3).expect("pool");
    for iteration in 0..3_usize {
        let base = iteration * 100;
        let pair = pool.scope(|scope| {
            let first = scope.spawn(move || base + 1);
            let second = scope.spawn(move || base + 2);
            (first, second)
        });
        assert_eq!(pair.0.join(), Ok(base + 1));
        assert_eq!(pair.1.join(), Ok(base + 2));
    }
}

#[test]
fn panic_join_is_err_and_pool_survives() {
    let pool = JobPool::new(2).expect("pool");
    let handle = pool.scope(|scope| scope.spawn(|| panic!("boom in task")));
    assert!(matches!(handle.join(), Err(JobError::Panicked)));

    // The worker that panicked must survive (pool stays usable).
    let afterwards = pool.scope(|scope| scope.spawn(|| 7_i32));
    assert_eq!(afterwards.join(), Ok(7));
}

#[test]
fn scope_waits_for_detached_task_and_swallows_its_panic() {
    let pool = JobPool::new(2).expect("pool");

    // Detached success: dropping the handle discards the result but
    // the scope still waits for the side effect.
    let flag = Arc::new(AtomicBool::new(false));
    let task_flag = Arc::clone(&flag);
    let started = Instant::now();
    pool.scope(|scope| {
        let handle = scope.spawn(move || {
            thread::sleep(Duration::from_millis(50));
            task_flag.store(true, Ordering::SeqCst);
        });
        drop(handle);
    });
    assert!(
        flag.load(Ordering::SeqCst),
        "scope returned before task ran"
    );
    assert!(
        started.elapsed() >= Duration::from_millis(30),
        "scope returned suspiciously early: {:?}",
        started.elapsed()
    );

    // Detached panic: swallowed at scope end (documented v1 limitation,
    // join is the only error channel), pool stays usable.
    pool.scope(|scope| {
        let handle = scope.spawn(|| panic!("detached boom"));
        drop(handle);
    });
    let afterwards = pool.scope(|scope| scope.spawn(|| 9_i32));
    assert_eq!(afterwards.join(), Ok(9));
}

#[test]
fn cancellation_is_observed_cooperatively() {
    let pool = JobPool::new(2).expect("pool");
    let started = Instant::now();
    let handle = pool.scope(|scope| {
        let token = scope.token();
        assert!(!token.is_cancelled());
        let handle = scope.spawn_cancellable(|task_token| {
            let mut iterations: u64 = 0;
            loop {
                // Increment before sleeping/checking so a token that was
                // cancelled before this task started still yields >= 1.
                iterations += 1;
                if iterations >= 200 {
                    break; // safety bound (~1s)
                }
                thread::sleep(Duration::from_millis(5));
                if task_token.is_cancelled() {
                    break;
                }
            }
            iterations
        });
        token.cancel();
        assert!(token.is_cancelled());
        handle
    });
    let iterations = handle.join().expect("cancellable job");
    assert!(iterations >= 1, "task never ran: {iterations}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "cancellation too slow: {:?}",
        started.elapsed()
    );
}

#[test]
fn invalid_worker_count_and_default_workers() {
    assert!(matches!(JobPool::new(0), Err(JobError::InvalidWorkerCount)));
    let pool = JobPool::new(3).expect("pool");
    assert_eq!(pool.worker_count(), 3);

    let default_pool = JobPool::with_default_workers();
    assert!(default_pool.worker_count() >= 1);
    assert!(default_pool.worker_count() <= 32);
    let value = default_pool.scope(|scope| scope.spawn(|| 1_i32));
    assert_eq!(value.join(), Ok(1));
}

#[test]
fn shutdown_is_idempotent_and_later_spawns_run_inline() {
    let pool = JobPool::new(2).expect("pool");
    let before = pool.scope(|scope| scope.spawn(|| 5_i32));
    assert_eq!(before.join(), Ok(5));
    assert!(!pool.is_shutdown());

    pool.shutdown();
    assert!(pool.is_shutdown());
    pool.shutdown(); // second call is a no-op
    pool.close(); // alias is likewise idempotent
    assert!(pool.is_shutdown());

    // Clones share the shutdown state.
    let clone = pool.clone();
    assert!(clone.is_shutdown());

    // Spawning after shutdown runs the task inline on this thread.
    let main_thread = thread::current().id();
    let (id_handle, value_handle) = pool.scope(|scope| {
        let id_handle = scope.spawn(|| thread::current().id());
        let value_handle = scope.spawn(|| 11_i32);
        (id_handle, value_handle)
    });
    assert_eq!(id_handle.join(), Ok(main_thread));
    assert_eq!(value_handle.join(), Ok(11));

    // Cancellable inline tasks still receive the scope token.
    let observed = pool.scope(|scope| {
        let token = scope.token();
        token.cancel();
        scope.spawn_cancellable(|task_token| task_token.is_cancelled())
    });
    assert_eq!(observed.join(), Ok(true));
}

#[test]
fn nested_spawn_from_task_with_cloned_pool_completes() {
    // Pool of 2: one worker runs the outer task, the other is free for
    // the inner scope. (With a single worker this would deadlock —
    // documented v1 hazard.)
    let pool = JobPool::new(2).expect("pool");
    let nested_pool = pool.clone();
    let outer = pool.scope(|scope| {
        scope.spawn(move || {
            nested_pool.scope(|inner| {
                let inner_handle = inner.spawn(|| 21_i32);
                inner_handle.join().expect("inner job")
            })
        })
    });
    assert_eq!(outer.join(), Ok(21));
}

#[test]
fn scope_closure_panic_waits_for_tasks_then_propagates() {
    let pool = JobPool::new(2).expect("pool");
    let flag = Arc::new(AtomicBool::new(false));
    let task_flag = Arc::clone(&flag);

    let result = catch_unwind(AssertUnwindSafe(|| {
        pool.scope(|scope| {
            let _handle = scope.spawn(move || {
                thread::sleep(Duration::from_millis(30));
                task_flag.store(true, Ordering::SeqCst);
            });
            panic!("closure boom");
        });
    }));
    assert!(result.is_err(), "closure panic must propagate out of scope");
    assert!(
        flag.load(Ordering::SeqCst),
        "scope must wait for spawned tasks even when the closure panics"
    );

    let afterwards = pool.scope(|scope| scope.spawn(|| 3_i32));
    assert_eq!(afterwards.join(), Ok(3));
}

#[test]
fn token_defaults_uncancelled_and_cancel_is_idempotent() {
    let pool = JobPool::new(1).expect("pool");
    pool.scope(|scope| {
        let token = scope.token();
        assert!(!token.is_cancelled());
        token.cancel();
        token.cancel();
        assert!(token.is_cancelled());
        let clone = token.clone();
        assert!(clone.is_cancelled());
    });
}
