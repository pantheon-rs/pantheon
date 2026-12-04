//! Serializes Mercury's calls into CasADi.
//!
//! CasADi keeps process-wide mutable state that building and dropping
//! symbolic and numeric matrices touch without synchronization: the
//! sparsity pattern cache and non-atomic reference counts on shared SX
//! nodes. Two threads calling into CasADi at once, even on unrelated graphs,
//! corrupt memory. Every Mercury path into CasADi holds this lock; compiled
//! code does not call CasADi and runs without it.

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::sync::{Mutex, MutexGuard, PoisonError};

static CASADI: Mutex<()> = Mutex::new(());

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
    static HELD: RefCell<Option<MutexGuard<'static, ()>>> = const { RefCell::new(None) };
}

/// Holds the process-wide CasADi lock until dropped. Reentrant on one
/// thread, so a traced model may evaluate or call functions, and traces may
/// nest.
pub(crate) struct CasadiLock {
    _thread_bound: PhantomData<*const ()>,
}

/// Acquires the CasADi lock, waiting for other threads to release it.
pub(crate) fn casadi_lock() -> CasadiLock {
    if DEPTH.get() == 0 {
        // A panic while holding the lock leaves CasADi's state as consistent
        // as CasADi leaves it; Mercury holds no invariant of its own here.
        let guard = CASADI.lock().unwrap_or_else(PoisonError::into_inner);
        HELD.with_borrow_mut(|held| *held = Some(guard));
    }
    DEPTH.set(DEPTH.get() + 1);
    CasadiLock {
        _thread_bound: PhantomData,
    }
}

impl Drop for CasadiLock {
    fn drop(&mut self) {
        let depth = DEPTH.get() - 1;
        DEPTH.set(depth);
        if depth == 0 {
            // Take the guard out first so the mutex is released outside the
            // thread-local borrow.
            let guard = HELD.with_borrow_mut(Option::take);
            drop(guard);
        }
    }
}
