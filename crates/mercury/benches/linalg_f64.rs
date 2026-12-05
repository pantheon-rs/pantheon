//! The `f64` lane of nalgebra fixed-size model code: time per call and heap
//! allocations per call, counted by a wrapping global allocator. Run with
//! `cargo bench -p mercury --bench linalg_f64`.

// A counting global allocator needs `unsafe impl GlobalAlloc`; it forwards
// to the system allocator unchanged.
#![allow(unsafe_code)]
#![allow(clippy::many_single_char_names)] // Short math names mirror the model.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use mercury::Scalar;
use mercury::linalg::{Matrix3, Vector3, normalize};

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: forwards every call to `System` unchanged; the counter is a
// thread-local `Cell` that never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// One attitude and translation step: mat-vec, mat-mat, cross, component
/// ops and normalize, the operations rigid-body models use.
fn step<T: Scalar>(
    r: &Matrix3<T>,
    p: &Vector3<T>,
    v: &Vector3<T>,
    w: &Vector3<T>,
) -> (Matrix3<T>, Vector3<T>) {
    let dt = T::from(0.01);
    let z = T::zero();
    let skew = Matrix3::new(z, -w.z, w.y, w.z, z, -w.x, -w.y, w.x, z);
    let r = r + r * skew * dt;
    let r = Matrix3::from_columns(&[
        normalize(&r.column(0).into_owned()),
        normalize(&r.column(1).into_owned()),
        normalize(&r.column(2).into_owned()),
    ]);
    let a = w
        .cross(v)
        .component_mul(&Vector3::new(T::from(0.5), T::from(0.8), T::from(1.1)));
    (r, p + (r * v + a) * dt)
}

fn main() {
    let (mut r, mut p) = (Matrix3::<f64>::identity(), Vector3::zeros());
    let (v, w) = (Vector3::new(10.0, 0.0, 0.5), Vector3::new(0.1, -0.2, 0.3));
    let calls: u32 = 1_000_000;

    let before = ALLOCATIONS.with(Cell::get);
    let t = Instant::now();
    for _ in 0..calls {
        (r, p) = step(black_box(&r), black_box(&p), &v, &w);
    }
    let ns = t.elapsed().as_secs_f64() * 1e9 / f64::from(calls);
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    black_box((r, p));

    println!(
        "{:<32} {:>8.1} ns/call {:>6} allocations in {calls} calls",
        "nalgebra f64 rigid-body step", ns, allocations
    );
    assert_eq!(allocations, 0, "the f64 lane must not allocate");
}
