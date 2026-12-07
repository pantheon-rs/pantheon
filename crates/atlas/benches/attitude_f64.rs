//! The `f64` lane of Atlas's attitude math and small dense linear
//! algebra: time per call and heap
//! allocations per call, counted by a wrapping global allocator. Flight code
//! must never allocate, so the bench fails if any call does. Run with
//! `cargo bench -p atlas --bench attitude_f64`.

// A counting global allocator needs `unsafe impl GlobalAlloc`; it forwards
// to the system allocator unchanged. Atlas's library forbids unsafe code.
#![allow(unsafe_code)]
#![allow(clippy::many_single_char_names)] // q, v, m and e mirror the math.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use atlas::Float;
use atlas::linalg::{Matrix3, SMatrix, Vector3, eig_symmetric, solve};
use atlas::quaternion::{Quaternion, slerp};
use atlas::spacing::linspace;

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

/// One attitude step and the conversions a navigation or guidance loop
/// makes: compose, rotate, to and from a rotation matrix, Euler angles,
/// rotation vector and slerp.
fn attitude_step<T: Float>(q: &Quaternion<T>, omega: &Vector3<T>, v: &Vector3<T>) -> Quaternion<T> {
    let dt = T::from(0.01);
    let next = *q * Quaternion::from_rotation_vector(&(omega * dt));
    let m = next.to_rotation_matrix();
    let back = Quaternion::from_rotation_matrix(&m);
    let e = back.to_euler();
    let rebuilt = Quaternion::from_euler(e[0], e[1], e[2]);
    let w = rebuilt.rotate(v);
    let nudge = Quaternion::from_rotation_vector(&(w * T::from(1e-9)));
    slerp(&next, &(next * nudge), T::from(0.5))
}

/// Runs `f` `calls` times; returns ns per call and allocations made.
fn measure(calls: u32, mut f: impl FnMut()) -> (f64, u64) {
    let before = ALLOCATIONS.with(Cell::get);
    let t = Instant::now();
    for _ in 0..calls {
        f();
    }
    let ns = t.elapsed().as_secs_f64() * 1e9 / f64::from(calls);
    (ns, ALLOCATIONS.with(Cell::get) - before)
}

fn report(name: &str, calls: u32, (ns, allocations): (f64, u64)) {
    println!("{name:<32} {ns:>8.1} ns/call {allocations:>6} allocations in {calls} calls");
    assert_eq!(allocations, 0, "{name}: the f64 lane must not allocate");
}

fn main() {
    let (omega, v) = (Vector3::new(0.1, -0.2, 0.3), Vector3::new(1.0, 2.0, 3.0));
    let mut q = Quaternion::identity();
    let calls = 1_000_000;
    report(
        "attitude step and conversions",
        calls,
        measure(calls, || q = attitude_step(black_box(&q), &omega, &v)),
    );
    black_box(q);

    let mut grid = [0.0; 64];
    let calls = 100_000;
    report(
        "linspace into 64 points",
        calls,
        measure(calls, || {
            linspace(black_box(0.0), black_box(1.0), black_box(&mut grid[..])).ok();
        }),
    );
    black_box(grid);

    let inertia = Matrix3::new(3.0, 0.1, -0.2, 0.1, 2.0, 0.05, -0.2, 0.05, 1.0);
    let calls = 100_000;
    report(
        "3x3 solve",
        calls,
        measure(calls, || {
            black_box(solve(black_box(&inertia), black_box(&v)).ok());
        }),
    );
    report(
        "3x3 symmetric eigen",
        calls,
        measure(calls, || {
            black_box(eig_symmetric(black_box(&inertia)).ok());
        }),
    );
    let covariance = SMatrix::<f64, 9, 9>::from_fn(|i, j| {
        let d = f64::from(u8::try_from(i.abs_diff(j)).unwrap_or(u8::MAX));
        Float::exp(-d)
    });
    let calls = 10_000;
    report(
        "9x9 symmetric eigen",
        calls,
        measure(calls, || {
            black_box(eig_symmetric(black_box(&covariance)).ok());
        }),
    );
}
