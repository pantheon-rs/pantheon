//! Per-call cost of each evaluation path on the 100-step flight model.
//! Run with `cargo bench -p mercury`. Medians of 7 batches, warm.

#![allow(clippy::many_single_char_names)] // Short math names mirror the model.

use std::hint::black_box;
use std::time::Instant;

use mercury::{Function, Scalar};

fn flight<T: Scalar>(h0: T, v0: T, mass: T, thrust: T) -> [T; 2] {
    let dt = 0.01;
    let (mut h, mut v) = (h0, v0);
    for _ in 0..100 {
        let drag = v * (v * v + 1e-6).sqrt() * 0.05;
        let a = (thrust - drag) / mass - 9.806_65;
        h = h + v * dt;
        v = v + a * dt;
    }
    [h, v]
}

fn median_us(iters: u32, mut f: impl FnMut()) -> f64 {
    for _ in 0..iters / 10 {
        f();
    }
    let mut batches: Vec<f64> = (0..7)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..iters {
                f();
            }
            t.elapsed().as_secs_f64() * 1e6 / f64::from(iters)
        })
        .collect();
    batches.sort_by(f64::total_cmp);
    batches[3]
}

fn main() -> mercury::Result<()> {
    let p = [100.0, 3.0, 2.0, 30.0];
    let t = Instant::now();
    let f = Function::trace("flight", &[("x", 4)], &["y"], |x| {
        let x = &x[0];
        vec![flight(x[0], x[1], x[2], x[3]).to_vec()]
    })?;
    let j = f.jacobian(0, 0)?;
    let trace_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let mut cf = f.compile()?;
    let mut cj = j.compile()?;
    let compile_ms = t.elapsed().as_secs_f64() * 1e3;

    let rows = [
        (
            "native f64 primal",
            median_us(20_000, || {
                black_box(flight(black_box(p[0]), p[1], p[2], p[3]));
            }),
        ),
        (
            "VM primal (eval)",
            median_us(2_000, || {
                black_box(f.eval(&[black_box(&p)]).unwrap());
            }),
        ),
        (
            "VM jacobian (eval)",
            median_us(2_000, || {
                black_box(j.eval(&[black_box(&p)]).unwrap());
            }),
        ),
        ("compiled primal (eval_into)", {
            let mut y = [0.0; 2];
            median_us(20_000, || {
                cf.eval_into(&[black_box(&p)], &mut [&mut y]).unwrap();
            })
        }),
        ("compiled jacobian (eval_into)", {
            let mut y = [0.0; 8];
            median_us(20_000, || {
                cj.eval_into(&[black_box(&p)], &mut [&mut y]).unwrap();
            })
        }),
    ];
    println!("trace + jacobian build: {trace_ms:.1} ms; compile both: {compile_ms:.0} ms");
    for (name, us) in rows {
        println!("{name:<32} {us:>8.3} us");
    }
    Ok(())
}
