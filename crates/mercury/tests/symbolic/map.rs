//! `Function::map`, ported from the map cases of Metis
//! `tests/core/test_function.cpp`: every mode equals a loop of single
//! evaluations on the VM, compiled and inside a trace, and the mapped
//! Jacobian is block diagonal.

#![allow(clippy::float_cmp)] // Bit-for-bit agreement is the property under test.

use mercury::{Error, Function, Parallelization, Scalar as _};

const MODES: [Parallelization; 3] = [
    Parallelization::Serial,
    Parallelization::Parallel,
    Parallelization::Unroll,
];

/// `y = [sin(a0)·b, a0·a1 + b²]`, `z = a`ᵀ`m a` for a 2-vector `a`, scalar
/// `b` and 2x2 `m`.
fn model() -> Function {
    Function::trace_shaped(
        "f",
        &[("a", (2, 1)), ("b", (1, 1)), ("m", (2, 2))],
        &[("y", (2, 1)), ("z", (1, 1))],
        |x| {
            let (a, b, m) = (&x[0], x[1][0], &x[2]);
            let ma = [m[0] * a[0] + m[2] * a[1], m[1] * a[0] + m[3] * a[1]];
            vec![
                vec![a[0].sin() * b, a[0] * a[1] + b * b],
                vec![a[0] * ma[0] + a[1] * ma[1]],
            ]
        },
    )
    .unwrap()
}

const N: usize = 3;

/// Case `k` of each input.
fn case(k: usize) -> [Vec<f64>; 3] {
    let k = f64::from(u32::try_from(k).unwrap());
    [
        vec![0.3 + k, -1.2 * k],
        vec![2.0 - k],
        vec![1.0, 0.5 * k, -0.25, 2.0 + k],
    ]
}

/// The cases side by side, as the mapped function takes them.
fn batched() -> [Vec<f64>; 3] {
    let cases: Vec<[Vec<f64>; 3]> = (0..N).map(case).collect();
    std::array::from_fn(|i| cases.iter().flat_map(|c| c[i].clone()).collect())
}

/// A loop of single evaluations, outputs side by side.
fn looped(f: &Function) -> Vec<Vec<f64>> {
    let mut out = vec![Vec::new(); f.n_out()];
    for k in 0..N {
        let c = case(k);
        for (o, m) in out.iter_mut().zip(f.eval(&[&c[0], &c[1], &c[2]]).unwrap()) {
            o.extend(m.into_vec());
        }
    }
    out
}

#[test]
fn every_mode_equals_a_loop_of_single_evaluations() {
    let f = model();
    let want = looped(&f);
    let x = batched();
    let args = [x[0].as_slice(), &x[1], &x[2]];
    for mode in MODES {
        let g = f.map(N, mode).unwrap();
        assert_eq!(g.input_shape(0), (2, N));
        assert_eq!(g.input_shape(2), (2, 2 * N));
        assert_eq!(g.output_shape(0), (2, N));
        assert_eq!(g.output_shape(1), (1, N));
        assert_eq!(g.input_names(), f.input_names());
        let vm: Vec<Vec<f64>> = g
            .eval(&args)
            .unwrap()
            .into_iter()
            .map(mercury::Matrix::into_vec)
            .collect();
        assert_eq!(vm, want, "{mode:?} on the VM");
        let native: Vec<Vec<f64>> = g
            .compile()
            .unwrap()
            .eval(&args)
            .unwrap()
            .into_iter()
            .map(mercury::Matrix::into_vec)
            .collect();
        assert_eq!(native, want, "{mode:?} compiled");
        assert_eq!(g.call::<f64>(&args).unwrap(), want, "{mode:?} via call");
    }
}

#[test]
fn mapped_functions_compose_inside_a_trace() {
    let f = model();
    let x = batched();
    let args = [x[0].as_slice(), &x[1], &x[2]];
    for mode in MODES {
        let g = f.map(N, mode).unwrap();
        let outer = Function::trace(
            "outer",
            &[("a", 2 * N), ("b", N), ("m", 4 * N)],
            &["s"],
            |x| {
                let out = g.call(&[&x[0], &x[1], &x[2]]).unwrap();
                let total = out[1].iter().fold(out[0][0] * 0.0, |acc, &z| acc + z);
                vec![vec![total * 2.0]]
            },
        )
        .unwrap();
        let s = outer.eval(&args).unwrap()[0][0];
        let want: f64 = looped(&f)[1].iter().sum::<f64>() * 2.0;
        assert!((s - want).abs() < 1e-12, "{mode:?}: {s} vs {want}");
    }
}

#[test]
fn mapped_jacobian_is_block_diagonal() {
    let f = model();
    let x = batched();
    let args = [x[0].as_slice(), &x[1], &x[2]];
    for mode in MODES {
        let g = f.map(N, mode).unwrap();
        // dy/da: y is 2N, a is 2N; case k only sees its own 2x2 block.
        let jac = g.jacobian(0, 0).unwrap().eval(&args).unwrap().remove(0);
        for k in 0..N {
            let c = case(k);
            let single = f
                .jacobian(0, 0)
                .unwrap()
                .eval(&[&c[0], &c[1], &c[2]])
                .unwrap()
                .remove(0);
            for r in 0..2 * N {
                for col in 0..2 {
                    let want = if r / 2 == k {
                        single[(r % 2, col)]
                    } else {
                        0.0
                    };
                    assert_eq!(
                        jac[(r, 2 * k + col)],
                        want,
                        "{mode:?} ({r}, {})",
                        2 * k + col
                    );
                }
            }
        }
    }
}

#[test]
fn rejects_zero_cases() {
    assert!(matches!(
        model().map(0, Parallelization::Serial),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn a_mapped_function_maps_again() {
    let f = model();
    let g = f.map(N, Parallelization::Serial).unwrap();
    let h = g.map(2, Parallelization::Unroll).unwrap();
    assert_eq!(h.input_shape(0), (2, 2 * N));
    let x = batched();
    let twice = |v: &Vec<f64>| [v.clone(), v.clone()].concat();
    let out = h
        .eval(&[&twice(&x[0]), &twice(&x[1]), &twice(&x[2])])
        .unwrap();
    assert_eq!(out[1].as_slice(), twice(&looped(&f)[1]).as_slice());
}
