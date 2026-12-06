//! Scattered-data RBF interpolation: exact at the data, accurate on held-out
//! points of smooth functions, native against traced, and differentiable.

#![allow(clippy::float_cmp)] // Clamped extrapolation returns the boundary value exactly.

use mercury::interp::{Extrapolation, Method};
use mercury::scattered::{Kernel, Rbf};
use mercury::testing::{Model, Options, Tolerance, assert_differentiable, assert_dual_mode};
use mercury::{Error, Function, Scalar, Sym};

const KERNELS: [Kernel; 5] = [
    Kernel::ThinPlateSpline,
    Kernel::Multiquadric { epsilon: 1.0 },
    Kernel::Gaussian { epsilon: 2.0 },
    Kernel::Linear,
    Kernel::Cubic,
];

fn fit(points: &[Vec<f64>], f: impl Fn(&[f64]) -> f64, kernel: Kernel) -> Rbf {
    let rows: Vec<&[f64]> = points.iter().map(Vec::as_slice).collect();
    let values: Vec<f64> = points.iter().map(|p| f(p)).collect();
    Rbf::fit(&rows, &values, kernel).unwrap()
}

/// Deterministic scattered points in the unit box (a Halton sequence).
fn halton(n: usize, dims: usize) -> Vec<Vec<f64>> {
    const BASES: [u32; 3] = [2, 3, 5];
    (1..=n)
        .map(|i| {
            BASES[..dims]
                .iter()
                .map(|&b| {
                    let (mut f, mut r, mut k) = (1.0, 0.0, u32::try_from(i).unwrap());
                    while k > 0 {
                        f /= f64::from(b);
                        r += f * f64::from(k % b);
                        k /= b;
                    }
                    r
                })
                .collect()
        })
        .collect()
}

fn smooth(p: &[f64]) -> f64 {
    (2.0 * p[0]).sin() + p.get(1).map_or(0.0, |y| (1.5 * y).cos())
}

#[test]
fn every_kernel_reproduces_the_data() {
    let points = halton(30, 2);
    for kernel in KERNELS {
        let rbf = fit(&points, smooth, kernel);
        for p in &points {
            let err = (rbf.eval(p).unwrap() - smooth(p)).abs();
            assert!(err < 1e-10, "{kernel:?} at {p:?}: error {err}");
        }
    }
}

/// The affine tail reproduces affine data everywhere, not only at the data
/// points (Metis's `Basic1D_Linear`, `Basic2D` and `Basic3D`, which only
/// came within 0.1 to 1.0).
#[test]
fn affine_data_is_reproduced_everywhere() {
    let affine = |p: &[f64]| {
        1.0 + 2.0 * p[0] - 0.5 * p.get(1).unwrap_or(&0.0) + 3.0 * p.get(2).unwrap_or(&0.0)
    };
    for dims in 1..=3 {
        let points = halton(12, dims);
        for kernel in KERNELS {
            let rbf = fit(&points, affine, kernel);
            for q in halton(40, dims).iter().skip(12) {
                let err = (rbf.eval(q).unwrap() - affine(q)).abs();
                assert!(err < 1e-9, "{dims}-D {kernel:?} at {q:?}: error {err}");
            }
        }
    }
}

/// Held-out accuracy on a smooth 2-D function: fit on 60 points, check on
/// 200 others inside their hull.
#[test]
fn smooth_function_recovered_on_held_out_points() {
    let all = halton(260, 2);
    let (train, test) = all.split_at(60);
    for (kernel, bound) in [
        (Kernel::ThinPlateSpline, 1e-2),
        (Kernel::Cubic, 1e-2),
        (Kernel::Multiquadric { epsilon: 1.0 }, 1e-3),
        (Kernel::Linear, 5e-2),
    ] {
        let rbf = fit(train, smooth, kernel);
        let worst = test
            .iter()
            .filter(|q| q.iter().all(|&c| (0.1..=0.9).contains(&c)))
            .map(|q| (rbf.eval(q).unwrap() - smooth(q)).abs())
            .fold(0.0, f64::max);
        assert!(
            worst < bound,
            "{kernel:?}: max held-out error {worst} >= {bound}"
        );
    }
}

/// Metis `Basic1D` and `ReconstructionError`: resampled onto a grid.
#[test]
fn resampled_grid_tracks_the_fit() {
    let xs = [0.0, 0.3, 0.7, 1.2, 1.8, 2.5, 3.1, 3.6, 4.2, 5.0];
    let points: Vec<Vec<f64>> = xs.iter().map(|&x| vec![x]).collect();
    let rbf = fit(&points, |p| p[0] * p[0], Kernel::ThinPlateSpline);
    let grid = rbf.resample_uniform(50, Method::Linear).unwrap();
    assert_eq!(grid.interpolator.dims(), 1);
    assert!((grid.interpolator.eval(&[2.0]).unwrap() - 4.0).abs() < 0.05);
    assert!((grid.interpolator.eval(&[3.0]).unwrap() - 9.0).abs() < 0.05);
    assert!(
        grid.reconstruction_error < 0.02,
        "{}",
        grid.reconstruction_error
    );

    let points: Vec<Vec<f64>> = (0..20).map(|i| vec![f64::from(i) * 0.5]).collect();
    let rbf = fit(&points, |p| p[0].sin(), Kernel::ThinPlateSpline);
    let fine = rbf.resample_uniform(100, Method::Linear).unwrap();
    let coarse = rbf.resample_uniform(10, Method::Linear).unwrap();
    assert!(
        fine.reconstruction_error < 1e-3,
        "{}",
        fine.reconstruction_error
    );
    assert!(coarse.reconstruction_error > fine.reconstruction_error);
}

/// Metis `ExplicitGrid` and `Extrapolation`: a given grid, clamped outside.
#[test]
fn explicit_grids_and_extrapolation() {
    let points = halton(20, 2);
    let rbf = fit(&points, smooth, Kernel::ThinPlateSpline);
    let grid: Vec<f64> = (0..=10).map(|i| f64::from(i) / 10.0).collect();
    let resampled = rbf
        .resample(vec![grid.clone(), grid], Method::Hermite)
        .unwrap();
    let t = &resampled.interpolator;
    assert!((t.eval(&[0.5, 0.5]).unwrap() - smooth(&[0.5, 0.5])).abs() < 1e-2);
    assert_eq!(t.eval(&[2.0, 0.5]).unwrap(), t.eval(&[1.0, 0.5]).unwrap());
    let linear = t.clone().with_extrapolation(Extrapolation::Clamp).unwrap();
    assert_eq!(
        linear.eval(&[-1.0, 0.0]).unwrap(),
        linear.eval(&[0.0, 0.0]).unwrap()
    );
}

/// Metis `ConstantFunction` and `FewPoints`.
#[test]
fn constant_data_and_few_points() {
    let points: Vec<Vec<f64>> = (0..5).map(|i| vec![f64::from(i)]).collect();
    let rbf = fit(&points, |_| 3.5, Kernel::ThinPlateSpline);
    for x in [0.25, 1.7, 3.9] {
        assert!((rbf.eval(&[x]).unwrap() - 3.5).abs() < 1e-12);
    }
    let few = [vec![0.0], vec![1.0], vec![2.0]];
    for kernel in KERNELS {
        let rbf = fit(&few, |p| p[0] * p[0], kernel);
        assert!(
            (rbf.eval(&[1.0]).unwrap() - 1.0).abs() < 1e-12,
            "{kernel:?}"
        );
    }
}

struct Direct(Rbf);
impl Model for Direct {
    fn eval<T: Scalar>(&self, x: &[T]) -> Vec<T> {
        vec![self.0.eval(x).unwrap()]
    }
}

/// Metis `SymbolicEvaluation`, `SymbolicEvaluation2D` and
/// `SymbolicGradient`: the direct fit traces, agrees with `f64`, and its
/// derivative matches finite differences away from the data points.
#[test]
fn direct_evaluation_traces_and_differentiates() {
    let points = halton(25, 2);
    let queries: [&[f64]; 4] = [&[0.31, 0.47], &[0.72, 0.18], &[0.05, 0.93], &[1.4, -0.2]];
    let exact = Options {
        values: Tolerance {
            abs: 1e-14,
            rel: 1e-14,
        },
        ..Options::default()
    };
    for kernel in KERNELS {
        let m = Direct(fit(&points, smooth, kernel));
        assert_dual_mode(&m, &queries, &exact);
        assert_differentiable(&m, &queries, &Options::default());
    }
}

/// At a data point every kernel but Linear has a finite traced gradient.
#[test]
fn gradient_is_finite_at_the_data_points() {
    let points = halton(10, 2);
    for kernel in [
        Kernel::ThinPlateSpline,
        Kernel::Cubic,
        Kernel::Gaussian { epsilon: 1.0 },
    ] {
        let rbf = fit(&points, smooth, kernel);
        let f = Function::trace("rbf", &[("x", 2)], &["y"], |x| {
            vec![vec![rbf.eval(&x[0]).unwrap()]]
        })
        .unwrap();
        let g = f.gradient(0, 0).unwrap().eval(&[&points[3]]).unwrap();
        assert!(
            g[0].as_slice().iter().all(|v| v.is_finite()),
            "{kernel:?}: {:?}",
            g[0]
        );
    }
}

#[test]
fn resampled_table_traces_like_any_interpolator() {
    let rbf = fit(&halton(20, 2), smooth, Kernel::ThinPlateSpline);
    let t = rbf
        .resample_uniform(8, Method::Linear)
        .unwrap()
        .interpolator;
    let f = Function::trace("grid", &[("x", 2)], &["y"], |x| {
        vec![vec![t.eval::<Sym>(&x[0]).unwrap()]]
    })
    .unwrap();
    for q in [[0.3, 0.6], [0.9, 0.1]] {
        assert_eq!(
            f.eval(&[&q]).unwrap()[0][0].to_bits(),
            t.eval(&q).unwrap().to_bits()
        );
    }
}

#[test]
fn invalid_input_is_an_error() {
    let one: &[f64] = &[0.0];
    assert!(matches!(
        Rbf::fit(&[], &[], Kernel::Linear),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        Rbf::fit(&[one, one], &[1.0], Kernel::Linear),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        Rbf::fit(&[&[0.0, 1.0], one], &[1.0, 2.0], Kernel::Linear),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        Rbf::fit(&[&[]], &[1.0], Kernel::Linear),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        Rbf::fit(&[one, &[1.0]], &[1.0, f64::NAN], Kernel::Linear),
        Err(Error::Invalid(_))
    ));
    for epsilon in [0.0, -1.0, f64::INFINITY] {
        assert!(matches!(
            Rbf::fit(&[one, &[1.0]], &[1.0, 2.0], Kernel::Gaussian { epsilon }),
            Err(Error::Invalid(_))
        ));
    }
    // Repeated points, and too few points for the affine tail.
    let err = Rbf::fit(
        &[one, one, &[1.0]],
        &[1.0, 2.0, 3.0],
        Kernel::ThinPlateSpline,
    )
    .unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err}");
    let collinear: [&[f64]; 3] = [&[0.0, 0.0], &[1.0, 1.0], &[2.0, 2.0]];
    assert!(matches!(
        Rbf::fit(&collinear, &[0.0, 1.0, 2.0], Kernel::Cubic),
        Err(Error::Invalid(_))
    ));

    let rbf = Rbf::fit(&[one, &[1.0]], &[1.0, 2.0], Kernel::Linear).unwrap();
    assert!(matches!(rbf.eval(&[0.0, 1.0]), Err(Error::Shape { .. })));
    assert!(matches!(
        rbf.resample(vec![], Method::Linear),
        Err(Error::Shape { .. })
    ));
    assert!(matches!(
        rbf.resample_uniform(1, Method::Linear),
        Err(Error::Invalid(_))
    ));
}
