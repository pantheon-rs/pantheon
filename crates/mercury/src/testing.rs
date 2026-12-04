//! Test helpers for model code written against [`Scalar`]: check that a model
//! gives the same answer natively and traced, and that its CasADi Jacobian
//! matches central finite differences.
//!
//! Enabled by the `testing` feature. Crates that test their own models add
//! Mercury with it to their dev-dependencies:
//!
//! ```toml
//! [dev-dependencies]
//! mercury = { workspace = true, features = ["testing"] }
//! ```
//!
//! A [`Model`] maps a vector of scalars to a vector of scalars and is written
//! once, generically; [`model!`](crate::model) writes one from a closure-like
//! body. The `verify_*` functions return what they measured or a [`Failure`]
//! that names the failing point and shows both sides; the `assert_*` functions
//! panic with that message.
//!
//! ```
//! use mercury::testing::{Options, assert_differentiable};
//!
//! let hypot = mercury::model!(|x| vec![x[0].hypot(x[1])]);
//! assert_differentiable(&hypot, &[&[3.0, 4.0], &[1.0, 1.0]], &Options::default());
//! ```

use std::fmt;

use crate::{Error, Function, Matrix, Scalar};

/// Model code under test: a map from `x` to `y` written once over [`Scalar`].
///
/// Implement it for a struct to test a model with parameters; use
/// [`model!`](crate::model) for one that needs none. The harness calls `eval`
/// with `f64` for the native lane and finite differences, and with
/// [`Sym`](crate::Sym) once to trace it.
pub trait Model {
    /// Evaluates the model at `x`.
    fn eval<T: Scalar>(&self, x: &[T]) -> Vec<T>;
}

/// Writes a [`Model`](crate::testing::Model) from a closure-like body whose
/// argument is `&[T]` for a generic `T: Scalar`, and that returns `Vec<T>`.
///
/// The body may name the scalar type as `T`, for example `T::from(1.0)`. It
/// cannot capture variables; implement `Model` on a struct for that.
///
/// ```
/// let m = mercury::model!(|x| vec![x[0] * x[1], x[0].sin()]);
/// assert_eq!(mercury::testing::Model::eval(&m, &[2.0, 0.0]), vec![0.0, 2.0_f64.sin()]);
/// ```
#[macro_export]
macro_rules! model {
    (|$x:ident| $body:expr) => {{
        struct Model;
        impl $crate::testing::Model for Model {
            fn eval<T: $crate::Scalar>(&self, $x: &[T]) -> ::std::vec::Vec<T> {
                $body
            }
        }
        Model
    }};
}

/// Accepts `a` against reference `b` when `|a - b| <= abs + rel * scale`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    /// Absolute part.
    pub abs: f64,
    /// Relative part, scaled by the magnitude of the reference.
    pub rel: f64,
}

/// Tolerances and the finite-difference step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Native against traced values. The reference is the native value.
    pub values: Tolerance,
    /// CasADi Jacobian against finite differences. The scale is the larger
    /// magnitude of the two.
    pub jacobian: Tolerance,
    /// Central-difference step relative to `max(|x_j|, 1)`.
    pub fd_step: f64,
}

impl Default for Options {
    /// Values to `1e-12`, Jacobians to `1e-8` absolute plus `1e-5` relative,
    /// step `1e-6`.
    fn default() -> Self {
        Self {
            values: Tolerance {
                abs: 1e-12,
                rel: 1e-12,
            },
            jacobian: Tolerance {
                abs: 1e-8,
                rel: 1e-5,
            },
            fd_step: 1e-6,
        }
    }
}

/// Largest disagreement seen over all compared elements and points.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Agreement {
    /// Largest `|a - b|`.
    pub max_abs_error: f64,
    /// Largest `|a - b| / scale` over elements with a nonzero scale.
    pub max_rel_error: f64,
}

/// What [`verify_differentiable`] measured.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Differentiability {
    /// Native against traced values.
    pub values: Agreement,
    /// CasADi Jacobian against central finite differences.
    pub jacobian: Agreement,
}

/// Why a check failed. Its `Display` names the point and shows both sides.
#[derive(Clone, Debug, PartialEq)]
pub enum Failure {
    /// The check could not run: no points, points of different lengths, or
    /// a CasADi error while tracing or evaluating (with the point, if any).
    Error {
        /// The point being evaluated, if the error is tied to one.
        point: Option<Vec<f64>>,
        /// The underlying error.
        error: Error,
    },
    /// Native and traced outputs differ beyond [`Options::values`].
    Values {
        /// The input.
        point: Vec<f64>,
        /// Output of the `f64` lane.
        native: Vec<f64>,
        /// Output of the traced function on CasADi's virtual machine.
        traced: Vec<f64>,
        /// Index of the first element outside tolerance, or `None` if the
        /// lengths differ.
        worst: Option<usize>,
    },
    /// The CasADi Jacobian differs from central differences beyond
    /// [`Options::jacobian`].
    Jacobian {
        /// The input.
        point: Vec<f64>,
        /// Jacobian built by CasADi from the traced graph.
        analytic: Matrix,
        /// Central finite differences of the `f64` lane.
        finite_difference: Matrix,
        /// `(row, column)` of the first element outside tolerance.
        worst: (usize, usize),
    },
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error { point, error } => {
                f.write_str("could not run check")?;
                if let Some(p) = point {
                    write!(f, " at x = {p:?}")?;
                }
                write!(f, ": {error}")
            }
            Self::Values {
                point,
                native,
                traced,
                worst,
            } => {
                write!(f, "native and traced values differ at x = {point:?}: ")?;
                match worst {
                    Some(i) => write!(
                        f,
                        "y[{i}] native {:?} vs traced {:?}",
                        native[*i], traced[*i]
                    )?,
                    None => write!(
                        f,
                        "native gives {} outputs, traced {}",
                        native.len(),
                        traced.len()
                    )?,
                }
                write!(f, "\n  native: {native:?}\n  traced: {traced:?}")
            }
            Self::Jacobian {
                point,
                analytic,
                finite_difference,
                worst: (r, c),
            } => {
                write!(
                    f,
                    "Jacobian differs from finite differences at x = {point:?}: \
                     J[{r}, {c}] analytic {:?} vs finite difference {:?}",
                    analytic[(*r, *c)],
                    finite_difference[(*r, *c)],
                )?;
                write!(f, "\n  analytic:")?;
                write_matrix(f, analytic)?;
                write!(f, "\n  finite difference:")?;
                write_matrix(f, finite_difference)
            }
        }
    }
}

fn write_matrix(f: &mut fmt::Formatter<'_>, m: &Matrix) -> fmt::Result {
    for r in 0..m.rows() {
        let row: Vec<f64> = (0..m.cols()).map(|c| m[(r, c)]).collect();
        write!(f, "\n    {row:?}")?;
    }
    Ok(())
}

impl std::error::Error for Failure {}

/// Checks that `model` gives the same outputs on `f64` and traced through
/// CasADi's virtual machine at every point. NaN matches NaN and an infinity
/// matches only itself.
///
/// # Errors
/// The first failing point as [`Failure::Values`], or [`Failure::Error`] if
/// the check cannot run.
pub fn verify_dual_mode<M: Model>(
    model: &M,
    points: &[&[f64]],
    options: &Options,
) -> Result<Agreement, Failure> {
    let f = trace(model, points)?;
    dual_mode(model, &f, points, options)
}

/// Checks [`verify_dual_mode`], then that the Jacobian CasADi builds from
/// the traced graph matches central finite differences of the `f64` lane at
/// every point.
///
/// Pick points where the model is smooth: finite differences
/// across a kink or jump do not approximate a derivative. Any non-finite
/// Jacobian element fails.
///
/// # Errors
/// The first failing point as [`Failure::Values`] or [`Failure::Jacobian`],
/// or [`Failure::Error`] if the check cannot run.
pub fn verify_differentiable<M: Model>(
    model: &M,
    points: &[&[f64]],
    options: &Options,
) -> Result<Differentiability, Failure> {
    let f = trace(model, points)?;
    let values = dual_mode(model, &f, points, options)?;
    let jac = f
        .jacobian(0, 0)
        .map_err(|error| Failure::Error { point: None, error })?;
    let mut jacobian = Agreement::default();
    for &point in points {
        let analytic = jac
            .eval(&[point])
            .map_err(|error| at(point, error))?
            .swap_remove(0);
        let finite_difference =
            central_differences(model, point, options.fd_step).map_err(|error| at(point, error))?;
        let worst = compare(
            &mut jacobian,
            analytic.as_slice(),
            finite_difference.as_slice(),
            options.jacobian,
            |a, b| a.abs().max(b.abs()),
            true,
        );
        if let Some(i) = worst {
            return Err(Failure::Jacobian {
                point: point.to_vec(),
                worst: (i % analytic.rows(), i / analytic.rows()),
                analytic,
                finite_difference,
            });
        }
    }
    Ok(Differentiability { values, jacobian })
}

/// [`verify_dual_mode`], panicking with the failure's message.
///
/// # Panics
/// If the check fails.
#[track_caller]
pub fn assert_dual_mode<M: Model>(model: &M, points: &[&[f64]], options: &Options) -> Agreement {
    verify_dual_mode(model, points, options).unwrap_or_else(|failure| panic!("{failure}"))
}

/// [`verify_differentiable`], panicking with the failure's message.
///
/// # Panics
/// If the check fails.
#[track_caller]
pub fn assert_differentiable<M: Model>(
    model: &M,
    points: &[&[f64]],
    options: &Options,
) -> Differentiability {
    verify_differentiable(model, points, options).unwrap_or_else(|failure| panic!("{failure}"))
}

fn at(point: &[f64], error: Error) -> Failure {
    Failure::Error {
        point: Some(point.to_vec()),
        error,
    }
}

/// Traces `model` once with an input as long as every point.
fn trace<M: Model>(model: &M, points: &[&[f64]]) -> Result<Function, Failure> {
    let Some(first) = points.first() else {
        return Err(Failure::Error {
            point: None,
            error: Error::Invalid("no test points".to_owned()),
        });
    };
    let n = first.len();
    if let Some(p) = points.iter().find(|p| p.len() != n) {
        return Err(at(
            p,
            Error::Shape {
                what: "test point length".to_owned(),
                expected: n,
                got: p.len(),
            },
        ));
    }
    Function::trace("model", &[("x", n)], &["y"], |x| vec![model.eval(&x[0])])
        .map_err(|error| Failure::Error { point: None, error })
}

fn dual_mode<M: Model>(
    model: &M,
    f: &Function,
    points: &[&[f64]],
    options: &Options,
) -> Result<Agreement, Failure> {
    let mut agreement = Agreement::default();
    for &point in points {
        let native = model.eval(point);
        let traced = f
            .eval(&[point])
            .map_err(|error| at(point, error))?
            .swap_remove(0)
            .into_vec();
        let worst = if native.len() == traced.len() {
            compare(
                &mut agreement,
                &traced,
                &native,
                options.values,
                |_, native| native.abs(),
                false,
            )
        } else {
            Some(usize::MAX)
        };
        if let Some(i) = worst {
            return Err(Failure::Values {
                point: point.to_vec(),
                native,
                traced,
                worst: (i != usize::MAX).then_some(i),
            });
        }
    }
    Ok(agreement)
}

/// Accumulates the errors of `a` against `b` into `agreement` and returns the
/// first index outside `tolerance`. Non-finite pairs pass only if
/// `!require_finite` and they are the same value or both NaN.
fn compare(
    agreement: &mut Agreement,
    a: &[f64],
    b: &[f64],
    tolerance: Tolerance,
    scale: impl Fn(f64, f64) -> f64,
    require_finite: bool,
) -> Option<usize> {
    let mut first = None;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let ok = if x.is_finite() && y.is_finite() {
            let err = (x - y).abs();
            let s = scale(x, y);
            agreement.max_abs_error = agreement.max_abs_error.max(err);
            if s > 0.0 {
                agreement.max_rel_error = agreement.max_rel_error.max(err / s);
            }
            err <= tolerance.abs + tolerance.rel * s
        } else {
            #[allow(clippy::float_cmp)] // Infinities match only themselves.
            let same = x == y || (x.is_nan() && y.is_nan());
            if !same {
                agreement.max_abs_error = f64::INFINITY;
            }
            !require_finite && same
        };
        if !ok && first.is_none() {
            first = Some(i);
        }
    }
    first
}

/// Central differences of the `f64` lane, column by column, divided by the
/// step actually taken after rounding.
fn central_differences<M: Model>(model: &M, point: &[f64], step: f64) -> Result<Matrix, Error> {
    let rows = model.eval(point).len();
    let mut data = Vec::with_capacity(rows * point.len());
    let mut x = point.to_vec();
    for j in 0..point.len() {
        let h = step * point[j].abs().max(1.0);
        let (up, down) = (point[j] + h, point[j] - h);
        x[j] = up;
        let f_up = model.eval(&x);
        x[j] = down;
        let f_down = model.eval(&x);
        x[j] = point[j];
        for out in [&f_up, &f_down] {
            if out.len() != rows {
                return Err(Error::Shape {
                    what: format!("native outputs with input {j} perturbed"),
                    expected: rows,
                    got: out.len(),
                });
            }
        }
        data.extend(f_up.iter().zip(&f_down).map(|(u, d)| (u - d) / (up - down)));
    }
    Matrix::from_column_major(rows, point.len(), data)
}
