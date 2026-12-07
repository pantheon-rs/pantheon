//! Definite integrals, after Metis `quad`: adaptive Gauss-Kronrod on `f64`,
//! and a differentiable integral [`Function`] through CasADi's integrators.

use crate::error::{Error, Result};
use crate::quadrature::gauss_kronrod_15;
use crate::{Function, OdeOptions, Sym};

/// Tolerances and limits for [`quad`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadOptions {
    /// Absolute tolerance on the error estimate.
    pub abstol: f64,
    /// Relative tolerance on the error estimate.
    pub reltol: f64,
    /// Most subintervals before the integral fails.
    pub max_intervals: usize,
}

impl Default for QuadOptions {
    /// Metis' tolerances (`abstol = 1e-8`, `reltol = 1e-6`) and at most
    /// 1000 subintervals.
    fn default() -> Self {
        Self {
            abstol: 1e-8,
            reltol: 1e-6,
            max_intervals: 1000,
        }
    }
}

/// A converged integral from [`quad`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadResult {
    /// The integral.
    pub value: f64,
    /// The summed Gauss-Kronrod error estimates, within the tolerance.
    pub error: f64,
    /// Integrand evaluations.
    pub n_evals: usize,
    /// Subintervals in the final partition.
    pub n_intervals: usize,
}

/// One subinterval with its Kronrod estimate and its error estimate.
#[derive(Clone, Copy)]
struct Piece {
    lo: f64,
    hi: f64,
    value: f64,
    error: f64,
}

/// `∫_a^b f(x) dx` by adaptive Gauss-Kronrod 7/15: the subinterval with
/// the largest error estimate `|K15 - G7|` is bisected until the summed
/// estimate is within `max(abstol, reltol·|value|)`.
///
/// The nodes are interior, so integrable endpoint singularities such as
/// `1/√x` or `ln x` at 0 are handled by refinement toward the endpoint.
/// `b < a` gives the negative of `∫_b^a`; `a = b` gives 0.
///
/// ```
/// use mercury::quad::{QuadOptions, quad};
///
/// let r = quad(|x| x.sin(), 0.0, std::f64::consts::PI, &QuadOptions::default())?;
/// assert!((r.value - 2.0).abs() < 1e-12);
/// # Ok::<(), mercury::Error>(())
/// ```
///
/// # Errors
/// - [`Error::Invalid`] for non-finite limits, tolerances that are not
///   positive and finite (`abstol` may be zero), or a zero `max_intervals`.
/// - [`Error::Integration`] with `t` the abscissa concerned when the
///   integrand is non-finite there, or when the tolerance is not met within
///   `max_intervals` subintervals or before the worst one is too narrow to
///   bisect; no partial value is returned.
pub fn quad<F>(mut f: F, a: f64, b: f64, opts: &QuadOptions) -> Result<QuadResult>
where
    F: FnMut(f64) -> f64,
{
    let invalid = |what: &str| Err(Error::Invalid(format!("quad: {what}")));
    if !(a.is_finite() && b.is_finite()) {
        return invalid("limits must be finite");
    }
    let finite_tolerances = opts.reltol.is_finite() && opts.abstol.is_finite();
    if !(finite_tolerances && opts.reltol > 0.0 && opts.abstol >= 0.0) {
        return invalid("reltol must be positive and abstol non-negative, both finite");
    }
    if opts.max_intervals == 0 {
        return invalid("max_intervals must be positive");
    }
    if (b - a).abs() == 0.0 {
        return Ok(QuadResult {
            value: 0.0,
            error: 0.0,
            n_evals: 0,
            n_intervals: 0,
        });
    }

    let mut n_evals = 0;
    let mut gk = |lo: f64, hi: f64| -> Result<Piece> {
        let (nodes, kronrod, gauss) = gauss_kronrod_15();
        let (center, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
        let (mut kronrod_sum, mut gauss_sum) = (0.0, 0.0);
        for ((x, wk), wg) in nodes.iter().zip(kronrod).zip(gauss) {
            let at = half.mul_add(*x, center);
            let fx = f(at);
            n_evals += 1;
            if !fx.is_finite() {
                return Err(Error::Integration {
                    t: at,
                    reason: format!("the integrand is {fx}"),
                });
            }
            kronrod_sum = wk.mul_add(fx, kronrod_sum);
            gauss_sum = wg.mul_add(fx, gauss_sum);
        }
        Ok(Piece {
            lo,
            hi,
            value: kronrod_sum * half,
            error: ((kronrod_sum - gauss_sum) * half).abs(),
        })
    };

    let mut pieces = vec![gk(a, b)?];
    loop {
        let value: f64 = pieces.iter().map(|p| p.value).sum();
        let error: f64 = pieces.iter().map(|p| p.error).sum();
        if error <= opts.abstol.max(opts.reltol * value.abs()) {
            return Ok(QuadResult {
                value,
                error,
                n_evals,
                n_intervals: pieces.len(),
            });
        }
        let worst = pieces
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.error.total_cmp(&y.1.error))
            .map_or(0, |(i, _)| i);
        let Piece { lo, hi, .. } = pieces[worst];
        let mid = 0.5 * (lo + hi);
        let fail = |reason: String| Err(Error::Integration { t: mid, reason });
        if pieces.len() >= opts.max_intervals {
            return fail(format!(
                "error estimate {error:e} after {} subintervals",
                pieces.len()
            ));
        }
        // Halves narrower than this would round their outer nodes onto
        // the endpoints.
        let narrowest = 1e3 * f64::EPSILON * lo.abs().max(hi.abs());
        if (hi - lo).abs() < 2.0 * narrowest {
            return fail(format!(
                "error estimate {error:e} with the worst subinterval too narrow to bisect"
            ));
        }
        pieces[worst] = gk(lo, mid)?;
        pieces.push(gk(mid, hi)?);
    }
}

impl Function {
    /// `∫_a^b g(x, p) dx` as a function `(a, b[, p])`, differentiable in
    /// the limits and parameters.
    ///
    /// `integrand` takes a scalar `x` and optionally a column vector `p`,
    /// and returns the column vector `g` as its first output. The integral
    /// runs through [`Function::integrator`] over `s ∈ [0, 1]` with
    /// `x = a + (b - a) s`, so its sensitivities with respect to `a`, `b`
    /// and `p` come from the solver, and `∂/∂b = g(b, p)` (Leibniz). Unlike
    /// [`quad`] the solver evaluates the integrand at the endpoints, so it
    /// must be finite there.
    ///
    /// ```
    /// use mercury::{Function, OdeOptions};
    ///
    /// let g = Function::trace("g", &[("x", 1)], &["g"], |a| vec![vec![a[0][0] * a[0][0]]])?;
    /// let integral = Function::definite_integral("area", &g, &OdeOptions::default())?;
    /// let v = integral.eval(&[&[0.0], &[3.0]])?[0][0];
    /// assert!((v - 9.0).abs() < 1e-8);
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] for a bad name or an integrand that is not
    /// `(x)` or `(x, p)` with scalar `x` and column vectors `p` and `g`,
    /// or as [`Function::integrator`].
    pub fn definite_integral(name: &str, integrand: &Self, options: &OdeOptions) -> Result<Self> {
        let n_in = integrand.n_in();
        let column = |i: usize| integrand.input_shape(i).1 == 1;
        if !(1..=2).contains(&n_in)
            || integrand.n_out() == 0
            || integrand.input_shape(0) != (1, 1)
            || (n_in == 2 && !column(1))
            || integrand.output_shape(0).1 != 1
        {
            return Err(Error::Invalid(format!(
                "definite_integral '{name}': integrand '{}' must take a scalar x and optionally \
                 a column vector p, and return a column vector",
                integrand.name()
            )));
        }
        let n_out = integrand.output_shape(0).0;
        let n_param = if n_in == 2 { integrand.input_len(1) } else { 0 };
        let mut failure = None;

        // d acc / ds = (b - a) g(a + (b - a) s, p), with q = (a, b, p).
        let dynamics = Self::trace(
            &format!("{name}_rhs"),
            &[("s", 1), ("acc", n_out), ("q", 2 + n_param)],
            &["dacc"],
            |args| {
                let (s, q) = (args[0][0], &args[2]);
                let width = q[1] - q[0];
                let at = [q[0] + width * s];
                let mut call: Vec<&[Sym]> = vec![&at];
                if n_in == 2 {
                    call.push(&q[2..]);
                }
                match integrand.call(&call) {
                    Ok(mut out) => {
                        vec![out.swap_remove(0).into_iter().map(|g| g * width).collect()]
                    }
                    Err(e) => {
                        failure = Some(e);
                        vec![Vec::new()]
                    }
                }
            },
        );
        if let Some(e) = failure.take() {
            return Err(e);
        }
        let solve = Self::integrator(&format!("{name}_solve"), &dynamics?, 0.0, &[1.0], options)?;

        let mut inputs = vec![("a", 1), ("b", 1)];
        if n_in == 2 {
            inputs.push((integrand.input_names()[1].as_str(), n_param));
        }
        let integral = Self::trace(
            name,
            &inputs,
            &[integrand.output_names()[0].as_str()],
            |args| {
                let zero = vec![Sym::from(0.0); n_out];
                let mut q = vec![args[0][0], args[1][0]];
                if n_in == 2 {
                    q.extend_from_slice(&args[2]);
                }
                match solve.call(&[&zero, &q]) {
                    Ok(mut out) => vec![out.swap_remove(0)],
                    Err(e) => {
                        failure = Some(e);
                        vec![Vec::new()]
                    }
                }
            },
        );
        if let Some(e) = failure {
            return Err(e);
        }
        integral
    }
}
