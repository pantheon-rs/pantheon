//! Numeric root finding for square nonlinear systems `F(x) = 0`, with
//! Newton globalization.
//!
//! The residual is a traced [`Function`] with one input `x` and one output
//! `F(x)` of the same length. [`RootSolver::new`] builds its Jacobian once;
//! each [`solve`](RootSolver::solve) then runs natively on `f64`.
//!
//! [`RootStrategy::Auto`] runs the stages in order until one converges, all
//! within one iteration budget, each starting where the previous one
//! stopped:
//!
//! 1. trust-region Newton (Levenberg-Marquardt damping),
//! 2. line-search Newton with Armijo backtracking (skipped when
//!    [`RootOptions::line_search`] is off),
//! 3. Broyden quasi-Newton updates with periodic exact Jacobians,
//! 4. pseudo-transient continuation (backward Euler on `x' = -F(x)` with a
//!    growing step).
//!
//! The [`RootReport`] records every stage. Non-convergence is
//! [`Error::NoConvergence`] carrying the report, whose `x` is the best
//! iterate found.
//!
//! ```
//! use mercury::Function;
//! use mercury::root::{RootOptions, RootSolver};
//!
//! // Rosenbrock's function as a root problem: (10 (x1 - x0²), 1 - x0).
//! let f = Function::trace("rosenbrock", &[("x", 2)], &["f"], |a| {
//!     let x = &a[0];
//!     vec![vec![(x[1] - x[0] * x[0]) * 10.0, 1.0 - x[0]]]
//! })?;
//! let report = RootSolver::new(&f, RootOptions::default())?.solve(&[-1.2, 1.0])?;
//! assert!((report.x[0] - 1.0).abs() < 1e-9 && (report.x[1] - 1.0).abs() < 1e-9);
//! # Ok::<(), mercury::Error>(())
//! ```

use std::fmt;

use nalgebra::{DMatrix, DVector};

use crate::{Error, Function, Result};

/// Which numeric method [`RootSolver::solve`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RootStrategy {
    /// Every stage in turn until one converges; see the [module docs](self).
    #[default]
    Auto,
    /// Only trust-region (Levenberg-Marquardt) Newton.
    TrustRegionNewton,
    /// Only exact-Jacobian Newton with backtracking line search.
    LineSearchNewton,
    /// Only Broyden updates after an exact Jacobian.
    QuasiNewtonBroyden,
    /// Only pseudo-transient continuation.
    PseudoTransientContinuation,
}

/// A stage of the solver stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootMethod {
    /// Levenberg-Marquardt damped Newton with a trust-region ratio test.
    TrustRegionNewton,
    /// Newton with Armijo backtracking, falling back to steepest descent
    /// where the Newton direction does not descend or the Jacobian is
    /// singular.
    LineSearchNewton,
    /// Broyden's rank-one Jacobian updates with backtracking.
    QuasiNewtonBroyden,
    /// Backward Euler steps `(J + I/dt) s = -F` with a growing `dt`.
    PseudoTransientContinuation,
}

impl fmt::Display for RootMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TrustRegionNewton => "trust-region Newton",
            Self::LineSearchNewton => "line-search Newton",
            Self::QuasiNewtonBroyden => "quasi-Newton Broyden",
            Self::PseudoTransientContinuation => "pseudo-transient continuation",
        })
    }
}

/// Tolerances, budget and per-method settings, as Metis'
/// `RootFinderOptions`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootOptions {
    /// Converged when `max |F(x)|` is at most this. Default `1e-10`.
    pub abstol: f64,
    /// A stage stops when its step's largest component is at most this.
    /// Default `1e-10`.
    pub step_tol: f64,
    /// Iterations across all stages. Default 50.
    pub max_iter: usize,
    /// Whether [`RootStrategy::Auto`] includes line-search Newton. Default
    /// true.
    pub line_search: bool,
    /// The method. Default [`RootStrategy::Auto`].
    pub strategy: RootStrategy,
    /// Initial Levenberg-Marquardt damping. Default `1e-3`.
    pub trust_region_initial_damping: f64,
    /// Damping factor after a poor or rejected step. Default 4.
    pub trust_region_damping_increase: f64,
    /// Damping factor after a very good step. Default 0.25.
    pub trust_region_damping_decrease: f64,
    /// Backtracking contraction of the step (line search, Broyden) or of
    /// `dt` (pseudo-transient). Default 0.5.
    pub line_search_contraction: f64,
    /// Armijo constant. Default `1e-4`.
    pub line_search_sufficient_decrease: f64,
    /// Trial steps per iteration. Default 12.
    pub max_backtracking_steps: usize,
    /// Broyden takes an exact Jacobian every this many accepted steps; 0
    /// never does. Default 8.
    pub broyden_jacobian_refresh: usize,
    /// Initial pseudo-time step, at most
    /// [`pseudo_transient_dt_max`](Self::pseudo_transient_dt_max). Default
    /// `1e-2`.
    pub pseudo_transient_dt0: f64,
    /// Pseudo-time step growth after an accepted step. Default 2.
    pub pseudo_transient_dt_growth: f64,
    /// Largest pseudo-time step. Default `1e6`.
    pub pseudo_transient_dt_max: f64,
}

impl Default for RootOptions {
    fn default() -> Self {
        Self {
            abstol: 1e-10,
            step_tol: 1e-10,
            max_iter: 50,
            line_search: true,
            strategy: RootStrategy::Auto,
            trust_region_initial_damping: 1e-3,
            trust_region_damping_increase: 4.0,
            trust_region_damping_decrease: 0.25,
            line_search_contraction: 0.5,
            line_search_sufficient_decrease: 1e-4,
            max_backtracking_steps: 12,
            broyden_jacobian_refresh: 8,
            pseudo_transient_dt0: 1e-2,
            pseudo_transient_dt_growth: 2.0,
            pseudo_transient_dt_max: 1e6,
        }
    }
}

impl RootOptions {
    pub(crate) fn validate(&self) -> Result<()> {
        let positive = [
            ("abstol", self.abstol),
            (
                "trust_region_initial_damping",
                self.trust_region_initial_damping,
            ),
            ("pseudo_transient_dt0", self.pseudo_transient_dt0),
            ("pseudo_transient_dt_max", self.pseudo_transient_dt_max),
        ];
        for (name, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(Error::Invalid(format!(
                    "RootOptions: {name} must be finite and positive, got {value}"
                )));
            }
        }
        let checks = [
            (
                "step_tol",
                self.step_tol.is_finite() && self.step_tol >= 0.0,
            ),
            ("max_iter", self.max_iter > 0),
            (
                "trust_region_damping_increase",
                self.trust_region_damping_increase > 1.0
                    && self.trust_region_damping_increase.is_finite(),
            ),
            (
                "trust_region_damping_decrease",
                self.trust_region_damping_decrease > 0.0
                    && self.trust_region_damping_decrease < 1.0,
            ),
            (
                "line_search_contraction",
                self.line_search_contraction > 0.0 && self.line_search_contraction < 1.0,
            ),
            (
                "line_search_sufficient_decrease",
                self.line_search_sufficient_decrease > 0.0
                    && self.line_search_sufficient_decrease < 1.0,
            ),
            ("max_backtracking_steps", self.max_backtracking_steps > 0),
            (
                "pseudo_transient_dt0 (above pseudo_transient_dt_max)",
                self.pseudo_transient_dt0 <= self.pseudo_transient_dt_max,
            ),
            (
                "pseudo_transient_dt_growth",
                self.pseudo_transient_dt_growth >= 1.0
                    && self.pseudo_transient_dt_growth.is_finite(),
            ),
        ];
        match checks.iter().find(|(_, ok)| !ok) {
            Some((name, _)) => Err(Error::Invalid(format!(
                "RootOptions: {name} is out of range"
            ))),
            None => Ok(()),
        }
    }
}

/// What one stage did.
#[derive(Clone, Debug, PartialEq)]
pub struct StageReport {
    /// The stage.
    pub method: RootMethod,
    /// Its iterations.
    pub iterations: usize,
    /// Whether it reached the tolerance.
    pub converged: bool,
    /// `max |F|` where it stopped.
    pub residual_norm: f64,
    /// Largest component of its last step.
    pub step_norm: f64,
    /// Why it stopped.
    pub message: String,
}

/// The outcome of [`RootSolver::solve`].
#[derive(Clone, Debug, PartialEq)]
pub struct RootReport {
    /// The solution, or in [`Error::NoConvergence`] the iterate with the
    /// smallest residual found.
    pub x: Vec<f64>,
    /// `max |F(x)|`.
    pub residual_norm: f64,
    /// Iterations across all stages.
    pub iterations: usize,
    /// The stage that converged, or the last one run; `None` when `x0` was
    /// already a root.
    pub method: Option<RootMethod>,
    /// Whether `residual_norm` reached the tolerance.
    pub converged: bool,
    /// One entry per stage run, in order.
    pub stages: Vec<StageReport>,
}

impl fmt::Display for RootReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "max |F| = {:e} after {} iterations",
            self.residual_norm, self.iterations
        )?;
        for stage in &self.stages {
            write!(
                f,
                "; {}: {} ({} iterations, max |F| = {:e})",
                stage.method, stage.message, stage.iterations, stage.residual_norm
            )?;
        }
        Ok(())
    }
}

/// A residual function and its Jacobian, built once and solved from any
/// number of starting points.
#[derive(Clone, Debug)]
pub struct RootSolver {
    residual: Function,
    jacobian: Function,
    n: usize,
    options: RootOptions,
}

/// An iterate with its residual, merit `½|F|²` and, when evaluated, its
/// Jacobian (column-major).
#[derive(Clone)]
struct State {
    x: Vec<f64>,
    f: Vec<f64>,
    jacobian: Vec<f64>,
    norm: f64,
    merit: f64,
}

struct Stage {
    state: State,
    iterations: usize,
    converged: bool,
    step_norm: f64,
    message: &'static str,
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(x: &[f64], alpha: f64, step: &[f64]) -> Vec<f64> {
    x.iter().zip(step).map(|(x, s)| x + alpha * s).collect()
}

impl RootSolver {
    /// Prepares to solve `f(x) = 0` for a function with one input and one
    /// output of the same length, building its Jacobian.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `f` does not have exactly one input and one
    /// output of equal length, or an option is out of range.
    pub fn new(f: &Function, options: RootOptions) -> Result<Self> {
        options.validate()?;
        if f.input_names().len() != 1 || f.output_names().len() != 1 {
            return Err(Error::Invalid(format!(
                "RootSolver: '{}' must have one input and one output",
                f.name()
            )));
        }
        let n = f.input_len(0);
        let (rows, cols) = f.output_shape(0);
        if rows * cols != n || n == 0 {
            return Err(Error::Invalid(format!(
                "RootSolver: '{}' maps {n} unknowns to {} residuals; the system must be square and nonempty",
                f.name(),
                rows * cols
            )));
        }
        Ok(Self {
            residual: f.clone(),
            jacobian: f.jacobian(0, 0)?,
            n,
            options,
        })
    }

    /// Solves from `x0`.
    ///
    /// # Errors
    /// [`Error::Shape`] if `x0` has the wrong length; [`Error::Invalid`] if
    /// `F` or its Jacobian is not finite at `x0`; [`Error::NoConvergence`]
    /// with the report if the budget runs out or every stage gives up.
    pub fn solve(&self, x0: &[f64]) -> Result<RootReport> {
        crate::error::expect_len(|| "RootSolver initial guess".to_owned(), self.n, x0.len())?;
        let start = self.state(x0.to_vec())?.ok_or_else(|| {
            Error::Invalid("RootSolver: F or its Jacobian is not finite at x0".to_owned())
        })?;
        let mut report = RootReport {
            x: start.x.clone(),
            residual_norm: start.norm,
            iterations: 0,
            method: None,
            converged: start.norm <= self.options.abstol,
            stages: Vec::new(),
        };
        if report.converged {
            return Ok(report);
        }
        let order: Vec<RootMethod> = match self.options.strategy {
            RootStrategy::Auto => {
                let mut order = vec![RootMethod::TrustRegionNewton];
                if self.options.line_search {
                    order.push(RootMethod::LineSearchNewton);
                }
                order.extend([
                    RootMethod::QuasiNewtonBroyden,
                    RootMethod::PseudoTransientContinuation,
                ]);
                order
            }
            RootStrategy::TrustRegionNewton => vec![RootMethod::TrustRegionNewton],
            RootStrategy::LineSearchNewton => vec![RootMethod::LineSearchNewton],
            RootStrategy::QuasiNewtonBroyden => vec![RootMethod::QuasiNewtonBroyden],
            RootStrategy::PseudoTransientContinuation => {
                vec![RootMethod::PseudoTransientContinuation]
            }
        };
        let mut current = start.clone();
        let mut best = start;
        for method in order {
            let budget = self.options.max_iter - report.iterations;
            if budget == 0 {
                break;
            }
            let stage = match method {
                RootMethod::TrustRegionNewton => self.trust_region(current, budget),
                RootMethod::LineSearchNewton => self.line_search(current, budget),
                RootMethod::QuasiNewtonBroyden => self.broyden(current, budget)?,
                RootMethod::PseudoTransientContinuation => self.pseudo_transient(current, budget),
            };
            report.iterations += stage.iterations;
            report.method = Some(method);
            report.stages.push(StageReport {
                method,
                iterations: stage.iterations,
                converged: stage.converged,
                residual_norm: stage.state.norm,
                step_norm: stage.step_norm,
                message: stage.message.to_owned(),
            });
            current = stage.state;
            if current.merit < best.merit {
                best = current.clone();
            }
            if stage.converged {
                report.x = current.x;
                report.residual_norm = current.norm;
                report.converged = true;
                return Ok(report);
            }
        }
        report.x = best.x;
        report.residual_norm = best.norm;
        Err(Error::NoConvergence(Box::new(report)))
    }

    /// `F(x)`, or `None` if evaluation fails or is not finite.
    fn residual_at(&self, x: &[f64]) -> Option<Vec<f64>> {
        let f = self.residual.eval(&[x]).ok()?.remove(0).into_vec();
        f.iter().all(|v| v.is_finite()).then_some(f)
    }

    /// The full state at `x`, or `None` if anything is not finite.
    fn state(&self, x: Vec<f64>) -> Result<Option<State>> {
        let Some(f) = self.residual_at(&x) else {
            return Ok(None);
        };
        let jacobian = self.jacobian.eval(&[&x])?.remove(0).into_vec();
        if !jacobian.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        let norm = inf_norm(&f);
        let merit = 0.5 * dot(&f, &f);
        Ok(Some(State {
            x,
            f,
            jacobian,
            norm,
            merit,
        }))
    }

    fn trial(&self, x: Vec<f64>) -> Option<State> {
        self.state(x).ok().flatten()
    }

    fn converged(&self, s: &State) -> bool {
        s.norm <= self.options.abstol
    }

    /// `Jᵀ v`.
    fn jt(&self, jacobian: &[f64], v: &[f64]) -> Vec<f64> {
        jacobian
            .chunks(self.n)
            .map(|column| dot(column, v))
            .collect()
    }

    /// `(J + shift I) s = -F` by column-pivoted QR; `None` if singular or
    /// not finite.
    fn newton_step(&self, jacobian: &[f64], f: &[f64], shift: f64) -> Option<Vec<f64>> {
        let n = self.n;
        let a = DMatrix::from_column_slice(n, n, jacobian) + DMatrix::identity(n, n) * shift;
        let rhs = -DVector::from_column_slice(f);
        let step = a.col_piv_qr().solve(&rhs)?;
        step.iter()
            .all(|v| v.is_finite())
            .then(|| step.as_slice().to_vec())
    }

    /// The Levenberg-Marquardt step: the least-squares solution of
    /// `[J; sqrt(λ) I] s = [-F; 0]` by QR, which does not square `J`'s
    /// condition number as the normal equations would.
    fn damped_step(&self, jacobian: &[f64], f: &[f64], lambda: f64) -> Option<Vec<f64>> {
        let n = self.n;
        let mut a = DMatrix::zeros(2 * n, n);
        a.view_mut((0, 0), (n, n))
            .copy_from(&DMatrix::from_column_slice(n, n, jacobian));
        a.view_mut((n, 0), (n, n))
            .copy_from(&(DMatrix::identity(n, n) * lambda.sqrt()));
        let mut rhs = DVector::zeros(2 * n);
        for (r, v) in f.iter().enumerate() {
            rhs[r] = -v;
        }
        let qr = a.qr();
        let step = qr.r().solve_upper_triangular(&(qr.q().transpose() * rhs))?;
        step.iter()
            .all(|v| v.is_finite())
            .then(|| step.as_slice().to_vec())
    }

    /// `J s`.
    fn apply(&self, jacobian: &[f64], s: &[f64]) -> Vec<f64> {
        let n = self.n;
        (0..n)
            .map(|r| (0..n).map(|c| jacobian[c * n + r] * s[c]).sum())
            .collect()
    }

    fn trust_region(&self, start: State, budget: usize) -> Stage {
        let o = &self.options;
        let mut out = Stage {
            state: start,
            iterations: 0,
            converged: false,
            step_norm: 0.0,
            message: "trust-region Newton exhausted its iteration budget",
        };
        let mut lambda = o.trust_region_initial_damping;
        let (min_lambda, max_lambda) = (1e-12, 1e12);
        while out.iterations < budget {
            out.iterations += 1;
            let s = &out.state;
            let gradient = self.jt(&s.jacobian, &s.f);
            let Some(step) = self.damped_step(&s.jacobian, &s.f, lambda) else {
                out.message = "trust-region Newton produced a non-finite step";
                break;
            };
            out.step_norm = inf_norm(&step);
            if out.step_norm <= o.step_tol {
                out.message = "trust-region Newton stalled on a tiny step";
                break;
            }
            // The decrease of ½|F + J s|² + ½λ|s|² from ½|F|².
            let js = self.apply(&s.jacobian, &step);
            let predicted =
                -dot(&gradient, &step) - 0.5 * (dot(&js, &js) + lambda * dot(&step, &step));
            if !(predicted > 0.0 && predicted.is_finite()) {
                lambda = (lambda * o.trust_region_damping_increase).min(max_lambda);
                out.message = "trust-region Newton could not predict a decrease";
                continue;
            }
            match self.trial(axpy(&s.x, 1.0, &step)) {
                Some(candidate) if candidate.merit < s.merit => {
                    let rho = (s.merit - candidate.merit) / predicted;
                    if rho > 1e-4 {
                        out.state = candidate;
                        out.message = "trust-region Newton accepted a step";
                        if rho > 0.75 {
                            lambda = (lambda * o.trust_region_damping_decrease).max(min_lambda);
                        } else if rho < 0.25 {
                            lambda = (lambda * o.trust_region_damping_increase).min(max_lambda);
                        }
                        if self.converged(&out.state) {
                            out.converged = true;
                            out.message = "converged with trust-region Newton";
                            break;
                        }
                        continue;
                    }
                    lambda = (lambda * o.trust_region_damping_increase).min(max_lambda);
                    out.message = "trust-region Newton rejected a step";
                }
                _ => {
                    lambda = (lambda * o.trust_region_damping_increase).min(max_lambda);
                    out.message = "trust-region Newton rejected a step";
                }
            }
        }
        out
    }

    fn line_search(&self, start: State, budget: usize) -> Stage {
        let o = &self.options;
        let mut out = Stage {
            state: start,
            iterations: 0,
            converged: false,
            step_norm: 0.0,
            message: "line-search Newton exhausted its iteration budget",
        };
        while out.iterations < budget {
            out.iterations += 1;
            let s = &out.state;
            let gradient = self.jt(&s.jacobian, &s.f);
            let steepest: Vec<f64> = gradient.iter().map(|g| -g).collect();
            let step = match self.newton_step(&s.jacobian, &s.f, 0.0) {
                Some(step) if dot(&gradient, &step) < 0.0 => step,
                _ => steepest,
            };
            let full = inf_norm(&step);
            if full <= o.step_tol {
                out.step_norm = full;
                out.message = "line-search Newton stalled on a tiny step";
                break;
            }
            let slope = dot(&gradient, &step);
            let mut alpha = 1.0;
            let mut accepted = None;
            for _ in 0..o.max_backtracking_steps {
                if let Some(candidate) = self.trial(axpy(&s.x, alpha, &step))
                    && candidate.merit
                        <= s.merit + o.line_search_sufficient_decrease * alpha * slope
                {
                    accepted = Some(candidate);
                    break;
                }
                alpha *= o.line_search_contraction;
            }
            let Some(candidate) = accepted else {
                out.message = "line-search Newton could not find an acceptable step";
                break;
            };
            out.step_norm = alpha * full;
            out.state = candidate;
            if self.converged(&out.state) {
                out.converged = true;
                out.message = "converged with line-search Newton";
                break;
            }
        }
        out
    }

    #[allow(clippy::many_single_char_names)] // Broyden's s, y, B and the update.
    fn broyden(&self, start: State, budget: usize) -> Result<Stage> {
        let o = &self.options;
        let n = self.n;
        let mut out = Stage {
            state: start,
            iterations: 0,
            converged: false,
            step_norm: 0.0,
            message: "Broyden update exhausted its iteration budget",
        };
        let mut x = out.state.x.clone();
        let mut f = out.state.f.clone();
        let mut merit = out.state.merit;
        let mut b = out.state.jacobian.clone();
        let mut accepted_steps = 0;
        while out.iterations < budget {
            out.iterations += 1;
            let Some(step) = self.newton_step(&b, &f, 0.0) else {
                out.message = "Broyden update produced a non-finite step";
                break;
            };
            let full = inf_norm(&step);
            if full <= o.step_tol {
                out.step_norm = full;
                out.message = "Broyden update stalled on a tiny step";
                break;
            }
            let mut alpha = 1.0;
            let mut accepted = None;
            for _ in 0..o.max_backtracking_steps {
                let candidate = axpy(&x, alpha, &step);
                if let Some(fc) = self.residual_at(&candidate) {
                    let mc = 0.5 * dot(&fc, &fc);
                    if mc < merit {
                        merit = mc;
                        accepted = Some((candidate, fc));
                        break;
                    }
                }
                alpha *= o.line_search_contraction;
            }
            let Some((xc, fc)) = accepted else {
                out.message = "Broyden update could not decrease the residual merit";
                break;
            };
            out.step_norm = alpha * full;
            let s: Vec<f64> = xc.iter().zip(&x).map(|(a, b)| a - b).collect();
            let y: Vec<f64> = fc.iter().zip(&f).map(|(a, b)| a - b).collect();
            let denom = dot(&s, &s);
            x = xc;
            f = fc;
            accepted_steps += 1;
            if inf_norm(&f) <= o.abstol {
                out.converged = true;
                out.message = "converged with Broyden updates";
                break;
            }
            if o.broyden_jacobian_refresh > 0 && accepted_steps % o.broyden_jacobian_refresh == 0 {
                b = self.jacobian.eval(&[&x])?.remove(0).into_vec();
            } else if denom > f64::EPSILON {
                // B += (y - B s) sᵀ / |s|².
                let bs = self.apply(&b, &s);
                for c in 0..n {
                    for r in 0..n {
                        b[c * n + r] += (y[r] - bs[r]) * s[c] / denom;
                    }
                }
            } else {
                out.message = "Broyden update encountered a degenerate secant step";
                break;
            }
        }
        if let Some(state) = self.state(x)? {
            out.state = state;
        }
        Ok(out)
    }

    fn pseudo_transient(&self, start: State, budget: usize) -> Stage {
        let o = &self.options;
        let mut out = Stage {
            state: start,
            iterations: 0,
            converged: false,
            step_norm: 0.0,
            message: "pseudo-transient continuation exhausted its iteration budget",
        };
        let mut dt = o.pseudo_transient_dt0;
        while out.iterations < budget {
            out.iterations += 1;
            let mut accepted = false;
            for _ in 0..o.max_backtracking_steps {
                let s = &out.state;
                let Some(step) = self.newton_step(&s.jacobian, &s.f, 1.0 / dt) else {
                    out.message = "pseudo-transient continuation produced a non-finite step";
                    return out;
                };
                out.step_norm = inf_norm(&step);
                if out.step_norm <= o.step_tol {
                    out.message = "pseudo-transient continuation stalled on a tiny step";
                    return out;
                }
                if let Some(candidate) = self.trial(axpy(&s.x, 1.0, &step))
                    && candidate.merit < s.merit
                {
                    out.state = candidate;
                    dt = (dt * o.pseudo_transient_dt_growth).min(o.pseudo_transient_dt_max);
                    accepted = true;
                    break;
                }
                dt *= o.line_search_contraction;
            }
            if !accepted {
                out.message = "pseudo-transient continuation could not decrease the residual merit";
                break;
            }
            if self.converged(&out.state) {
                out.converged = true;
                out.message = "converged with pseudo-transient continuation";
                break;
            }
        }
        out
    }
}

/// [`RootSolver::new`] then [`solve`](RootSolver::solve), for a single
/// solve.
///
/// # Errors
/// As those two.
pub fn solve_root(f: &Function, x0: &[f64], options: RootOptions) -> Result<RootReport> {
    RootSolver::new(f, options)?.solve(x0)
}
