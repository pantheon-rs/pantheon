//! Differentiable ODE solves: CasADi's integrators (CVODES, IDAS, fixed-step
//! Runge-Kutta, collocation) wrapped as a [`Function`] of the initial state
//! and parameters.
//!
//! The integrator enters the SX graph as a single call node, so the result
//! evaluates on the VM, composes inside traces through [`Function::call`],
//! and differentiates through the solver's own forward and adjoint
//! sensitivities. Code generation does not cover CasADi's integrators, so
//! [`Function::compile`] on it fails with [`Error::Compile`].

use crate::lock::casadi_lock;
use std::collections::BTreeMap;

use casadi as ca;

use crate::function::{check_identifier, to_usize};
use crate::{Checkpointing, Error, Function, Result};

/// The CasADi integrator plugin and its discretization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdeSolver {
    /// SUNDIALS CVODES: adaptive BDF, for stiff and non-stiff problems.
    Cvodes,
    /// SUNDIALS IDAS: adaptive BDF for DAEs, used here on an ODE.
    Idas,
    /// Classic fixed-step Runge-Kutta 4 with this many steps per output
    /// interval.
    Rk {
        /// Steps between consecutive output times, at least 1.
        steps: usize,
    },
    /// Legendre collocation with this many finite elements per output
    /// interval and polynomial degree.
    Collocation {
        /// Finite elements between consecutive output times, at least 1.
        steps: usize,
        /// Collocation polynomial degree, at least 1.
        degree: usize,
    },
}

/// How [`Function::integrator`] solves the ODE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OdeOptions {
    /// The solver.
    pub solver: OdeSolver,
    /// Absolute tolerance of the adaptive solvers.
    pub abstol: f64,
    /// Relative tolerance of the adaptive solvers.
    pub reltol: f64,
    /// Step limit per output interval of the adaptive solvers.
    pub max_steps: usize,
    /// Checkpointing of adjoint (reverse) sensitivities through CVODES or
    /// IDAS, for example a
    /// [`SensitivityRecommendation::checkpointing`](crate::SensitivityRecommendation::checkpointing);
    /// `None` keeps SUNDIALS' defaults. The fixed-step solvers have no
    /// checkpoints and reject it.
    pub checkpointing: Option<Checkpointing>,
}

impl Default for OdeOptions {
    /// CVODES with tolerances `1e-10` absolute and relative and at most
    /// 10 000 steps per output interval, without checkpointing options.
    fn default() -> Self {
        Self {
            solver: OdeSolver::Cvodes,
            abstol: 1e-10,
            reltol: 1e-10,
            max_steps: 10_000,
            checkpointing: None,
        }
    }
}

impl OdeOptions {
    fn casadi(&self) -> Result<(&'static str, ca::Dict)> {
        let mut opts = ca::Dict::new();
        let invalid = |what: &str| Err(Error::Invalid(format!("integrator: {what}")));
        if self.checkpointing.is_some()
            && !matches!(self.solver, OdeSolver::Cvodes | OdeSolver::Idas)
        {
            return invalid("checkpointing needs CVODES or IDAS");
        }
        let plugin = match self.solver {
            OdeSolver::Cvodes | OdeSolver::Idas => {
                if !(self.abstol > 0.0 && self.reltol > 0.0) {
                    return invalid("tolerances must be positive");
                }
                if self.max_steps == 0 {
                    return invalid("max_steps must be positive");
                }
                opts.insert("abstol", self.abstol);
                opts.insert("reltol", self.reltol);
                opts.insert("max_num_steps", to_i64(self.max_steps));
                // Failures come back as errors; SUNDIALS' own printing is noise.
                opts.insert("disable_internal_warnings", true);
                if let Some(checkpointing) = self.checkpointing {
                    if checkpointing.steps == 0 {
                        return invalid("checkpointing needs at least 1 step per checkpoint");
                    }
                    opts.insert("steps_per_checkpoint", to_i64(checkpointing.steps));
                    opts.insert(
                        "interpolation_type",
                        checkpointing.interpolation.casadi_name().to_owned(),
                    );
                }
                if self.solver == OdeSolver::Cvodes {
                    "cvodes"
                } else {
                    "idas"
                }
            }
            OdeSolver::Rk { steps } => {
                if steps == 0 {
                    return invalid("Rk needs at least 1 step per interval");
                }
                opts.insert("number_of_finite_elements", to_i64(steps));
                "rk"
            }
            OdeSolver::Collocation { steps, degree } => {
                if steps == 0 || degree == 0 {
                    return invalid("Collocation needs at least 1 step and degree 1");
                }
                opts.insert("number_of_finite_elements", to_i64(steps));
                opts.insert("interpolation_order", to_i64(degree));
                "collocation"
            }
        };
        Ok((plugin, opts))
    }
}

fn to_i64(n: usize) -> i64 {
    i64::try_from(n).expect("count exceeds i64::MAX")
}

impl Function {
    /// The solution of `ẋ = dynamics(t, x, p)` from `x(t0) = x0` at each
    /// time in `grid`, as a function `(x0, p) -> x` with `x` an
    /// `n × grid.len()` matrix whose column `k` is the state at `grid[k]`.
    ///
    /// `dynamics` takes inputs `(t, x)` or `(t, x, p)` with scalar `t` and
    /// column vectors `x` (length `n`) and `p`, and returns `ẋ` (length `n`)
    /// as its first output. Its input names carry over to `x0` and `p`.
    ///
    /// ```
    /// use mercury::{Function, OdeOptions};
    ///
    /// // ẋ = -k x, so x(1) = x0 e^{-k}.
    /// let decay = Function::trace("decay", &[("t", 1), ("x", 1), ("k", 1)], &["xdot"], |a| {
    ///     vec![vec![-a[2][0] * a[1][0]]]
    /// })?;
    /// let solve = Function::integrator("solve", &decay, 0.0, &[1.0], &OdeOptions::default())?;
    /// let x1 = solve.eval(&[&[2.0], &[0.5]])?[0][0];
    /// assert!((x1 - 2.0 * (-0.5f64).exp()).abs() < 1e-8);
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] for a bad name, a grid that is empty, not finite,
    /// not increasing or before `t0`, dynamics with the wrong signature, or
    /// invalid options; [`Error::Casadi`] if CasADi rejects the problem.
    /// Evaluating the result fails with [`Error::Casadi`] when the solver
    /// does, never with a partial solution.
    pub fn integrator(
        name: &str,
        dynamics: &Self,
        t0: f64,
        grid: &[f64],
        options: &OdeOptions,
    ) -> Result<Self> {
        let _lock = casadi_lock();
        check_identifier("function name", name)?;
        let invalid = |what: String| Err(Error::Invalid(format!("integrator '{name}': {what}")));
        if grid.is_empty() {
            return invalid("the output grid is empty".to_owned());
        }
        if !t0.is_finite() || grid.iter().any(|t| !t.is_finite()) {
            return invalid("times must be finite".to_owned());
        }
        if grid[0] < t0 || grid.windows(2).any(|w| w[1] <= w[0]) {
            return invalid(format!(
                "output times must increase from t0 = {t0}, got {grid:?}"
            ));
        }
        let (plugin, opts) = options.casadi()?;

        let n_in = dynamics.n_in();
        if !(2..=3).contains(&n_in) || dynamics.n_out() == 0 {
            return invalid(format!(
                "dynamics '{}' must take (t, x) or (t, x, p) and return ẋ, has {n_in} inputs and {} outputs",
                dynamics.name(),
                dynamics.n_out()
            ));
        }
        let n_state = dynamics.input_len(1);
        let column = |i: usize| dynamics.input_shape(i).1 == 1;
        if dynamics.input_shape(0) != (1, 1) || !column(1) || (n_in == 3 && !column(2)) {
            return invalid(format!(
                "dynamics '{}' needs a scalar t and column vectors x and p",
                dynamics.name()
            ));
        }
        if dynamics.output_shape(0) != (n_state, 1) {
            let (r, c) = dynamics.output_shape(0);
            return invalid(format!(
                "dynamics '{}' returns a {r}x{c} ẋ for a state of length {n_state}",
                dynamics.name()
            ));
        }
        let n_param = if n_in == 3 { dynamics.input_len(2) } else { 0 };
        let names = dynamics.input_names();
        let x_name = format!("{}0", names[1]);
        let p_name = names.get(2).cloned().unwrap_or_else(|| "p".to_owned());
        if x_name == p_name {
            return invalid(format!("input names '{x_name}' and '{p_name}' clash"));
        }

        let t = ca::SX::sym_with("t", 1, 1);
        let x = ca::SX::sym_with(names[1].as_str(), to_i64(n_state), 1);
        let p = ca::SX::sym_with(p_name.as_str(), to_i64(n_param), 1);
        let mut args = vec![t.clone(), x.clone()];
        if n_in == 3 {
            args.push(p.clone());
        }
        let ode: Vec<ca::SX> = ca::catch(|| dynamics.casadi().eval(args))?;
        let mut dae = BTreeMap::new();
        dae.insert("t".to_owned(), t);
        dae.insert("x".to_owned(), x);
        dae.insert("p".to_owned(), p);
        dae.insert("ode".to_owned(), ode[0].clone());
        let mut opts = opts;
        opts.insert("error_on_fail", true);
        let solver = ca::catch(|| {
            ca::integrator_grid_with(
                &format!("{name}_{plugin}"),
                plugin,
                dae,
                t0,
                grid.to_vec(),
                opts,
            )
        })?;

        let x0 = ca::SX::sym_with(x_name.as_str(), to_i64(n_state), 1);
        let p0 = ca::SX::sym_with(p_name.as_str(), to_i64(n_param), 1);
        let mut call = BTreeMap::new();
        call.insert("x0".to_owned(), x0.clone());
        call.insert("p".to_owned(), p0.clone());
        let out: BTreeMap<String, ca::SX> = ca::catch(|| solver.eval(call))?;
        let xs = out
            .get("xf")
            .cloned()
            .ok_or_else(|| Error::Casadi("integrator returned no xf".to_owned()))?;
        debug_assert_eq!(to_usize(xs.size2()), grid.len());
        Self::from_parts(
            name,
            vec![x0, p0],
            vec![xs],
            &[x_name.as_str(), p_name.as_str()],
            &[names[1].as_str()],
        )
    }
}
