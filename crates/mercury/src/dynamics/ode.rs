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
use crate::{Checkpointing, Error, Float, Function, Result, Sym};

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
                let positive = |v: f64| v > 0.0 && v.is_finite();
                if !(positive(self.abstol) && positive(self.reltol)) {
                    return invalid("tolerances must be positive and finite");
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

    /// The solution of `M(t, y, p) y' = f(t, y, p)` from `y(t0) = y0` at
    /// each time in `grid`, as a function `(y0, p) -> y` with `y` an
    /// `n × grid.len()` matrix, solved by IDAS (or collocation) as a DAE.
    ///
    /// `rhs` and `mass` take the same inputs `(t, y)` or `(t, y, p)` and
    /// return `f` (length `n`) and `M` (`n × n`). Rows of `M` that are
    /// structurally zero make their equations constraints `0 = fᵢ` and
    /// their states algebraic, so `M` may be singular; the system then
    /// solves as the semi-explicit DAE `y_d' = w`, `0 = M_dd w - f_d`,
    /// `0 = f_a`, which IDAS handles when it has index 1. Algebraic entries
    /// of `y0` are initial guesses that IDAS makes consistent. The result
    /// composes and differentiates like [`integrator`](Self::integrator)'s.
    ///
    /// ```
    /// use mercury::{Function, OdeOptions, OdeSolver};
    ///
    /// // 2 y' = -y, so y(1) = y0 e^{-1/2}.
    /// let f = Function::trace("f", &[("t", 1), ("y", 1)], &["f"], |a| vec![vec![-a[1][0]]])?;
    /// let m = Function::trace("m", &[("t", 1), ("y", 1)], &["m"], |_| vec![vec![2.0.into()]])?;
    /// let idas = OdeOptions { solver: OdeSolver::Idas, ..OdeOptions::default() };
    /// let solve = Function::mass_matrix_integrator("solve", &f, &m, 0.0, &[1.0], &idas)?;
    /// let y1 = solve.eval(&[&[3.0]])?[0][0];
    /// assert!((y1 - 3.0 * (-0.5f64).exp()).abs() < 1e-8);
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] for a solver other than IDAS or collocation,
    /// `rhs` and `mass` with mismatched or wrong signatures, a mass matrix
    /// coupling differential rows to algebraic states, no differential
    /// state at all, or as [`integrator`](Self::integrator).
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)] // One linear build of the DAE, named as in the math.
    pub fn mass_matrix_integrator(
        name: &str,
        rhs: &Self,
        mass: &Self,
        t0: f64,
        grid: &[f64],
        options: &OdeOptions,
    ) -> Result<Self> {
        let _lock = casadi_lock();
        check_identifier("function name", name)?;
        let invalid = |what: String| {
            Err(Error::Invalid(format!(
                "mass_matrix_integrator '{name}': {what}"
            )))
        };
        if !matches!(
            options.solver,
            OdeSolver::Idas | OdeSolver::Collocation { .. }
        ) {
            return invalid("a DAE needs OdeSolver::Idas or OdeSolver::Collocation".to_owned());
        }
        if grid.is_empty()
            || !t0.is_finite()
            || grid.iter().any(|t| !t.is_finite())
            || grid[0] < t0
            || grid.windows(2).any(|w| w[1] <= w[0])
        {
            return invalid(format!(
                "output times must be finite and increase from t0 = {t0}, got {grid:?}"
            ));
        }
        let n_in = rhs.n_in();
        let n = if n_in >= 2 { rhs.input_len(1) } else { 0 };
        let n_param = if n_in == 3 { rhs.input_len(2) } else { 0 };
        let same_inputs =
            mass.n_in() == n_in && (0..n_in).all(|i| mass.input_shape(i) == rhs.input_shape(i));
        if !(2..=3).contains(&n_in)
            || n == 0
            || rhs.input_shape(0) != (1, 1)
            || rhs.input_shape(1) != (n, 1)
            || (n_in == 3 && rhs.input_shape(2) != (n_param, 1))
            || rhs.n_out() == 0
            || rhs.output_shape(0) != (n, 1)
            || !same_inputs
            || mass.n_out() == 0
            || mass.output_shape(0) != (n, n)
        {
            return invalid(format!(
                "rhs '{}' and mass '{}' must take (t, y) or (t, y, p) with scalar t and \
                 column vectors y and p, and return f (n) and M (n x n)",
                rhs.name(),
                mass.name()
            ));
        }
        let call_args = |t: Sym, y: &[Sym], p: &[Sym]| -> Vec<Vec<Sym>> {
            let mut args = vec![vec![t], y.to_vec()];
            if n_in == 3 {
                args.push(p.to_vec());
            }
            args
        };
        let slices = |args: &[Vec<Sym>]| -> Vec<Vec<Sym>> { args.to_vec() };

        // Which entries of M are structurally zero.
        let mut zero = vec![true; n * n];
        let mut failure = None;
        let mut probe_inputs = vec![("t", 1), ("y", n)];
        if n_in == 3 {
            probe_inputs.push(("p", n_param));
        }
        Self::trace(&format!("{name}_mass_probe"), &probe_inputs, &["m"], |a| {
            let args = slices(a);
            let refs: Vec<&[Sym]> = args.iter().map(Vec::as_slice).collect();
            match mass.call(&refs) {
                Ok(out) => {
                    for (z, m) in zero.iter_mut().zip(&out[0]) {
                        *z = m.constant() == Some(0.0);
                    }
                    vec![out[0].clone()]
                }
                Err(e) => {
                    failure = Some(e);
                    vec![Vec::new()]
                }
            }
        })
        .or_else(|e| failure.take().map_or(Err(e), Err))?;
        // Column-major: entry (i, j) is zero[j * n + i].
        let algebraic: Vec<bool> = (0..n).map(|i| (0..n).all(|j| zero[j * n + i])).collect();
        let diff: Vec<usize> = (0..n).filter(|&i| !algebraic[i]).collect();
        let alg: Vec<usize> = (0..n).filter(|&i| algebraic[i]).collect();
        if diff.is_empty() {
            return invalid("M is structurally zero, so there is no differential state".to_owned());
        }
        if diff.iter().any(|&i| alg.iter().any(|&j| !zero[j * n + i])) {
            return invalid(
                "M couples differential rows to algebraic states; only M = [M_dd 0; 0 0] \
                 (after ordering) is supported"
                    .to_owned(),
            );
        }
        let (nd, na) = (diff.len(), alg.len());
        let assemble = |xd: &[Sym], ya: &[Sym]| -> Vec<Sym> {
            let mut y = vec![Sym::from(0.0); n];
            for (k, &i) in diff.iter().enumerate() {
                y[i] = xd[k];
            }
            for (k, &i) in alg.iter().enumerate() {
                y[i] = ya[k];
            }
            y
        };

        // ode = w, alg = [M_dd w - f_d; f_a].
        let dae = Self::trace(
            &format!("{name}_dae"),
            &[("t", 1), ("xd", nd), ("w", nd), ("ya", na), ("p", n_param)],
            &["ode", "alg"],
            |a| {
                let y = assemble(&a[1], &a[3]);
                let args = call_args(a[0][0], &y, &a[4]);
                let refs: Vec<&[Sym]> = args.iter().map(Vec::as_slice).collect();
                let (f, m) = match (rhs.call(&refs), mass.call(&refs)) {
                    (Ok(mut f), Ok(mut m)) => (f.swap_remove(0), m.swap_remove(0)),
                    (Err(e), _) | (_, Err(e)) => {
                        failure = Some(e);
                        return vec![Vec::new(), Vec::new()];
                    }
                };
                let w = &a[2];
                let mut residual: Vec<Sym> = diff
                    .iter()
                    .map(|&i| {
                        diff.iter()
                            .zip(w)
                            .fold(-f[i], |acc, (&j, &wj)| acc + m[j * n + i] * wj)
                    })
                    .collect();
                residual.extend(alg.iter().map(|&i| f[i]));
                vec![w.clone(), residual]
            },
        )
        .or_else(|e| failure.take().map_or(Err(e), Err))?;

        let t = ca::SX::sym_with("t", 1, 1);
        let xd = ca::SX::sym_with("xd", to_i64(nd), 1);
        let w = ca::SX::sym_with("w", to_i64(nd), 1);
        let ya = ca::SX::sym_with("ya", to_i64(na), 1);
        let p = ca::SX::sym_with("p", to_i64(n_param), 1);
        let parts: Vec<ca::SX> = ca::catch(|| {
            dae.casadi().eval(vec![
                t.clone(),
                xd.clone(),
                w.clone(),
                ya.clone(),
                p.clone(),
            ])
        })?;
        let z: ca::SX = ca::catch(|| ca::vertcat(vec![w.clone(), ya.clone()]))?;
        let mut problem = BTreeMap::new();
        problem.insert("t".to_owned(), t);
        problem.insert("x".to_owned(), xd);
        problem.insert("z".to_owned(), z);
        problem.insert("p".to_owned(), p);
        problem.insert("ode".to_owned(), parts[0].clone());
        problem.insert("alg".to_owned(), parts[1].clone());
        let (plugin, mut opts) = options.casadi()?;
        opts.insert("error_on_fail", true);
        if plugin == "idas" {
            opts.insert("calc_ic", true);
        }
        let solver = ca::catch(|| {
            ca::integrator_grid_with(
                &format!("{name}_{plugin}"),
                plugin,
                problem,
                t0,
                grid.to_vec(),
                opts,
            )
        })?;
        let solver = Self::from_casadi(solver)?;

        let k = grid.len();
        let mut inputs = vec![("y0", (n, 1))];
        if n_in == 3 {
            inputs.push(("p", (n_param, 1)));
        }
        let y_name = rhs.input_names()[1].clone();
        let result = Self::trace_shaped(name, &inputs, &[(y_name.as_str(), (n, k))], |a| {
            let y0 = &a[0];
            let p: &[Sym] = if n_in == 3 { &a[1] } else { &[] };
            let x0: Vec<Sym> = diff.iter().map(|&i| y0[i]).collect();
            let mut z0 = vec![Sym::from(0.0); nd];
            z0.extend(alg.iter().map(|&i| y0[i]));
            let zero_input = |i: usize| vec![Sym::from(0.0); solver.input_len(i)];
            let args: Vec<Vec<Sym>> = solver
                .input_names()
                .iter()
                .enumerate()
                .map(|(i, input)| match input.as_str() {
                    "x0" => x0.clone(),
                    "z0" => z0.clone(),
                    "p" => p.to_vec(),
                    _ => zero_input(i),
                })
                .collect();
            let refs: Vec<&[Sym]> = args.iter().map(Vec::as_slice).collect();
            let out = match solver.call(&refs) {
                Ok(out) => out,
                Err(e) => {
                    failure = Some(e);
                    return vec![Vec::new()];
                }
            };
            let index = |output: &str| {
                solver
                    .output_names()
                    .iter()
                    .position(|o| o == output)
                    .unwrap_or(usize::MAX)
            };
            let (Some(xf), Some(zf)) = (out.get(index("xf")), out.get(index("zf"))) else {
                failure = Some(Error::Casadi("integrator returned no xf or zf".to_owned()));
                return vec![Vec::new()];
            };
            let mut y = Vec::with_capacity(n * k);
            for col in 0..k {
                y.extend(assemble(
                    &xf[col * nd..(col + 1) * nd],
                    &zf[col * (nd + na) + nd..(col + 1) * (nd + na)],
                ));
            }
            vec![y]
        });
        if let Some(e) = failure {
            return Err(e);
        }
        result
    }
}
