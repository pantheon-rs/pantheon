//! `Opti`: nonlinear programs written as generic model code, solved by IPOPT
//! by default.
//!
//! Decision variables and parameters are ordinary [`Sym`]s in a trace frame
//! that the [`Opti`] owns, so objectives and constraints are built by the
//! same generic [`Scalar`](crate::Scalar) code that runs natively on `f64`.
//! At [`Opti::solve`] the problem is stacked into one SX function
//! `(x, p) -> (f, g)` and handed to CasADi's `nlpsol("ipopt")`, or to the
//! [`Solver`] chosen in [`SolveOptions`].

use std::collections::{BTreeMap, HashMap};

use casadi as ca;
use casadi::dict;

mod options;
mod scaling;
mod sweep;

pub use options::{
    IpoptOptions, LinearSolver, MuStrategy, SnoptOptions, SolveOptions, Solver, solver_available,
};
pub use scaling::{
    ConstraintScaling, ObjectiveScaling, ScalingIssue, ScalingKind, ScalingLevel, ScalingOptions,
    ScalingReport, ScalingSummary, VariableScaling,
};
pub use sweep::SweepResult;

use crate::error::expect_len;
use crate::lock::{CasadiLock, casadi_lock};
use crate::sym::OwnedFrame;
use crate::{Error, Result, Sym};
use crate::{Grid, IntegrationMethod, integration_defects};

/// Category of variables created without [`Var::category`].
pub const UNCATEGORIZED: &str = "Uncategorized";

/// How to create a decision variable: initial guess, scale, bounds,
/// category and whether it is frozen.
///
/// ```
/// use mercury::opti::Var;
///
/// let wing_span = Var::new(10.0).bounds(5.0, 20.0).category("Wing");
/// let chord = Var::vector(8, 1.0).scale(2.0);
/// let fixed = Var::from_guess(&[1.0, 2.0, 3.0]).freeze();
/// # let _ = (wing_span, chord, fixed);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Var {
    init: Vec<f64>,
    scale: Option<f64>,
    lower: Option<f64>,
    upper: Option<f64>,
    category: String,
    freeze: bool,
}

impl Var {
    /// A scalar variable starting at `init`.
    pub fn new(init: f64) -> Self {
        Self::from_guess(&[init])
    }

    /// `n` variables, all starting at `init`.
    pub fn vector(n: usize, init: f64) -> Self {
        Self::from_guess(&vec![init; n])
    }

    /// One variable per element of `init`, starting there.
    pub fn from_guess(init: &[f64]) -> Self {
        Self {
            init: init.to_vec(),
            scale: None,
            lower: None,
            upper: None,
            category: UNCATEGORIZED.to_owned(),
            freeze: false,
        }
    }

    /// Typical magnitude of the variable. The solver works on `x / scale`.
    /// Without it, the scale is `max(|init|, |finite bounds|, 1)`.
    #[must_use]
    pub const fn scale(mut self, scale: f64) -> Self {
        self.scale = Some(scale);
        self
    }

    /// Lower bound on every element, passed to the solver as a simple bound.
    #[must_use]
    pub const fn lower(mut self, lower: f64) -> Self {
        self.lower = Some(lower);
        self
    }

    /// Upper bound on every element, passed to the solver as a simple bound.
    #[must_use]
    pub const fn upper(mut self, upper: f64) -> Self {
        self.upper = Some(upper);
        self
    }

    /// Both bounds on every element.
    #[must_use]
    pub const fn bounds(self, lower: f64, upper: f64) -> Self {
        self.lower(lower).upper(upper)
    }

    /// Groups the variable under `category`, for
    /// [`Opti::category`] and [`Opti::with_frozen_categories`].
    #[must_use]
    pub fn category(mut self, category: &str) -> Self {
        category.clone_into(&mut self.category);
        self
    }

    /// Fixes the variable at its initial guess: it becomes a parameter.
    #[must_use]
    pub const fn freeze(mut self) -> Self {
        self.freeze = true;
        self
    }
}

/// A constraint `lower <= expr <= upper`, optionally scaled.
///
/// Build it with [`eq`](Self::eq), [`le`](Self::le), [`ge`](Self::ge) or
/// [`between`](Self::between). When one side of a comparison is a constant,
/// it becomes the bound and the other side the constraint function, as in
/// CasADi's Opti; otherwise the function is `lhs - rhs`.
#[derive(Debug, Clone, Copy)]
pub struct Constraint {
    expr: Sym,
    lower: f64,
    upper: f64,
    scale: Option<f64>,
}

impl Constraint {
    /// `lhs == rhs`.
    pub fn eq(lhs: impl Into<Sym>, rhs: impl Into<Sym>) -> Self {
        Self::compare(lhs.into(), rhs.into(), true)
    }

    /// `lhs <= rhs`.
    pub fn le(lhs: impl Into<Sym>, rhs: impl Into<Sym>) -> Self {
        Self::compare(lhs.into(), rhs.into(), false)
    }

    /// `lhs >= rhs`.
    pub fn ge(lhs: impl Into<Sym>, rhs: impl Into<Sym>) -> Self {
        Self::compare(rhs.into(), lhs.into(), false)
    }

    /// `lower <= expr <= upper`; either bound may be infinite.
    pub const fn between(lower: f64, expr: Sym, upper: f64) -> Self {
        Self {
            expr,
            lower,
            upper,
            scale: None,
        }
    }

    /// The solver sees `expr / scale` and its bounds divided by `scale`.
    #[must_use]
    pub const fn scaled(mut self, scale: f64) -> Self {
        self.scale = Some(scale);
        self
    }

    /// `lhs == rhs` if `equal`, else `lhs <= rhs`.
    fn compare(lhs: Sym, rhs: Sym, equal: bool) -> Self {
        let lower_of = |v: f64| if equal { v } else { f64::NEG_INFINITY };
        let upper_of = |v: f64| if equal { v } else { f64::INFINITY };
        match (constant(lhs), constant(rhs)) {
            (_, Some(c)) => Self::between(lower_of(c), lhs, c),
            (Some(c), None) => Self::between(c, rhs, upper_of(c)),
            (None, None) => Self::between(lower_of(0.0), lhs - rhs, 0.0),
        }
    }
}

fn constant(s: Sym) -> Option<f64> {
    let node = s.node();
    node.is_constant().then(|| node.to_double())
}

/// What the solver reported about a solve, successful or not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolveStats {
    /// IPOPT's return status, e.g. `"Solve_Succeeded"`.
    pub return_status: String,
    /// Whether the solver reports success.
    pub success: bool,
    /// Iterations taken.
    pub iterations: Option<usize>,
    /// Objective evaluations.
    pub n_eval_f: Option<usize>,
    /// Constraint evaluations.
    pub n_eval_g: Option<usize>,
    /// Objective gradient evaluations.
    pub n_eval_grad_f: Option<usize>,
    /// Constraint Jacobian evaluations.
    pub n_eval_jac_g: Option<usize>,
    /// Lagrangian Hessian evaluations.
    pub n_eval_hess_l: Option<usize>,
}

impl SolveStats {
    fn from_casadi(stats: &BTreeMap<String, ca::Value>) -> Self {
        let count = |key: &str| match stats.get(key) {
            Some(ca::Value::Int(n)) => usize::try_from(*n).ok(),
            _ => None,
        };
        Self {
            return_status: match stats.get("return_status") {
                Some(ca::Value::Str(s)) => s.clone(),
                _ => "unknown".to_owned(),
            },
            success: matches!(stats.get("success"), Some(ca::Value::Bool(true))),
            iterations: count("iter_count"),
            n_eval_f: count("n_call_nlp_f"),
            n_eval_g: count("n_call_nlp_g"),
            n_eval_grad_f: count("n_call_nlp_grad_f"),
            n_eval_jac_g: count("n_call_nlp_jac_g"),
            n_eval_hess_l: count("n_call_nlp_hess_l"),
        }
    }
}

/// A nonlinear program: decision variables, parameters, constraints and an
/// objective, solved with IPOPT.
///
/// Variables and parameters are [`Sym`]s, so the problem is written with the
/// same generic code that runs on `f64`:
///
/// ```
/// use mercury::opti::{Opti, SolveOptions, Var};
/// use mercury::Scalar;
///
/// fn rosenbrock<T: Scalar>(x: T, y: T) -> T {
///     (T::from(1.0) - x).powi(2) + (y - x * x).powi(2) * 100.0
/// }
///
/// let mut opti = Opti::new();
/// let x = opti.variable(Var::new(0.0))?;
/// let y = opti.variable(Var::new(0.0))?;
/// opti.subject_to_le(x * x + y * y, 1.0)?;
/// opti.minimize(rosenbrock(x, y));
/// let sol = opti.solve(&SolveOptions::default())?;
/// assert!((sol.value(x)? - 0.7864).abs() < 1e-3);
/// assert_eq!(rosenbrock(1.0, 1.0), 0.0);
/// # Ok::<(), mercury::Error>(())
/// ```
///
/// An `Opti` owns a trace frame on the current thread, so it is neither
/// `Send` nor `Sync`. Its symbols are usable while it is the newest `Opti`
/// on the thread and no [`Function::trace`](crate::Function::trace) is
/// running; using them otherwise panics.
///
/// An `Opti` holds Mercury's process-wide CasADi lock for its lifetime, as a
/// [`Solution`] does, so other threads' CasADi work waits until both are
/// dropped. Keep them to the setup and solve, not across long native runs.
pub struct Opti {
    frame: OwnedFrame,
    frozen_categories: Vec<String>,
    /// Decision variables as the solver sees them (divided by their scale).
    x: Vec<ca::SX>,
    x0: Vec<f64>,
    /// Scale of each decision variable.
    x_scale: Vec<f64>,
    /// Node index of each decision variable's `Sym` -> position in `x`.
    variable_of: HashMap<u32, usize>,
    lbx: Vec<f64>,
    ubx: Vec<f64>,
    p: Vec<ca::SX>,
    p_values: Vec<f64>,
    /// Node index of each parameter's `Sym` -> position in `p`.
    parameter_of: HashMap<u32, usize>,
    /// Constraint functions and bounds as the solver sees them (scaled).
    g: Vec<ca::SX>,
    lbg: Vec<f64>,
    ubg: Vec<f64>,
    g_scale: Vec<f64>,
    /// One record per decision-variable block, for scaling analysis.
    blocks: Vec<scaling::VariableBlock>,
    /// Whether the objective's scale was given by the caller.
    objective_scale_supplied: bool,
    /// Solver objective (signed and scaled), with the factor that maps it
    /// back to the user's objective.
    objective: Option<(ca::SX, f64)>,
    categories: BTreeMap<String, Vec<Sym>>,
    /// Held for the problem's lifetime: problem code builds SX outside any
    /// method. Declared last so it is released after every SX is dropped.
    _lock: CasadiLock,
}

impl std::fmt::Debug for Opti {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Opti")
            .field("variables", &self.x.len())
            .field("parameters", &self.p.len())
            .field("constraints", &self.g.len())
            .field("has_objective", &self.objective.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for Opti {
    fn default() -> Self {
        Self::new()
    }
}

impl Opti {
    /// An empty problem.
    pub fn new() -> Self {
        Self::with_frozen_categories(&[])
    }

    /// An empty problem in which variables of the named categories are
    /// frozen at their initial guesses.
    pub fn with_frozen_categories(categories: &[&str]) -> Self {
        let lock = casadi_lock();
        Self {
            frame: OwnedFrame::open(),
            frozen_categories: categories.iter().map(|c| (*c).to_owned()).collect(),
            x: Vec::new(),
            x0: Vec::new(),
            x_scale: Vec::new(),
            variable_of: HashMap::new(),
            lbx: Vec::new(),
            ubx: Vec::new(),
            p: Vec::new(),
            p_values: Vec::new(),
            parameter_of: HashMap::new(),
            g: Vec::new(),
            lbg: Vec::new(),
            ubg: Vec::new(),
            g_scale: Vec::new(),
            blocks: Vec::new(),
            objective_scale_supplied: false,
            objective: None,
            categories: BTreeMap::new(),
            _lock: lock,
        }
    }

    /// Creates the decision variables described by `var` and returns them,
    /// already multiplied by their scale. A frozen variable is a parameter
    /// fixed at its initial guess.
    ///
    /// # Errors
    /// [`Error::Invalid`] for an empty or non-finite initial guess, a scale
    /// that is not positive and finite, a NaN bound, `lower > upper`, or a
    /// frozen value outside its bounds.
    pub fn variables(&mut self, var: Var) -> Result<Vec<Sym>> {
        let Var {
            init,
            scale,
            lower,
            upper,
            category,
            freeze,
        } = var;
        if init.is_empty() {
            return Err(Error::Invalid("variable with no elements".to_owned()));
        }
        check_finite("initial guess", &init)?;
        let lower = lower.unwrap_or(f64::NEG_INFINITY);
        let upper = upper.unwrap_or(f64::INFINITY);
        check_bounds("variable", lower, upper)?;
        let user_scale = scale.is_some();
        let scale = match scale {
            Some(s) => positive_scale("variable", s)?,
            None => default_scale(&init, lower, upper),
        };
        let frozen = freeze || self.frozen_categories.contains(&category);
        if !frozen {
            self.blocks.push(scaling::VariableBlock::new(
                &init, &category, scale, user_scale, lower, upper,
            ));
        }
        let syms = if frozen {
            if let Some(v) = init.iter().find(|v| **v < lower || **v > upper) {
                return Err(Error::Invalid(format!(
                    "frozen variable value {v} is outside its bounds [{lower}, {upper}]"
                )));
            }
            self.add_parameters(&init)
        } else {
            let block = ca::SX::sym_with(format!("x{}", self.x.len()), to_i64(init.len()), 1);
            (0..init.len())
                .map(|i| {
                    let raw = block.at(to_i64(i));
                    let s = self.frame.push(raw.clone() * scale);
                    self.variable_of.insert(s.index(), self.x.len());
                    self.x.push(raw);
                    self.x0.push(init[i] / scale);
                    self.x_scale.push(scale);
                    self.lbx.push(lower / scale);
                    self.ubx.push(upper / scale);
                    s
                })
                .collect()
        };
        self.categories
            .entry(category)
            .or_default()
            .extend(syms.iter().copied());
        Ok(syms)
    }

    /// Creates one decision variable; see [`variables`](Self::variables).
    ///
    /// # Errors
    /// As [`variables`](Self::variables), and [`Error::Shape`] if `var` has
    /// more than one element.
    pub fn variable(&mut self, var: Var) -> Result<Sym> {
        expect_len(
            || "elements of a scalar variable".to_owned(),
            1,
            var.init.len(),
        )?;
        Ok(self.variables(var)?[0])
    }

    /// Creates a parameter: a symbol whose value is fixed during a solve
    /// and can be changed between solves with [`set_value`](Self::set_value).
    ///
    /// # Errors
    /// [`Error::Invalid`] if `value` is NaN.
    pub fn parameter(&mut self, value: f64) -> Result<Sym> {
        Ok(self.parameters(&[value])?[0])
    }

    /// Creates one parameter per element of `values`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if any value is NaN.
    pub fn parameters(&mut self, values: &[f64]) -> Result<Vec<Sym>> {
        check_not_nan("parameter value", values)?;
        Ok(self.add_parameters(values))
    }

    fn add_parameters(&mut self, values: &[f64]) -> Vec<Sym> {
        let block = ca::SX::sym_with(format!("p{}", self.p.len()), to_i64(values.len()), 1);
        values
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let node = block.at(to_i64(i));
                let s = self.frame.push(node.clone());
                self.parameter_of.insert(s.index(), self.p.len());
                self.p.push(node);
                self.p_values.push(*v);
                s
            })
            .collect()
    }

    /// Sets the value of a parameter (including a frozen variable) for the
    /// next solve.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `parameter` is not a parameter of this problem
    /// or `value` is NaN.
    pub fn set_value(&mut self, parameter: Sym, value: f64) -> Result<()> {
        check_not_nan("parameter value", &[value])?;
        let i = self.parameter_index(parameter)?;
        self.p_values[i] = value;
        Ok(())
    }

    fn parameter_index(&self, parameter: Sym) -> Result<usize> {
        self.frame
            .owns(parameter)
            .then(|| self.parameter_of.get(&parameter.index()).copied())
            .flatten()
            .ok_or_else(|| Error::Invalid("symbol is not a parameter of this Opti".to_owned()))
    }

    /// Sets the initial guess of a decision variable for the next solve.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `variable` is not a decision variable of this
    /// problem (a frozen one is a parameter: use
    /// [`set_value`](Self::set_value)) or `value` is not finite.
    pub fn set_initial(&mut self, variable: Sym, value: f64) -> Result<()> {
        check_finite("initial guess", &[value])?;
        let i = *self
            .frame
            .owns(variable)
            .then(|| self.variable_of.get(&variable.index()))
            .flatten()
            .ok_or_else(|| {
                Error::Invalid("symbol is not a decision variable of this Opti".to_owned())
            })?;
        self.x0[i] = value / self.x_scale[i];
        Ok(())
    }

    /// Creates one new variable per element of `var`, initialized to `init`,
    /// and constrains it to be the derivative of `var` with respect to the
    /// grid `with_respect_to` (see [`constrain_derivative`](Self::constrain_derivative)).
    ///
    /// # Errors
    /// As [`constrain_derivative`](Self::constrain_derivative), and
    /// [`Error::Invalid`] if `init` is not finite.
    ///
    /// # Panics
    /// If `var` holds symbols of another trace.
    pub fn derivative_of(
        &mut self,
        var: &[Sym],
        with_respect_to: &[f64],
        init: f64,
        method: IntegrationMethod,
    ) -> Result<Vec<Sym>> {
        check_derivative_grid(var.len(), with_respect_to)?;
        let derivative = self.variables(Var::vector(var.len(), init))?;
        self.constrain_derivative(&derivative, var, with_respect_to, method)?;
        Ok(derivative)
    }

    /// Constrains `derivative` to be `d var / d with_respect_to`: one
    /// equality per interval, `var[i+1] - var[i]` equal to the integral of
    /// `derivative` over the interval under `method` (see
    /// [`integration_defects`]).
    ///
    /// # Errors
    /// [`Error::Shape`] if the three slices differ in length;
    /// [`Error::Invalid`] for fewer than 2 points or a non-finite grid point.
    ///
    /// # Panics
    /// If the symbols belong to another trace.
    pub fn constrain_derivative(
        &mut self,
        derivative: &[Sym],
        var: &[Sym],
        with_respect_to: &[f64],
        method: IntegrationMethod,
    ) -> Result<()> {
        check_derivative_grid(var.len(), with_respect_to)?;
        expect_len(
            || "derivative: elements".to_owned(),
            var.len(),
            derivative.len(),
        )?;
        let grid: Vec<Sym> = with_respect_to.iter().map(|t| Sym::from(*t)).collect();
        for defect in integration_defects(var, derivative, Grid::Points(&grid), method)? {
            self.subject_to(Constraint::eq(defect, 0.0))?;
        }
        Ok(())
    }

    /// Adds a constraint.
    ///
    /// # Errors
    /// [`Error::Invalid`] for a NaN bound, `lower > upper`, or a scale that
    /// is not positive and finite.
    ///
    /// # Panics
    /// If the constraint was built from symbols of another trace.
    pub fn subject_to(&mut self, constraint: Constraint) -> Result<()> {
        let Constraint {
            expr,
            lower,
            upper,
            scale,
        } = constraint;
        self.check_owned(expr);
        check_bounds("constraint", lower, upper)?;
        let scale = scale.map_or(Ok(1.0), |s| positive_scale("constraint", s))?;
        let node = expr.node();
        self.g.push(node / scale);
        self.lbg.push(lower / scale);
        self.ubg.push(upper / scale);
        self.g_scale.push(scale);
        Ok(())
    }

    /// Adds `lhs == rhs`.
    ///
    /// # Errors
    /// As [`subject_to`](Self::subject_to).
    pub fn subject_to_eq(&mut self, lhs: impl Into<Sym>, rhs: impl Into<Sym>) -> Result<()> {
        self.subject_to(Constraint::eq(lhs, rhs))
    }

    /// Adds `lhs <= rhs`.
    ///
    /// # Errors
    /// As [`subject_to`](Self::subject_to).
    pub fn subject_to_le(&mut self, lhs: impl Into<Sym>, rhs: impl Into<Sym>) -> Result<()> {
        self.subject_to(Constraint::le(lhs, rhs))
    }

    /// Adds `lhs >= rhs`.
    ///
    /// # Errors
    /// As [`subject_to`](Self::subject_to).
    pub fn subject_to_ge(&mut self, lhs: impl Into<Sym>, rhs: impl Into<Sym>) -> Result<()> {
        self.subject_to(Constraint::ge(lhs, rhs))
    }

    /// Adds `lower <= e <= upper` for every `e` in `exprs`.
    ///
    /// # Errors
    /// As [`subject_to`](Self::subject_to).
    pub fn subject_to_bounds(&mut self, exprs: &[Sym], lower: f64, upper: f64) -> Result<()> {
        check_bounds("constraint", lower, upper)?;
        for e in exprs {
            self.subject_to(Constraint::between(lower, *e, upper))?;
        }
        Ok(())
    }

    /// Adds `e >= lower` for every `e` in `exprs`.
    ///
    /// # Errors
    /// As [`subject_to`](Self::subject_to).
    pub fn subject_to_lower(&mut self, exprs: &[Sym], lower: f64) -> Result<()> {
        self.subject_to_bounds(exprs, lower, f64::INFINITY)
    }

    /// Adds `e <= upper` for every `e` in `exprs`.
    ///
    /// # Errors
    /// As [`subject_to`](Self::subject_to).
    pub fn subject_to_upper(&mut self, exprs: &[Sym], upper: f64) -> Result<()> {
        self.subject_to_bounds(exprs, f64::NEG_INFINITY, upper)
    }

    /// Minimizes `objective`, replacing any earlier objective.
    ///
    /// # Panics
    /// If `objective` belongs to another trace.
    pub fn minimize(&mut self, objective: impl Into<Sym>) {
        self.set_objective(objective.into(), 1.0, false);
    }

    /// Maximizes `objective`, replacing any earlier objective.
    ///
    /// # Panics
    /// If `objective` belongs to another trace.
    pub fn maximize(&mut self, objective: impl Into<Sym>) {
        self.set_objective(objective.into(), -1.0, false);
    }

    /// Minimizes `objective`; the solver sees `objective / scale`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `scale` is not positive and finite.
    pub fn minimize_scaled(&mut self, objective: impl Into<Sym>, scale: f64) -> Result<()> {
        let scale = positive_scale("objective", scale)?;
        self.set_objective(objective.into(), scale, true);
        Ok(())
    }

    /// Maximizes `objective`; the solver sees `-objective / scale`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `scale` is not positive and finite.
    pub fn maximize_scaled(&mut self, objective: impl Into<Sym>, scale: f64) -> Result<()> {
        let scale = positive_scale("objective", scale)?;
        self.set_objective(objective.into(), -scale, true);
        Ok(())
    }

    /// `factor` is the sign times the scale: the solver minimizes
    /// `objective / factor`.
    fn set_objective(&mut self, objective: Sym, factor: f64, scale_supplied: bool) {
        self.check_owned(objective);
        self.objective = Some((objective.node() / factor, factor));
        self.objective_scale_supplied = scale_supplied;
    }

    /// All symbols created in `category`, in creation order (empty if none).
    pub fn category(&self, category: &str) -> Vec<Sym> {
        self.categories.get(category).cloned().unwrap_or_default()
    }

    /// Names of the categories that have variables, sorted.
    pub fn category_names(&self) -> Vec<&str> {
        self.categories.keys().map(String::as_str).collect()
    }

    /// Whether variables of `category` are frozen.
    pub fn is_category_frozen(&self, category: &str) -> bool {
        self.frozen_categories.iter().any(|c| c == category)
    }

    /// Number of decision variables the solver sees (frozen ones excluded).
    pub const fn n_variables(&self) -> usize {
        self.x.len()
    }

    /// Number of constraints.
    pub const fn n_constraints(&self) -> usize {
        self.g.len()
    }

    /// Solves the problem from the initial guesses with the solver chosen
    /// in `options`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if the problem has no decision variables, the
    /// solver is not available ([`solver_available`]), an option is out of
    /// range, or qpOASES is asked to solve a problem that is not a QP;
    /// [`Error::Casadi`] if CasADi cannot build the solver; and
    /// [`Error::Solve`] with the solver's statistics if it does not report
    /// success. No solution is returned on failure.
    pub fn solve(&self, options: &SolveOptions) -> Result<Solution> {
        self.solve_from(options, None)
    }

    /// Solves from `warm`'s primal and dual point if given, else from the
    /// initial guesses.
    fn solve_from(&self, options: &SolveOptions, warm: Option<&Solution>) -> Result<Solution> {
        if self.x.is_empty() {
            return Err(Error::Invalid(
                "the problem has no decision variables".to_owned(),
            ));
        }
        let x = column(&self.x);
        let p = column(&self.p);
        let (f, factor) = self
            .objective
            .clone()
            .unwrap_or_else(|| (ca::SX::from(0.0), 1.0));
        let g = column(&self.g);
        options::require(options.solver)?;
        let mut opts = options.to_casadi()?;
        if warm.is_some() && options.solver == Solver::Ipopt {
            opts.insert("ipopt.warm_start_init_point", "yes");
            opts.insert("ipopt.warm_start_bound_push", WARM_PUSH);
            opts.insert("ipopt.warm_start_mult_bound_push", WARM_PUSH);
            opts.insert("ipopt.mu_init", WARM_MU_INIT);
        }
        if options.solver == Solver::QpOases && !(ca::is_quadratic(&f, &x) && ca::is_linear(&g, &x))
        {
            return Err(Error::Invalid(
                "qpOASES needs a quadratic objective and linear constraints".to_owned(),
            ));
        }
        let solver = ca::catch(|| {
            let problem = dict! {"x" => &x, "p" => &p, "f" => &f, "g" => &g};
            if options.solver == Solver::QpOases {
                ca::qpsol_with("opti", options.solver.name(), &problem, &opts)
            } else {
                ca::nlpsol_with("opti", options.solver.name(), &problem, &opts)
            }
        })?;
        // Solver inputs, in order: x0, p, lbx, ubx, lbg, ubg, lam_x0, lam_g0.
        let zeros = (vec![0.0; self.x.len()], vec![0.0; self.g.len()]);
        let (start, multipliers) = warm.map_or((&self.x0, (&zeros.0, &zeros.1)), |w| {
            (&w.x_values, (&w.lam_x, &w.lam_g))
        });
        let args: Vec<ca::DM> = [
            start,
            &self.p_values,
            &self.lbx,
            &self.ubx,
            &self.lbg,
            &self.ubg,
            multipliers.0,
            multipliers.1,
        ]
        .into_iter()
        .map(|v| ca::DM::from(v.clone()))
        .collect();
        let out: Vec<ca::DM> = solver.call(args)?;
        let stats = SolveStats::from_casadi(&solver.stats());
        if !stats.success {
            return Err(Error::Solve(Box::new(stats)));
        }
        // nlpsol outputs x, f, g, lam_x, lam_g; qpsol outputs x, cost, lam_a, lam_x.
        let outputs = match (options.solver, out.as_slice()) {
            (Solver::QpOases, [x_opt, f_opt, lam_g, lam_x, ..])
            | (_, [x_opt, f_opt, _, lam_x, lam_g, ..]) => Some((x_opt, f_opt, lam_x, lam_g)),
            _ => None,
        };
        let Some((x_opt, f_opt, lam_x, lam_g)) = outputs else {
            return Err(Error::Casadi(
                "the solver returned too few outputs".to_owned(),
            ));
        };
        Ok(Solution {
            frame: self.frame_id(),
            x,
            p,
            x_values: ca::densify(x_opt).nonzeros(),
            lam_x: ca::densify(lam_x).nonzeros(),
            lam_g: ca::densify(lam_g).nonzeros(),
            p_values: self.p_values.clone(),
            objective: f_opt.to_double() * factor,
            stats,
            _lock: casadi_lock(),
        })
    }

    /// Whether `s` was created in this problem.
    pub(crate) const fn owns(&self, s: Sym) -> bool {
        self.frame.owns(s)
    }

    fn check_owned(&self, s: Sym) {
        assert!(
            self.owns(s),
            "mercury::Sym from another trace used in this Opti"
        );
    }

    const fn frame_id(&self) -> FrameId {
        FrameId(self.frame.id())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FrameId(u64);

/// The result of a successful [`Opti::solve`].
///
/// Evaluate any expression of the problem (variables included) at the
/// solution with [`value`](Self::value) or [`values`](Self::values).
pub struct Solution {
    frame: FrameId,
    x: ca::SX,
    p: ca::SX,
    x_values: Vec<f64>,
    /// Multipliers of the variable bounds and constraints, for warm starts.
    lam_x: Vec<f64>,
    lam_g: Vec<f64>,
    p_values: Vec<f64>,
    objective: f64,
    stats: SolveStats,
    /// Declared last so it is released after `x` and `p` are dropped.
    _lock: CasadiLock,
}

impl Clone for Solution {
    fn clone(&self) -> Self {
        let lock = casadi_lock();
        Self {
            frame: self.frame,
            x: self.x.clone(),
            p: self.p.clone(),
            x_values: self.x_values.clone(),
            lam_x: self.lam_x.clone(),
            lam_g: self.lam_g.clone(),
            p_values: self.p_values.clone(),
            objective: self.objective,
            stats: self.stats.clone(),
            _lock: lock,
        }
    }
}

impl std::fmt::Debug for Solution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Solution")
            .field("objective", &self.objective)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl Solution {
    /// Value of `expr` at the solution.
    ///
    /// # Errors
    /// [`Error::Casadi`] if evaluation fails.
    ///
    /// # Panics
    /// If `expr` does not belong to the `Opti` that produced this solution,
    /// or that `Opti` is not the active trace.
    pub fn value(&self, expr: Sym) -> Result<f64> {
        Ok(self.values(&[expr])?[0])
    }

    /// Values of `exprs` at the solution.
    ///
    /// # Errors
    /// As [`value`](Self::value).
    ///
    /// # Panics
    /// As [`value`](Self::value).
    pub fn values(&self, exprs: &[Sym]) -> Result<Vec<f64>> {
        for e in exprs {
            assert!(
                e.frame_id() == self.frame.0,
                "mercury::Sym from another trace used with this Solution"
            );
        }
        let out = Sym::column(exprs);
        let f = ca::catch(|| ca::Function::new("value", vec![&self.x, &self.p], vec![&out]))?;
        let result: Vec<ca::DM> = f.call(vec![
            ca::DM::from(self.x_values.clone()),
            ca::DM::from(self.p_values.clone()),
        ])?;
        Ok(ca::densify(&result[0]).nonzeros())
    }

    /// The objective at the solution, as written (unscaled, and not negated
    /// for [`Opti::maximize`]).
    pub const fn objective(&self) -> f64 {
        self.objective
    }

    /// The solver's statistics.
    pub const fn stats(&self) -> &SolveStats {
        &self.stats
    }

    /// Iterations taken, if the solver reports them.
    pub const fn iterations(&self) -> Option<usize> {
        self.stats.iterations
    }

    /// Objective evaluations, if the solver reports them.
    pub const fn n_function_evals(&self) -> Option<usize> {
        self.stats.n_eval_f
    }
}

/// IPOPT's bound push and initial barrier parameter for a warm start: small,
/// so the start stays at the previous optimum.
const WARM_PUSH: f64 = 1e-9;
const WARM_MU_INIT: f64 = 1e-6;

fn column(xs: &[ca::SX]) -> ca::SX {
    if xs.is_empty() {
        ca::SX::zeros_with(0, 1)
    } else {
        ca::vertcat(xs.to_vec())
    }
}

/// `max(|init|, |finite bounds|, 1)`, as in Metis.
fn default_scale(init: &[f64], lower: f64, upper: f64) -> f64 {
    init.iter()
        .chain([lower, upper].iter().filter(|b| b.is_finite()))
        .fold(1.0, |m: f64, v| m.max(v.abs()))
}

fn positive_scale(what: &str, scale: f64) -> Result<f64> {
    if scale > 0.0 && scale.is_finite() {
        Ok(scale)
    } else {
        Err(Error::Invalid(format!(
            "{what} scale must be positive and finite, got {scale}"
        )))
    }
}

fn check_bounds(what: &str, lower: f64, upper: f64) -> Result<()> {
    let empty = lower > upper || lower == f64::INFINITY || upper == f64::NEG_INFINITY;
    if lower.is_nan() || upper.is_nan() || empty {
        Err(Error::Invalid(format!(
            "{what} bounds [{lower}, {upper}] are empty or NaN"
        )))
    } else {
        Ok(())
    }
}

fn check_finite(what: &str, values: &[f64]) -> Result<()> {
    values.iter().find(|v| !v.is_finite()).map_or(Ok(()), |v| {
        Err(Error::Invalid(format!("{what} {v} is not finite")))
    })
}

fn check_derivative_grid(n: usize, with_respect_to: &[f64]) -> Result<()> {
    expect_len(
        || "derivative: grid length".to_owned(),
        n,
        with_respect_to.len(),
    )?;
    if n < 2 {
        return Err(Error::Invalid(format!(
            "derivative: needs at least 2 points, got {n}"
        )));
    }
    check_finite("derivative grid point", with_respect_to)
}

fn check_not_nan(what: &str, values: &[f64]) -> Result<()> {
    if values.iter().any(|v| v.is_nan()) {
        Err(Error::Invalid(format!("{what} is NaN")))
    } else {
        Ok(())
    }
}

fn to_i64(n: usize) -> i64 {
    i64::try_from(n).expect("length exceeds i64::MAX")
}
