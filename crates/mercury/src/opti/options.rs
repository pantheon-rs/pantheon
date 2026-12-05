//! Solver selection and typed options for [`Opti::solve`](super::Opti::solve).

use casadi as ca;

use crate::lock::casadi_lock;
use crate::{Error, Result};

/// The solver behind [`Opti::solve`](super::Opti::solve).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Solver {
    /// IPOPT interior point method (CasADi `nlpsol`), for any NLP.
    #[default]
    Ipopt,
    /// SNOPT sequential quadratic programming (CasADi `nlpsol`); a
    /// commercial plugin that the pinned CasADi build does not ship.
    Snopt,
    /// qpOASES active set method (CasADi `qpsol`), for problems with a
    /// quadratic objective and linear constraints only.
    QpOases,
}

impl Solver {
    /// CasADi's plugin name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ipopt => "ipopt",
            Self::Snopt => "snopt",
            Self::QpOases => "qpoases",
        }
    }
}

impl std::fmt::Display for Solver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Whether CasADi can load `solver`'s plugin in this build.
pub fn solver_available(solver: Solver) -> bool {
    let _lock = casadi_lock();
    let name = solver.name();
    match solver {
        Solver::Ipopt | Solver::Snopt => ca::catch(|| ca::load_nlpsol(name)).is_ok(),
        Solver::QpOases => ca::catch(|| ca::load_conic(name)).is_ok(),
    }
}

/// Fails with [`Error::Invalid`] naming `solver` unless it is available.
pub(super) fn require(solver: Solver) -> Result<()> {
    if solver_available(solver) {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "solver '{solver}' is not available in this CasADi build"
        )))
    }
}

/// IPOPT's sparse symmetric linear solver (`linear_solver`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LinearSolver {
    /// MUMPS, bundled with CasADi.
    #[default]
    Mumps,
    /// HSL MA27, loaded from `libhsl` at run time.
    Ma27,
    /// HSL MA57, loaded from `libhsl` at run time.
    Ma57,
    /// HSL MA77, loaded from `libhsl` at run time.
    Ma77,
    /// HSL MA86, loaded from `libhsl` at run time.
    Ma86,
    /// HSL MA97, loaded from `libhsl` at run time.
    Ma97,
    /// Pardiso, loaded from a user-provided library at run time.
    Pardiso,
    /// SPRAL.
    Spral,
}

impl LinearSolver {
    const fn name(self) -> &'static str {
        match self {
            Self::Mumps => "mumps",
            Self::Ma27 => "ma27",
            Self::Ma57 => "ma57",
            Self::Ma77 => "ma77",
            Self::Ma86 => "ma86",
            Self::Ma97 => "ma97",
            Self::Pardiso => "pardiso",
            Self::Spral => "spral",
        }
    }
}

/// IPOPT's barrier parameter update (`mu_strategy`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MuStrategy {
    /// Adaptive update, as in Metis.
    #[default]
    Adaptive,
    /// Monotone Fiacco-McCormick decrease, IPOPT's own default.
    Monotone,
}

impl MuStrategy {
    const fn name(self) -> &'static str {
        match self {
            Self::Adaptive => "adaptive",
            Self::Monotone => "monotone",
        }
    }
}

/// Options only IPOPT reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IpoptOptions {
    /// Linear solver for the step computation. HSL and Pardiso solvers that
    /// fail to load make the solve fail with status `"Invalid_Option"`.
    pub linear_solver: LinearSolver,
    /// Barrier parameter strategy.
    pub mu_strategy: MuStrategy,
}

/// Options only SNOPT reads; SNOPT ignores [`SolveOptions::max_iter`] and
/// [`SolveOptions::tol`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnoptOptions {
    /// Maximum major (outer) iterations.
    pub major_iterations_limit: usize,
    /// Maximum minor (QP) iterations per major iteration.
    pub minor_iterations_limit: usize,
    /// Optimality tolerance.
    pub major_optimality_tolerance: f64,
    /// Constraint feasibility tolerance.
    pub major_feasibility_tolerance: f64,
    /// Major print level when not verbose: 0 silent, 1 summary, more for
    /// detail.
    pub print_level: usize,
}

impl Default for SnoptOptions {
    fn default() -> Self {
        Self {
            major_iterations_limit: 1000,
            minor_iterations_limit: 500,
            major_optimality_tolerance: 1e-6,
            major_feasibility_tolerance: 1e-6,
            print_level: 0,
        }
    }
}

/// Options for [`Opti::solve`](super::Opti::solve).
#[derive(Debug, Clone, PartialEq)]
pub struct SolveOptions {
    /// Which solver to use.
    pub solver: Solver,
    /// Maximum iterations: IPOPT's `max_iter`, qpOASES's working-set
    /// recalculations (`nWSR`).
    pub max_iter: usize,
    /// IPOPT's convergence tolerance (`tol`).
    pub tol: f64,
    /// Maximum CPU time in seconds (IPOPT and qpOASES).
    pub max_cpu_time: f64,
    /// Print the solver's log.
    pub verbose: bool,
    /// IPOPT-only options.
    pub ipopt: IpoptOptions,
    /// SNOPT-only options.
    pub snopt: SnoptOptions,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            solver: Solver::Ipopt,
            max_iter: 1000,
            tol: 1e-8,
            max_cpu_time: 1e20,
            verbose: false,
            ipopt: IpoptOptions::default(),
            snopt: SnoptOptions::default(),
        }
    }
}

impl SolveOptions {
    /// The CasADi options dictionary for the chosen solver.
    pub(super) fn to_casadi(&self) -> Result<ca::rt::Dict> {
        let int = |what: &str, n: usize| {
            i64::try_from(n).map_err(|_| Error::Invalid(format!("{what} exceeds i64::MAX")))
        };
        let positive = |what: &str, v: f64| {
            if v > 0.0 && !v.is_nan() {
                Ok(v)
            } else {
                Err(Error::Invalid(format!("{what} must be positive, got {v}")))
            }
        };
        let mut d = ca::rt::Dict::new();
        d.insert("error_on_fail", false);
        d.insert("print_time", self.verbose);
        match self.solver {
            Solver::Ipopt => {
                d.insert("ipopt.print_level", if self.verbose { 5_i64 } else { 0 });
                d.insert("ipopt.sb", "yes");
                d.insert("ipopt.max_iter", int("max_iter", self.max_iter)?);
                d.insert("ipopt.tol", positive("tol", self.tol)?);
                d.insert(
                    "ipopt.max_cpu_time",
                    positive("max_cpu_time", self.max_cpu_time)?,
                );
                d.insert("ipopt.linear_solver", self.ipopt.linear_solver.name());
                d.insert("ipopt.mu_strategy", self.ipopt.mu_strategy.name());
            }
            Solver::Snopt => {
                let s = &self.snopt;
                d.insert(
                    "snopt.Major_iterations_limit",
                    int("major_iterations_limit", s.major_iterations_limit)?,
                );
                d.insert(
                    "snopt.Minor_iterations_limit",
                    int("minor_iterations_limit", s.minor_iterations_limit)?,
                );
                d.insert(
                    "snopt.Major_optimality_tolerance",
                    positive("major_optimality_tolerance", s.major_optimality_tolerance)?,
                );
                d.insert(
                    "snopt.Major_feasibility_tolerance",
                    positive("major_feasibility_tolerance", s.major_feasibility_tolerance)?,
                );
                let (major, minor) = if self.verbose {
                    (1, 1)
                } else {
                    (int("print_level", s.print_level)?, 0)
                };
                d.insert("snopt.Major_print_level", major);
                d.insert("snopt.Minor_print_level", minor);
            }
            Solver::QpOases => {
                d.insert("nWSR", int("max_iter", self.max_iter)?);
                d.insert("CPUtime", positive("max_cpu_time", self.max_cpu_time)?);
                d.insert("printLevel", if self.verbose { "medium" } else { "none" });
            }
        }
        Ok(d)
    }
}
