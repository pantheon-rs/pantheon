//! Parametric sweeps: one solve per parameter value, each warm-started from
//! the previous converged point.

use super::{Opti, Solution, SolveOptions};
use crate::{Error, Result, Sym};

/// The result of [`Opti::solve_sweep`]: one entry per parameter value, in
/// order. A point that failed keeps its error; nothing is dropped.
#[derive(Clone, Debug)]
pub struct SweepResult {
    parameter_values: Vec<f64>,
    points: Vec<Result<Solution>>,
}

impl SweepResult {
    /// The swept parameter values.
    pub fn parameter_values(&self) -> &[f64] {
        &self.parameter_values
    }

    /// Each point's solution or error, in sweep order.
    pub fn points(&self) -> &[Result<Solution>] {
        &self.points
    }

    /// Number of points.
    pub const fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the sweep had no points.
    pub const fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Whether every point converged.
    pub fn all_converged(&self) -> bool {
        self.points.iter().all(Result::is_ok)
    }

    /// The solution at point `i`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `i` is out of range; otherwise the point's own
    /// error if it failed.
    pub fn solution(&self, i: usize) -> Result<&Solution> {
        match self.points.get(i) {
            Some(Ok(s)) => Ok(s),
            Some(Err(e)) => Err(e.clone()),
            None => Err(Error::Invalid(format!(
                "sweep point {i} is out of range for {} points",
                self.len()
            ))),
        }
    }

    /// The error at each point, `None` where it converged.
    pub fn errors(&self) -> Vec<Option<&Error>> {
        self.points.iter().map(|p| p.as_ref().err()).collect()
    }

    /// Objective at each point, `None` where it failed.
    pub fn objectives(&self) -> Vec<Option<f64>> {
        self.points
            .iter()
            .map(|p| p.as_ref().ok().map(Solution::objective))
            .collect()
    }

    /// Solver iterations at each point, failed points included when the
    /// solver reported them.
    pub fn iterations(&self) -> Vec<Option<usize>> {
        self.points
            .iter()
            .map(|p| match p {
                Ok(s) => s.iterations(),
                Err(Error::Solve(stats)) => stats.iterations,
                Err(_) => None,
            })
            .collect()
    }

    /// Sum of the reported iterations over all points.
    pub fn total_iterations(&self) -> usize {
        self.iterations().into_iter().flatten().sum()
    }

    /// `expr` at each point, `None` where it failed.
    ///
    /// # Errors
    /// [`Error::Casadi`] if evaluation fails.
    ///
    /// # Panics
    /// If `expr` belongs to another problem.
    pub fn values(&self, expr: Sym) -> Result<Vec<Option<f64>>> {
        self.points
            .iter()
            .map(|p| p.as_ref().ok().map(|s| s.value(expr)).transpose())
            .collect()
    }
}

impl Opti {
    /// Solves once per element of `values`, with `parameter` set to it.
    /// Each solve after a converged one starts from that solution's primal
    /// and dual point (an IPOPT warm start); after a failure, or for the
    /// first point, it starts from the initial guesses. `parameter` is
    /// restored to its value before the sweep.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `parameter` is not a parameter of this problem,
    /// a value is NaN, or the problem has no decision variables. Failures of
    /// individual points are recorded in the result, not returned.
    pub fn solve_sweep(
        &mut self,
        parameter: Sym,
        values: &[f64],
        options: &SolveOptions,
    ) -> Result<SweepResult> {
        let i = self.parameter_index(parameter)?;
        if values.iter().any(|v| v.is_nan()) {
            return Err(Error::Invalid("sweep value is NaN".to_owned()));
        }
        if self.x.is_empty() {
            return Err(Error::Invalid(
                "the problem has no decision variables".to_owned(),
            ));
        }
        let original = self.p_values[i];
        let mut points: Vec<Result<Solution>> = Vec::with_capacity(values.len());
        for v in values {
            self.p_values[i] = *v;
            let warm = points.last().and_then(|p| p.as_ref().ok());
            let point = self.solve_from(options, warm);
            points.push(point);
        }
        self.p_values[i] = original;
        Ok(SweepResult {
            parameter_values: values.to_vec(),
            points,
        })
    }
}
