//! Scaling diagnostics: magnitudes of variables, objective and constraints
//! at the initial guess, relative to the scales the solver sees.

use std::fmt;

use casadi as ca;

use super::{Opti, column, default_scale};
use crate::{Error, Result};

/// How serious a scaling issue is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalingLevel {
    /// Worth a look; the solver may still converge.
    Warning,
    /// Likely to slow or break the solve.
    Critical,
}

/// What a scaling issue is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalingKind {
    /// One decision-variable block.
    Variable,
    /// One constraint row.
    Constraint,
    /// The objective.
    Objective,
    /// The problem as a whole.
    Summary,
}

/// Thresholds for [`Opti::analyze_scaling`]. A normalized magnitude is
/// `|value| / scale`, the size the solver sees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalingOptions {
    /// Warn when a nonzero variable's normalized initial guess is below this.
    pub normalized_low_warn: f64,
    /// Warn when a normalized magnitude exceeds this.
    pub normalized_high_warn: f64,
    /// Report [`ScalingLevel::Critical`] when it exceeds this.
    pub normalized_high_critical: f64,
    /// Warn when the largest variable scale over the smallest exceeds this.
    pub variable_scale_ratio_warn: f64,
}

impl Default for ScalingOptions {
    fn default() -> Self {
        Self {
            normalized_low_warn: 1e-3,
            normalized_high_warn: 1e3,
            normalized_high_critical: 1e6,
            variable_scale_ratio_warn: 1e6,
        }
    }
}

/// One finding of [`Opti::analyze_scaling`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScalingIssue {
    /// Severity.
    pub level: ScalingLevel,
    /// What the issue is about.
    pub kind: ScalingKind,
    /// Variable block or constraint row; `None` for the objective and the
    /// summary.
    pub index: Option<usize>,
    /// What went wrong.
    pub message: String,
    /// Magnitude in the problem's own units.
    pub raw_magnitude: f64,
    /// The scale currently applied.
    pub applied_scale: f64,
    /// `raw_magnitude / applied_scale` (for the summary, the scale ratio).
    pub normalized_magnitude: f64,
    /// A scale that would bring the normalized magnitude near 1.
    pub suggested_scale: f64,
}

impl ScalingIssue {
    /// A short name for what the issue is about, e.g. `variable[2]`.
    pub fn label(&self) -> String {
        match (self.kind, self.index) {
            (ScalingKind::Variable, Some(i)) => format!("variable[{i}]"),
            (ScalingKind::Constraint, Some(i)) => format!("constraint[{i}]"),
            (ScalingKind::Objective, _) => "objective".to_owned(),
            _ => "variables".to_owned(),
        }
    }
}

/// Scaling of one decision-variable block (one call to
/// [`Opti::variables`](super::Opti::variables) that was not frozen).
#[derive(Clone, Debug, PartialEq)]
pub struct VariableScaling {
    /// Number of elements.
    pub size: usize,
    /// Category.
    pub category: String,
    /// Whether the caller gave the scale.
    pub user_supplied_scale: bool,
    /// Scale applied.
    pub scale: f64,
    /// Mean of `|initial guess|`.
    pub init_abs_mean: f64,
    /// Largest `|initial guess|`.
    pub init_abs_max: f64,
    /// Lower bound, if finite.
    pub lower_bound: Option<f64>,
    /// Upper bound, if finite.
    pub upper_bound: Option<f64>,
    /// `max(|initial guess|, |finite bounds|, 1)`.
    pub suggested_scale: f64,
}

impl VariableScaling {
    /// `init_abs_mean / scale`.
    pub fn normalized_init_abs_mean(&self) -> f64 {
        self.init_abs_mean / self.scale
    }

    /// `init_abs_max / scale`.
    pub fn normalized_init_abs_max(&self) -> f64 {
        self.init_abs_max / self.scale
    }
}

/// Recorded when a block is created, so the report sees the guess the
/// caller wrote.
pub(super) type VariableBlock = VariableScaling;

impl VariableScaling {
    pub(super) fn new(
        init: &[f64],
        category: &str,
        scale: f64,
        user_supplied_scale: bool,
        lower: f64,
        upper: f64,
    ) -> Self {
        let abs = init.iter().map(|v| v.abs());
        let finite = |b: f64| b.is_finite().then_some(b);
        Self {
            size: init.len(),
            category: category.to_owned(),
            user_supplied_scale,
            scale,
            init_abs_mean: abs.clone().sum::<f64>() / len(init.len()),
            init_abs_max: abs.fold(0.0, f64::max),
            lower_bound: finite(lower),
            upper_bound: finite(upper),
            suggested_scale: default_scale(init, lower, upper),
        }
    }
}

/// Scaling of one constraint row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintScaling {
    /// Lower bound, if finite.
    pub lower_bound: Option<f64>,
    /// Upper bound, if finite.
    pub upper_bound: Option<f64>,
    /// Constraint value at the initial guess.
    pub value_at_initial: f64,
    /// Scale applied.
    pub scale: f64,
    /// `max(|value|, |finite bounds|, 1) / scale`.
    pub normalized_magnitude: f64,
    /// Distance outside the bounds, divided by the scale.
    pub normalized_violation: f64,
    /// `max(|value|, |finite bounds|, 1)`.
    pub suggested_scale: f64,
}

impl ConstraintScaling {
    /// Whether the row is an equality: finite bounds that are equal, with
    /// `-0.0` and `0.0` the same bound.
    #[allow(clippy::float_cmp)] // Equal bounds, not close ones.
    pub fn is_equality(&self) -> bool {
        matches!((self.lower_bound, self.upper_bound), (Some(l), Some(u)) if l == u)
    }
}

/// Scaling of the objective.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjectiveScaling {
    /// Whether the objective is maximized.
    pub maximize: bool,
    /// Whether the caller gave the scale.
    pub user_supplied_scale: bool,
    /// Objective at the initial guess, as written.
    pub value_at_initial: f64,
    /// Scale applied.
    pub scale: f64,
    /// `|value_at_initial| / scale`.
    pub normalized_value: f64,
    /// `max(|value_at_initial|, 1)`.
    pub suggested_scale: f64,
}

/// Problem-wide numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalingSummary {
    /// Decision-variable blocks.
    pub variable_blocks: usize,
    /// Constraint rows.
    pub scalar_constraints: usize,
    /// Structural nonzeros of the constraint Jacobian.
    pub jacobian_nnz: usize,
    /// `jacobian_nnz / (n_variables · n_constraints)`.
    pub jacobian_density: f64,
    /// Smallest variable scale (1 with no variables).
    pub min_variable_scale: f64,
    /// Largest variable scale (1 with no variables).
    pub max_variable_scale: f64,
    /// `max_variable_scale / min_variable_scale`.
    pub variable_scale_ratio: f64,
}

/// The result of [`Opti::analyze_scaling`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScalingReport {
    /// Problem-wide numbers.
    pub summary: ScalingSummary,
    /// The objective, if one is set.
    pub objective: Option<ObjectiveScaling>,
    /// One entry per decision-variable block, in creation order.
    pub variables: Vec<VariableScaling>,
    /// One entry per constraint row, in creation order.
    pub constraints: Vec<ConstraintScaling>,
    /// Findings, variables first, then the summary, objective and
    /// constraints.
    pub issues: Vec<ScalingIssue>,
}

impl ScalingReport {
    /// Whether anything was flagged.
    pub const fn has_issues(&self) -> bool {
        !self.issues.is_empty()
    }

    /// Whether anything was flagged [`ScalingLevel::Critical`].
    pub fn has_critical(&self) -> bool {
        self.issues
            .iter()
            .any(|i| i.level == ScalingLevel::Critical)
    }
}

impl fmt::Display for ScalingReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = &self.summary;
        writeln!(
            f,
            "scaling: {} variable blocks, {} constraints, Jacobian {} nonzeros ({:.1}% dense)",
            s.variable_blocks,
            s.scalar_constraints,
            s.jacobian_nnz,
            100.0 * s.jacobian_density
        )?;
        writeln!(
            f,
            "variable scales {:.3e} to {:.3e} (ratio {:.3e})",
            s.min_variable_scale, s.max_variable_scale, s.variable_scale_ratio
        )?;
        if let Some(o) = &self.objective {
            writeln!(
                f,
                "objective {:.3e} at the initial guess, scale {:.3e}",
                o.value_at_initial, o.scale
            )?;
        }
        if self.issues.is_empty() {
            return write!(f, "no scaling issues");
        }
        write!(f, "{} issues:", self.issues.len())?;
        for i in &self.issues {
            let level = match i.level {
                ScalingLevel::Warning => "warning",
                ScalingLevel::Critical => "CRITICAL",
            };
            write!(
                f,
                "\n  {level} {}: {} (magnitude {:.3e}, scale {:.3e}, normalized {:.3e}; suggested scale {:.3e})",
                i.label(),
                i.message,
                i.raw_magnitude,
                i.applied_scale,
                i.normalized_magnitude,
                i.suggested_scale
            )?;
        }
        Ok(())
    }
}

impl Opti {
    /// Magnitudes of the variables, objective and constraints at the
    /// initial guess and current parameter values, relative to their
    /// scales, with issues flagged against `options` and suggested scales.
    /// Frozen variables are parameters and are not listed.
    ///
    /// # Errors
    /// [`Error::Invalid`] if a threshold is not positive or the critical
    /// threshold is below the warning one; [`Error::Casadi`] if evaluation
    /// fails.
    pub fn analyze_scaling(&self, options: &ScalingOptions) -> Result<ScalingReport> {
        check_options(options)?;
        let x = column(&self.x);
        let g = column(&self.g);
        let (f0, g0) = self.evaluate_at_initial(&x, &g)?;

        let mut issues: Vec<ScalingIssue> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, v)| variable_issue(i, v, options))
            .collect();
        let (min_scale, max_scale) = self
            .blocks
            .iter()
            .fold(None, |acc: Option<(f64, f64)>, v| {
                Some(acc.map_or((v.scale, v.scale), |(lo, hi)| {
                    (lo.min(v.scale), hi.max(v.scale))
                }))
            })
            .unwrap_or((1.0, 1.0));
        let summary_issue = flag(
            ScalingLevel::Warning,
            ScalingKind::Summary,
            None,
            "variable scales span many orders of magnitude",
            max_scale,
            min_scale,
            max_scale,
        );
        if summary_issue.normalized_magnitude > options.variable_scale_ratio_warn {
            issues.push(summary_issue);
        }

        let objective = self.objective_scaling(f0);
        issues.extend(
            objective
                .iter()
                .filter(|o| o.normalized_value > options.normalized_high_warn)
                .map(|o| {
                    flag(
                        level(o.normalized_value, options),
                        ScalingKind::Objective,
                        None,
                        "objective is large relative to its scale",
                        o.value_at_initial.abs(),
                        o.scale,
                        o.suggested_scale,
                    )
                }),
        );

        let constraints: Vec<ConstraintScaling> = g0
            .iter()
            .enumerate()
            .map(|(i, value)| self.constraint_row(i, *value))
            .collect();
        issues.extend(
            constraints
                .iter()
                .enumerate()
                .filter(|(_, c)| c.normalized_magnitude > options.normalized_high_warn)
                .map(|(i, c)| {
                    flag(
                        level(c.normalized_magnitude, options),
                        ScalingKind::Constraint,
                        Some(i),
                        "constraint value or bound is large relative to its scale",
                        c.suggested_scale,
                        c.scale,
                        c.suggested_scale,
                    )
                }),
        );

        let jacobian_nnz = if self.x.is_empty() || self.g.is_empty() {
            0
        } else {
            usize::try_from(ca::catch(|| ca::jacobian_sparsity(&g, &x).nnz())?).unwrap_or(0)
        };
        let cells = self.x.len() * self.g.len();
        Ok(ScalingReport {
            summary: ScalingSummary {
                variable_blocks: self.blocks.len(),
                scalar_constraints: self.g.len(),
                jacobian_nnz,
                jacobian_density: if cells == 0 {
                    0.0
                } else {
                    len(jacobian_nnz) / len(cells)
                },
                min_variable_scale: min_scale,
                max_variable_scale: max_scale,
                variable_scale_ratio: max_scale / min_scale,
            },
            objective,
            variables: self.blocks.clone(),
            constraints,
            issues,
        })
    }

    /// The solver's objective and constraint values at the initial guess.
    fn evaluate_at_initial(&self, x: &ca::SX, g: &ca::SX) -> Result<(f64, Vec<f64>)> {
        let p = column(&self.p);
        let f = self
            .objective
            .as_ref()
            .map_or_else(|| ca::SX::from(0.0), |(f, _)| f.clone());
        let at_initial = ca::catch(|| ca::Function::new("scaling", vec![x, &p], vec![&f, g]))?;
        let out: Vec<ca::DM> = at_initial.call(vec![
            ca::DM::from(self.x0.clone()),
            ca::DM::from(self.p_values.clone()),
        ])?;
        let [f0, g0, ..] = out.as_slice() else {
            return Err(Error::Casadi(
                "scaling function returned too few outputs".to_owned(),
            ));
        };
        let g_values = if self.g.is_empty() {
            Vec::new()
        } else {
            ca::densify(g0).nonzeros()
        };
        Ok((f0.to_double(), g_values))
    }

    /// The objective in the caller's units, from its solver-side value.
    fn objective_scaling(&self, solver_value: f64) -> Option<ObjectiveScaling> {
        self.objective.as_ref().map(|(_, factor)| {
            let scale = factor.abs();
            let value = solver_value * factor;
            ObjectiveScaling {
                maximize: *factor < 0.0,
                user_supplied_scale: self.objective_scale_supplied,
                value_at_initial: value,
                scale,
                normalized_value: value.abs() / scale,
                suggested_scale: value.abs().max(1.0),
            }
        })
    }

    /// Row `i` in the caller's units, from its solver-side value.
    fn constraint_row(&self, i: usize, solver_value: f64) -> ConstraintScaling {
        let scale = self.g_scale[i];
        let finite = |b: f64| b.is_finite().then_some(b * scale);
        let (lower, upper) = (finite(self.lbg[i]), finite(self.ubg[i]));
        let value = solver_value * scale;
        let magnitude = [lower, upper]
            .into_iter()
            .flatten()
            .fold(value.abs().max(1.0), |m, b| m.max(b.abs()));
        let violation = lower.map_or(0.0, |l| (l - value).max(0.0))
            + upper.map_or(0.0, |u| (value - u).max(0.0));
        ConstraintScaling {
            lower_bound: lower,
            upper_bound: upper,
            value_at_initial: value,
            scale,
            normalized_magnitude: magnitude / scale,
            normalized_violation: violation / scale,
            suggested_scale: magnitude,
        }
    }
}

fn variable_issue(i: usize, v: &VariableScaling, options: &ScalingOptions) -> Option<ScalingIssue> {
    let normalized = v.normalized_init_abs_max();
    let (level, message) = if v.init_abs_max > 0.0 && normalized < options.normalized_low_warn {
        (
            ScalingLevel::Warning,
            "initial guess is much smaller than the variable scale",
        )
    } else if normalized > options.normalized_high_warn {
        (
            level(normalized, options),
            "initial guess is much larger than the variable scale",
        )
    } else {
        return None;
    };
    Some(flag(
        level,
        ScalingKind::Variable,
        Some(i),
        message,
        v.init_abs_max,
        v.scale,
        v.suggested_scale,
    ))
}

fn flag(
    level: ScalingLevel,
    kind: ScalingKind,
    index: Option<usize>,
    message: &str,
    raw: f64,
    scale: f64,
    suggested: f64,
) -> ScalingIssue {
    ScalingIssue {
        level,
        kind,
        index,
        message: message.to_owned(),
        raw_magnitude: raw,
        applied_scale: scale,
        normalized_magnitude: raw / scale,
        suggested_scale: suggested,
    }
}

fn level(normalized: f64, options: &ScalingOptions) -> ScalingLevel {
    if normalized > options.normalized_high_critical {
        ScalingLevel::Critical
    } else {
        ScalingLevel::Warning
    }
}

fn check_options(o: &ScalingOptions) -> Result<()> {
    let all_positive = [
        o.normalized_low_warn,
        o.normalized_high_warn,
        o.normalized_high_critical,
        o.variable_scale_ratio_warn,
    ]
    .iter()
    .all(|v| *v > 0.0 && !v.is_nan());
    if all_positive && o.normalized_high_critical >= o.normalized_high_warn {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "scaling thresholds must be positive with critical >= warning, got {o:?}"
        )))
    }
}

/// `n` as `f64`, exactly for any realistic size.
fn len(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}
