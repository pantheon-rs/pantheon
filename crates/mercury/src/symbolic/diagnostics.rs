//! Structural observability and identifiability: which states or parameters
//! the selected outputs cannot determine, from the Jacobian's pattern alone.

use std::collections::VecDeque;
use std::fmt;

use crate::error::expect_len;
use crate::{Error, Function, Result, Sparsity};

/// What a structural analysis asks of the analyzed input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Property {
    /// Can the outputs determine the states?
    Observability,
    /// Can the outputs determine the parameters?
    Identifiability,
}

impl Property {
    const fn subjects(self) -> &'static str {
        match self {
            Self::Observability => "states",
            Self::Identifiability => "parameters",
        }
    }

    const fn fix_hint(self) -> &'static str {
        match self {
            Self::Observability => "add sensors that depend on them or constrain/fix them",
            Self::Identifiability => "add measurements that separate them or constrain/fix them",
        }
    }
}

impl fmt::Display for Property {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Observability => "observability",
            Self::Identifiability => "identifiability",
        })
    }
}

/// A set of variables that the outputs involving them cannot all determine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeficiencyGroup {
    /// The variables (Jacobian columns), in increasing order.
    pub variables: Vec<usize>,
    /// The outputs (Jacobian rows) that involve them, in increasing order.
    pub outputs: Vec<usize>,
}

impl DeficiencyGroup {
    /// How many of the variables the outputs can determine: one per output.
    pub const fn structural_rank(&self) -> usize {
        self.outputs.len()
    }

    /// How many independent measurements or constraints the group lacks.
    pub const fn rank_deficiency(&self) -> usize {
        self.variables.len() - self.outputs.len()
    }
}

/// One finding of a structural analysis, with the variables and outputs it
/// is about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    /// A sentence naming the variables and suggesting a fix.
    pub message: String,
    /// Variables concerned (Jacobian columns).
    pub variables: Vec<usize>,
    /// Outputs concerned (Jacobian rows).
    pub outputs: Vec<usize>,
}

/// The result of a structural observability or identifiability analysis.
///
/// The analysis looks only at which outputs depend on which variables (the
/// [`sensitivity`](Self::sensitivity) pattern), so it finds deficiencies
/// that hold for every value of the model; a structurally full-rank system
/// can still be numerically singular at particular points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuralReport {
    /// What was asked.
    pub property: Property,
    /// A label per variable, e.g. `x[2]`.
    pub variable_labels: Vec<String>,
    /// A label per scalar output, e.g. `y[0]`.
    pub output_labels: Vec<String>,
    /// Pattern of the Jacobian of the outputs with respect to the variables.
    pub sensitivity: Sparsity,
    /// Size of a maximum matching of outputs to variables.
    pub structural_rank: usize,
    /// Variables no output depends on.
    pub zero_sensitivity: Vec<usize>,
    /// Groups of variables that do affect outputs, but fewer outputs than
    /// variables: every variable in a group is undetermined in some
    /// assignment of outputs to variables.
    pub groups: Vec<DeficiencyGroup>,
    /// Every variable that is zero-sensitivity or in a group, in increasing
    /// order.
    pub deficient: Vec<usize>,
    /// Findings in words, with fix hints.
    pub issues: Vec<Issue>,
}

impl StructuralReport {
    /// Analyzes a sensitivity pattern directly: rows are outputs, columns are
    /// variables, labelled by `output_labels` and `variable_labels`. Use it
    /// for patterns from [`nan_sparsity`](crate::nan_sparsity) or any other
    /// source; [`Function::structural_observability`] and
    /// [`Function::structural_identifiability`] call it on a traced model.
    ///
    /// # Errors
    /// [`Error::Shape`] if the label counts do not match the pattern.
    pub fn from_sparsity(
        property: Property,
        sensitivity: Sparsity,
        variable_labels: Vec<String>,
        output_labels: Vec<String>,
    ) -> Result<Self> {
        expect_len(
            || "variable labels".to_owned(),
            sensitivity.cols(),
            variable_labels.len(),
        )?;
        expect_len(
            || "output labels".to_owned(),
            sensitivity.rows(),
            output_labels.len(),
        )?;
        let zero_sensitivity: Vec<usize> = (0..sensitivity.cols())
            .filter(|&c| sensitivity.colind()[c] == sensitivity.colind()[c + 1])
            .collect();
        let matching = sensitivity.matching();
        let structural_rank = matching.iter().flatten().count();
        let groups = deficiency_groups(&sensitivity, &matching);
        let mut deficient: Vec<usize> = zero_sensitivity
            .iter()
            .chain(groups.iter().flat_map(|g| &g.variables))
            .copied()
            .collect();
        deficient.sort_unstable();
        let mut report = Self {
            property,
            variable_labels,
            output_labels,
            sensitivity,
            structural_rank,
            zero_sensitivity,
            groups,
            deficient,
            issues: Vec::new(),
        };
        report.issues = report.describe();
        Ok(report)
    }

    /// Number of variables, the Jacobian's columns.
    pub const fn n_variables(&self) -> usize {
        self.sensitivity.cols()
    }

    /// Number of scalar outputs, the Jacobian's rows.
    pub const fn n_outputs(&self) -> usize {
        self.sensitivity.rows()
    }

    /// How many variables the outputs cannot determine.
    pub const fn rank_deficiency(&self) -> usize {
        self.n_variables() - self.structural_rank
    }

    /// Whether the outputs can structurally determine every variable.
    pub const fn full_rank(&self) -> bool {
        self.rank_deficiency() == 0
    }

    fn describe(&self) -> Vec<Issue> {
        let hint = self.property.fix_hint();
        let mut issues = Vec::new();
        if !self.zero_sensitivity.is_empty() {
            issues.push(Issue {
                message: format!(
                    "Selected outputs have no structural dependence on {}; {hint}.",
                    join(&self.variable_labels, &self.zero_sensitivity)
                ),
                variables: self.zero_sensitivity.clone(),
                outputs: Vec::new(),
            });
        }
        for g in &self.groups {
            issues.push(Issue {
                message: format!(
                    "Selected outputs only provide structural rank {} for {} {} in {{{}}}. \
                     Add independent measurements involving {{{}}} or {hint}.",
                    g.structural_rank(),
                    g.variables.len(),
                    self.property.subjects(),
                    join(&self.variable_labels, &g.variables),
                    join(&self.output_labels, &g.outputs),
                ),
                variables: g.variables.clone(),
                outputs: g.outputs.clone(),
            });
        }
        issues
    }
}

impl fmt::Display for StructuralReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "structural {}: {} {} from {} outputs, rank {}",
            self.property,
            self.n_variables(),
            self.property.subjects(),
            self.n_outputs(),
            self.structural_rank
        )?;
        if self.full_rank() {
            return writeln!(f, " (full)");
        }
        writeln!(
            f,
            " (deficient by {}: {})",
            self.rank_deficiency(),
            join(&self.variable_labels, &self.deficient)
        )?;
        for issue in &self.issues {
            writeln!(f, "  - {}", issue.message)?;
        }
        Ok(())
    }
}

/// Observability and identifiability of one model, as requested.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiagnosticsReport {
    /// Observability of the state input, if one was given.
    pub observability: Option<StructuralReport>,
    /// Identifiability of the parameter input, if one was given.
    pub identifiability: Option<StructuralReport>,
}

impl DiagnosticsReport {
    /// Whether any requested analysis is rank-deficient.
    pub fn has_deficiency(&self) -> bool {
        [&self.observability, &self.identifiability]
            .into_iter()
            .flatten()
            .any(|r| !r.full_rank())
    }
}

impl fmt::Display for DiagnosticsReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for report in [&self.observability, &self.identifiability]
            .into_iter()
            .flatten()
        {
            write!(f, "{report}")?;
        }
        Ok(())
    }
}

impl Function {
    /// Structural observability of input `states` from the outputs `outputs`
    /// (all outputs if empty), stacked column-major in the order given.
    ///
    /// ```
    /// use mercury::Function;
    ///
    /// // Two sensors see x0 + x1 and x1; nothing sees x2.
    /// let f = Function::trace("sensors", &[("x", 3)], &["y"], |x| {
    ///     let x = &x[0];
    ///     vec![vec![x[0] + x[1], x[1]]]
    /// })?;
    /// let report = f.structural_observability(0, &[])?;
    /// assert_eq!(report.rank_deficiency(), 1);
    /// assert_eq!(report.zero_sensitivity, [2]);
    /// assert!(report.to_string().contains("x[2]"));
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] for an out-of-range or repeated index.
    pub fn structural_observability(
        &self,
        states: usize,
        outputs: &[usize],
    ) -> Result<StructuralReport> {
        self.structural_report(Property::Observability, states, outputs)
    }

    /// Structural identifiability of input `parameters` from the outputs
    /// `outputs` (all outputs if empty); see
    /// [`structural_observability`](Self::structural_observability).
    ///
    /// # Errors
    /// As [`structural_observability`](Self::structural_observability).
    pub fn structural_identifiability(
        &self,
        parameters: usize,
        outputs: &[usize],
    ) -> Result<StructuralReport> {
        self.structural_report(Property::Identifiability, parameters, outputs)
    }

    /// Observability of input `states` and identifiability of input
    /// `parameters`, each if given, from the outputs `outputs` (all if empty).
    ///
    /// # Errors
    /// [`Error::Invalid`] if neither input is given, and as
    /// [`structural_observability`](Self::structural_observability).
    pub fn structural_diagnostics(
        &self,
        states: Option<usize>,
        parameters: Option<usize>,
        outputs: &[usize],
    ) -> Result<DiagnosticsReport> {
        if states.is_none() && parameters.is_none() {
            return Err(Error::Invalid(
                "structural diagnostics need a state or a parameter input".to_owned(),
            ));
        }
        Ok(DiagnosticsReport {
            observability: states
                .map(|i| self.structural_observability(i, outputs))
                .transpose()?,
            identifiability: parameters
                .map(|i| self.structural_identifiability(i, outputs))
                .transpose()?,
        })
    }

    fn structural_report(
        &self,
        property: Property,
        input: usize,
        outputs: &[usize],
    ) -> Result<StructuralReport> {
        if input >= self.n_in() {
            return Err(Error::Invalid(format!(
                "'{}' has no input {input}",
                self.name()
            )));
        }
        let outputs: Vec<usize> = if outputs.is_empty() {
            (0..self.n_out()).collect()
        } else {
            outputs.to_vec()
        };
        for (k, &o) in outputs.iter().enumerate() {
            if outputs[..k].contains(&o) {
                return Err(Error::Invalid(format!("output {o} is selected twice")));
            }
        }
        let (rows, cols) = self.input_shape(input);
        let variable_labels = labels(&self.input_names()[input], rows, cols);
        let mut output_labels = Vec::new();
        let mut entries = Vec::new();
        for &o in &outputs {
            let block = self.jacobian_sparsity(o, input)?;
            let offset = output_labels.len();
            entries.extend(block.triplets().map(|(r, c)| (r + offset, c)));
            let (rows, cols) = self.output_shape(o);
            output_labels.extend(labels(&self.output_names()[o], rows, cols));
        }
        let sensitivity = Sparsity::from_triplets(output_labels.len(), rows * cols, &entries)?;
        StructuralReport::from_sparsity(property, sensitivity, variable_labels, output_labels)
    }
}

/// Labels for the elements of a `rows × cols` argument, column-major: the
/// bare name for a scalar, `name[i]` for a vector, `name(r,c)` otherwise.
fn labels(name: &str, rows: usize, cols: usize) -> Vec<String> {
    (0..rows * cols)
        .map(|k| match (rows, cols) {
            (1, 1) => name.to_owned(),
            (_, 1) | (1, _) => format!("{name}[{k}]"),
            _ => format!("{name}({},{})", k % rows, k / rows),
        })
        .collect()
}

fn join(labels: &[String], indices: &[usize]) -> String {
    indices
        .iter()
        .map(|&i| labels[i].as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

/// The Dulmage–Mendelsohn underdetermined part, split into connected
/// groups: columns reachable from an unmatched column by alternating paths
/// (any row of a column, then the row's matched column), with the rows on
/// those paths. Columns with no rows are left out; they are reported as
/// zero-sensitivity.
fn deficiency_groups(sp: &Sparsity, matching: &[Option<usize>]) -> Vec<DeficiencyGroup> {
    let mut col_of_row = vec![None; sp.rows()];
    for (c, r) in matching.iter().enumerate() {
        if let Some(r) = r {
            col_of_row[*r] = Some(c);
        }
    }
    let rows_of = |c: usize| &sp.row_indices()[sp.colind()[c]..sp.colind()[c + 1]];
    let mut col_in = vec![false; sp.cols()];
    let mut row_in = vec![false; sp.rows()];
    let mut queue: VecDeque<usize> = (0..sp.cols())
        .filter(|&c| matching[c].is_none() && !rows_of(c).is_empty())
        .collect();
    for &c in &queue {
        col_in[c] = true;
    }
    while let Some(c) = queue.pop_front() {
        for &r in rows_of(c) {
            if !row_in[r] {
                row_in[r] = true;
                // Every row reached is matched, or the matching would not be
                // maximum.
                let mate = col_of_row[r].expect("maximum matching covers reachable rows");
                if !col_in[mate] {
                    col_in[mate] = true;
                    queue.push_back(mate);
                }
            }
        }
    }
    // Connected components of the reached subgraph.
    let (row_ptr, col_idx) = sp.crs();
    let mut col_done = vec![false; sp.cols()];
    let mut row_done = vec![false; sp.rows()];
    let mut groups = Vec::new();
    for start in 0..sp.cols() {
        if !col_in[start] || col_done[start] {
            continue;
        }
        let (mut variables, mut outputs) = (Vec::new(), Vec::new());
        col_done[start] = true;
        let mut stack = vec![start];
        while let Some(c) = stack.pop() {
            variables.push(c);
            for &r in rows_of(c) {
                if !row_in[r] || row_done[r] {
                    continue;
                }
                row_done[r] = true;
                outputs.push(r);
                for &c2 in &col_idx[row_ptr[r]..row_ptr[r + 1]] {
                    if col_in[c2] && !col_done[c2] {
                        col_done[c2] = true;
                        stack.push(c2);
                    }
                }
            }
        }
        variables.sort_unstable();
        outputs.sort_unstable();
        groups.push(DeficiencyGroup { variables, outputs });
    }
    groups
}
