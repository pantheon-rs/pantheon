//! Sparsity patterns, graph colorings and sparse derivative evaluation.

use crate::lock::casadi_lock;
use std::fmt;

use casadi as ca;

use crate::error::expect_len;
use crate::function::to_usize;
use crate::{AdMode, Error, Function, Matrix, Result};

/// The structural nonzeros of a `rows × cols` matrix, stored compressed by
/// column (CCS): the nonzeros of column `c` are at the rows
/// `row_indices()[colind()[c]..colind()[c + 1]]`, in increasing order.
///
/// Nonzero `k` of a pattern is the `k`-th entry of [`triplets`](Self::triplets);
/// sparse values (from [`SparseJacobian`], [`SparseHessian`] or
/// [`Function::compile_sparse`]) use the same order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Sparsity {
    rows: usize,
    cols: usize,
    colind: Vec<usize>,
    row: Vec<usize>,
}

impl Sparsity {
    /// A pattern with every element nonzero.
    pub fn dense(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            colind: (0..=cols).map(|c| c * rows).collect(),
            row: (0..cols).flat_map(|_| 0..rows).collect(),
        }
    }

    /// The pattern with nonzeros at the given `(row, col)` positions, in any
    /// order; repeated positions count once.
    ///
    /// # Errors
    /// [`Error::Invalid`] for a position outside `rows × cols`.
    pub fn from_triplets(rows: usize, cols: usize, entries: &[(usize, usize)]) -> Result<Self> {
        if let Some((r, c)) = entries.iter().find(|(r, c)| *r >= rows || *c >= cols) {
            return Err(Error::Invalid(format!(
                "nonzero ({r}, {c}) is outside a {rows}x{cols} pattern"
            )));
        }
        let mut sorted: Vec<(usize, usize)> = entries.iter().map(|&(r, c)| (c, r)).collect();
        sorted.sort_unstable();
        sorted.dedup();
        let mut colind = vec![0; cols + 1];
        for &(c, _) in &sorted {
            colind[c + 1] += 1;
        }
        for c in 0..cols {
            colind[c + 1] += colind[c];
        }
        Ok(Self {
            rows,
            cols,
            colind,
            row: sorted.into_iter().map(|(_, r)| r).collect(),
        })
    }

    pub(crate) fn from_casadi(sp: &ca::Sparsity) -> Self {
        let (colind, row) = sp.get_ccs();
        Self {
            rows: to_usize(sp.size1()),
            cols: to_usize(sp.size2()),
            colind: colind.into_iter().map(to_usize).collect(),
            row: row.into_iter().map(to_usize).collect(),
        }
    }

    /// Number of rows.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Number of structural nonzeros.
    pub const fn nnz(&self) -> usize {
        self.row.len()
    }

    /// `nnz / (rows * cols)`, or `0` for an empty shape.
    #[allow(clippy::cast_precision_loss)] // Counts far below 2^52.
    pub fn density(&self) -> f64 {
        let total = self.rows * self.cols;
        if total == 0 {
            0.0
        } else {
            self.nnz() as f64 / total as f64
        }
    }

    /// Whether `(row, col)` is a structural nonzero.
    ///
    /// # Panics
    /// If `(row, col)` is outside the pattern.
    pub fn has_nz(&self, row: usize, col: usize) -> bool {
        assert!(
            row < self.rows && col < self.cols,
            "({row}, {col}) out of bounds for {}x{} pattern",
            self.rows,
            self.cols
        );
        self.column(col).binary_search(&row).is_ok()
    }

    /// Column pointers of the CCS form, `cols + 1` of them.
    pub fn colind(&self) -> &[usize] {
        &self.colind
    }

    /// Row index of each nonzero, column by column.
    pub fn row_indices(&self) -> &[usize] {
        &self.row
    }

    /// `(row, col)` of each nonzero, in storage order.
    pub fn triplets(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.cols).flat_map(move |c| self.column(c).iter().map(move |&r| (r, c)))
    }

    /// The compressed-row form `(row_ptr, col_indices)`: the nonzeros of row
    /// `r` are in the columns `col_indices[row_ptr[r]..row_ptr[r + 1]]`.
    pub fn crs(&self) -> (Vec<usize>, Vec<usize>) {
        let mut row_ptr = vec![0; self.rows + 1];
        for &r in &self.row {
            row_ptr[r + 1] += 1;
        }
        for r in 0..self.rows {
            row_ptr[r + 1] += row_ptr[r];
        }
        // Columns are visited in order, so each row's columns come out sorted.
        let mut next = row_ptr.clone();
        let mut col_indices = vec![0; self.nnz()];
        for (r, c) in self.triplets() {
            col_indices[next[r]] = c;
            next[r] += 1;
        }
        (row_ptr, col_indices)
    }

    /// A dense matrix with `values` (one per nonzero, in storage order) at
    /// the nonzeros and zeros elsewhere.
    ///
    /// # Errors
    /// [`Error::Shape`] if `values.len() != nnz()`.
    pub fn to_dense(&self, values: &[f64]) -> Result<Matrix> {
        expect_len(
            || format!("nonzeros of {}x{} pattern", self.rows, self.cols),
            self.nnz(),
            values.len(),
        )?;
        let mut data = vec![0.0; self.rows * self.cols];
        for ((r, c), v) in self.triplets().zip(values) {
            data[c * self.rows + r] = *v;
        }
        Matrix::from_column_major(self.rows, self.cols, data)
    }

    /// A text spy plot: a header with the shape, `nnz` and density, then one
    /// line per row with `*` for a nonzero and `.` otherwise. Rows and columns
    /// beyond `max_rows` and `max_cols` are elided with `⋮` and `…`.
    pub fn spy(&self, max_rows: usize, max_cols: usize) -> String {
        use fmt::Write as _;
        let (rows, cols) = (self.rows.min(max_rows), self.cols.min(max_cols));
        let more_cols = if self.cols > max_cols { "…" } else { "" };
        let rule = "─".repeat(cols);
        let mut s = format!(
            "{}x{}, nnz={} (density {:.1}%)\n┌{rule}{more_cols}┐\n",
            self.rows,
            self.cols,
            self.nnz(),
            self.density() * 100.0
        );
        let mut line = vec!['.'; cols];
        for r in 0..rows {
            line.fill('.');
            for (c, cell) in line.iter_mut().enumerate() {
                if self.has_nz(r, c) {
                    *cell = '*';
                }
            }
            let _ = writeln!(s, "│{}{more_cols}│", line.iter().collect::<String>());
        }
        if self.rows > max_rows {
            let _ = writeln!(s, "│{}{more_cols}│", "⋮".repeat(cols));
        }
        let _ = writeln!(s, "└{rule}{more_cols}┘");
        s
    }

    /// Structural rank: the size of a maximum matching between rows and
    /// columns, so an upper bound on the numeric rank of any matrix with
    /// this pattern, reached for generic values.
    pub fn structural_rank(&self) -> usize {
        self.matching().iter().flatten().count()
    }

    /// A maximum matching: entry `c` is the row matched to column `c`.
    /// Augmenting paths from each column in turn (Kuhn's algorithm).
    pub(crate) fn matching(&self) -> Vec<Option<usize>> {
        let mut col_of_row: Vec<Option<usize>> = vec![None; self.rows];
        let mut row_of_col: Vec<Option<usize>> = vec![None; self.cols];
        let mut seen = vec![usize::MAX; self.rows];
        for start in 0..self.cols {
            self.augment(start, start, &mut seen, &mut col_of_row);
        }
        for (r, c) in col_of_row.iter().enumerate() {
            if let Some(c) = c {
                row_of_col[*c] = Some(r);
            }
        }
        row_of_col
    }

    /// Looks for an augmenting path from column `c`, marking rows visited in
    /// pass `pass`. Iterative so that long chains cannot overflow the stack.
    fn augment(
        &self,
        c: usize,
        pass: usize,
        seen: &mut [usize],
        col_of_row: &mut [Option<usize>],
    ) -> bool {
        // Each frame is (column, next position in its row list).
        let mut stack = vec![(c, 0)];
        let mut path: Vec<usize> = Vec::new(); // Row taken from each frame.
        while let Some(&mut (col, ref mut next)) = stack.last_mut() {
            let rows = self.column(col);
            let Some(&r) = rows.get(*next) else {
                stack.pop();
                path.pop();
                continue;
            };
            *next += 1;
            if seen[r] == pass {
                continue;
            }
            seen[r] = pass;
            path.push(r);
            match col_of_row[r] {
                None => {
                    // Flip the path: frame k takes row path[k].
                    for (&(col, _), &row) in stack.iter().zip(&path) {
                        col_of_row[row] = Some(col);
                    }
                    return true;
                }
                Some(mate) => stack.push((mate, 0)),
            }
        }
        false
    }

    fn column(&self, c: usize) -> &[usize] {
        &self.row[self.colind[c]..self.colind[c + 1]]
    }
}

/// Shows [`spy`](Sparsity::spy) with at most 40 rows and 80 columns.
impl fmt::Display for Sparsity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.spy(40, 80))
    }
}

/// A grouping of Jacobian columns (forward mode), Jacobian rows (reverse
/// mode) or Hessian variables, one directional derivative per group.
///
/// Entries share a color only if one directional derivative along their
/// sum still recovers each of their nonzeros.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coloring {
    colors: Vec<usize>,
    n_colors: usize,
}

impl Coloring {
    /// Reads CasADi's coloring: an `entries × colors` pattern whose column
    /// `c` lists the entries of color `c`.
    fn from_casadi(coloring: &ca::Sparsity) -> Result<Self> {
        let pattern = Sparsity::from_casadi(coloring);
        let mut colors = vec![None; pattern.rows()];
        for (entry, color) in pattern.triplets() {
            colors[entry] = Some(color);
        }
        let colors = colors
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                Error::Invalid("CasADi left an entry of the coloring uncolored".to_owned())
            })?;
        Ok(Self {
            colors,
            n_colors: pattern.cols(),
        })
    }

    /// Number of colored entries: columns in forward mode, rows in reverse.
    pub const fn n_entries(&self) -> usize {
        self.colors.len()
    }

    /// Number of colors, that is directional derivatives needed.
    pub const fn n_colors(&self) -> usize {
        self.n_colors
    }

    /// The color of each entry, each below [`n_colors`](Self::n_colors).
    pub fn colors(&self) -> &[usize] {
        &self.colors
    }

    /// `n_entries / n_colors`: how many unit directions each colored
    /// direction replaces. `0` with no colors.
    #[allow(clippy::cast_precision_loss)] // Counts far below 2^52.
    pub fn compression(&self) -> f64 {
        if self.n_colors == 0 {
            0.0
        } else {
            self.n_entries() as f64 / self.n_colors as f64
        }
    }
}

/// The nonzeros of one Jacobian block, with its pattern and colorings.
///
/// Built by [`Function::sparse_jacobian`]. [`values`](Self::values) takes the
/// original function's inputs and returns one column of `nnz` values in the
/// order of [`sparsity`](Self::sparsity); compile it for repeated evaluation.
#[derive(Clone, Debug)]
pub struct SparseJacobian {
    values: Function,
    sparsity: Sparsity,
    forward: Coloring,
    reverse: Coloring,
}

impl SparseJacobian {
    /// The function returning the nonzero values.
    pub const fn values(&self) -> &Function {
        &self.values
    }

    /// The Jacobian's pattern, `numel(output) × numel(input)`.
    pub const fn sparsity(&self) -> &Sparsity {
        &self.sparsity
    }

    /// Number of structural nonzeros.
    pub const fn nnz(&self) -> usize {
        self.sparsity.nnz()
    }

    /// The coloring of the Jacobian's columns ([`AdMode::Forward`]) or rows
    /// ([`AdMode::Reverse`]).
    pub const fn coloring(&self, mode: AdMode) -> &Coloring {
        match mode {
            AdMode::Forward => &self.forward,
            AdMode::Reverse => &self.reverse,
        }
    }

    /// The mode needing fewer directional derivatives, forward on a tie.
    pub const fn preferred_mode(&self) -> AdMode {
        if self.forward.n_colors <= self.reverse.n_colors {
            AdMode::Forward
        } else {
            AdMode::Reverse
        }
    }
}

/// The nonzeros of one Hessian block, with its pattern and star coloring.
///
/// Built by [`Function::sparse_hessian`]. Both triangles are stored, so
/// [`values`](Self::values) returns `nnz` values in the order of
/// [`sparsity`](Self::sparsity).
#[derive(Clone, Debug)]
pub struct SparseHessian {
    values: Function,
    sparsity: Sparsity,
    coloring: Coloring,
}

impl SparseHessian {
    /// The function returning the nonzero values.
    pub const fn values(&self) -> &Function {
        &self.values
    }

    /// The Hessian's pattern, `numel(input) × numel(input)`.
    pub const fn sparsity(&self) -> &Sparsity {
        &self.sparsity
    }

    /// Number of structural nonzeros.
    pub const fn nnz(&self) -> usize {
        self.sparsity.nnz()
    }

    /// The star coloring of the variables, which exploits symmetry.
    pub const fn coloring(&self) -> &Coloring {
        &self.coloring
    }
}

impl Function {
    /// Pattern of input `i`. Traced inputs are dense.
    ///
    /// # Panics
    /// If `i >= n_in()`.
    pub fn sparsity_in(&self, i: usize) -> Sparsity {
        let _lock = casadi_lock();
        Sparsity::from_casadi(&self.input_expr(i).sparsity())
    }

    /// Pattern of output `i`. Outputs of derivative functions are usually
    /// sparse; [`eval`](Self::eval) still returns them dense.
    ///
    /// # Panics
    /// If `i >= n_out()`.
    pub fn sparsity_out(&self, i: usize) -> Sparsity {
        let _lock = casadi_lock();
        Sparsity::from_casadi(&self.output_expr(i).sparsity())
    }

    /// Pattern of the Jacobian of output `output` with respect to input
    /// `input`, found without forming the Jacobian.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices.
    pub fn jacobian_sparsity(&self, output: usize, input: usize) -> Result<Sparsity> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        let sp = ca::catch(|| ca::jacobian_sparsity(y, x))?;
        Ok(Sparsity::from_casadi(&sp))
    }

    /// Pattern of the Hessian of the scalar output `output` with respect to
    /// input `input`: the Jacobian pattern of its gradient.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices or a non-scalar output.
    pub fn hessian_sparsity(&self, output: usize, input: usize) -> Result<Sparsity> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        self.require_scalar(output)?;
        let sp = ca::catch(|| ca::jacobian_sparsity(&ca::gradient(y, x), x))?;
        Ok(Sparsity::from_casadi(&sp))
    }

    /// The Jacobian of output `output` with respect to input `input` as its
    /// nonzeros only, with its pattern and forward and reverse colorings.
    ///
    /// ```
    /// use mercury::Function;
    ///
    /// // y_k = x_k^2: a diagonal Jacobian.
    /// let f = Function::trace("sq", &[("x", 3)], &["y"], |x| {
    ///     vec![x[0].iter().map(|&v| v * v).collect()]
    /// })?;
    /// let jac = f.sparse_jacobian(0, 0)?;
    /// assert_eq!(jac.nnz(), 3);
    /// let nz = jac.values().eval(&[&[1.0, 2.0, 3.0]])?;
    /// assert_eq!(nz[0].as_slice(), &[2.0, 4.0, 6.0]);
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices.
    pub fn sparse_jacobian(&self, output: usize, input: usize) -> Result<SparseJacobian> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        let jac = ca::catch(|| ca::jacobian(y, x))?;
        let sp = jac.sparsity();
        let (forward, reverse) = ca::catch(|| (sp.uni_coloring(), sp.T().uni_coloring()))?;
        Ok(SparseJacobian {
            values: self.derived("jac_nz", output, input, nonzeros(&jac))?,
            sparsity: Sparsity::from_casadi(&sp),
            forward: Coloring::from_casadi(&forward)?,
            reverse: Coloring::from_casadi(&reverse)?,
        })
    }

    /// The Hessian of the scalar output `output` with respect to input
    /// `input` as its nonzeros only, with its pattern and star coloring.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices or a non-scalar output.
    pub fn sparse_hessian(&self, output: usize, input: usize) -> Result<SparseHessian> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        self.require_scalar(output)?;
        let (hess, _gradient) = ca::catch(|| ca::hessian(y, x))?;
        let sp = hess.sparsity();
        let coloring = ca::catch(|| sp.star_coloring())?;
        Ok(SparseHessian {
            values: self.derived("hess_nz", output, input, nonzeros(&hess))?,
            sparsity: Sparsity::from_casadi(&sp),
            coloring: Coloring::from_casadi(&coloring)?,
        })
    }
}

/// The nonzeros of `x` stacked into a column, in storage order.
fn nonzeros(x: &ca::SX) -> ca::SX {
    let nz = x.nonzeros();
    if nz.is_empty() {
        ca::SX::zeros_with(0, 1)
    } else {
        ca::vertcat(nz)
    }
}

/// Jacobian pattern of a black-box numeric function, by NaN propagation.
///
/// Output `j` depends on input `i` if setting `x[i]` to NaN at the reference
/// point `x0` makes `y[j]` NaN. Runs natively and never calls CasADi, so it
/// also works on `f64` model code that cannot be traced.
///
/// The probe evaluates `f` once at `x0` and once per input. It reports a
/// dependency only where NaN reaches the output, so code that discards NaN
/// (a comparison, `min`/`max`, or a branch in plain Rust) hides real
/// dependencies at this point; prefer [`Function::jacobian_sparsity`] when
/// the model can be traced.
///
/// ```
/// let sp = mercury::nan_sparsity(&[1.0, 2.0, 3.0], 2, |x| vec![x[0] + x[1], x[1] * x[2]])?;
/// assert_eq!(sp.triplets().collect::<Vec<_>>(), [(0, 0), (0, 1), (1, 1), (1, 2)]);
/// # Ok::<(), mercury::Error>(())
/// ```
///
/// # Errors
/// [`Error::Invalid`] if `x0` or `f(x0)` is not all finite: a NaN there
/// would show dependencies that are not there. [`Error::Shape`] if `f`
/// returns other than `n_out` values.
pub fn nan_sparsity(
    x0: &[f64],
    n_out: usize,
    mut f: impl FnMut(&[f64]) -> Vec<f64>,
) -> Result<Sparsity> {
    if !x0.iter().all(|v| v.is_finite()) {
        return Err(Error::Invalid(
            "NaN sparsity probe needs a finite reference point".to_owned(),
        ));
    }
    let mut eval = |x: &[f64]| {
        let y = f(x);
        expect_len(
            || "outputs of the probed function".to_owned(),
            n_out,
            y.len(),
        )?;
        Ok::<_, Error>(y)
    };
    if !eval(x0)?.iter().all(|v| v.is_finite()) {
        return Err(Error::Invalid(
            "NaN sparsity probe needs finite outputs at the reference point".to_owned(),
        ));
    }
    let mut x = x0.to_vec();
    let mut entries = Vec::new();
    for i in 0..x.len() {
        x[i] = f64::NAN;
        let y = eval(&x)?;
        x[i] = x0[i];
        entries.extend(
            y.iter()
                .enumerate()
                .filter(|(_, v)| v.is_nan())
                .map(|(j, _)| (j, i)),
        );
    }
    Sparsity::from_triplets(n_out, x0.len(), &entries)
}
