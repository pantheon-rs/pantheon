//! Policy-driven numeric linear solves `A x = b` for large `f64` systems, on
//! [faer](https://docs.rs/faer).
//!
//! A [`LinearSolvePolicy`] picks the backend:
//!
//! - **Dense**: LU with partial pivoting, column-pivoted QR (least squares
//!   for tall systems), Cholesky `LLᵀ` or `LDLᵀ`.
//! - **Sparse direct**: faer's supernodal/simplicial LU, QR (least squares
//!   for tall systems) or Cholesky, on a [`SparseMatrix`] in Mercury's CCS
//!   layout, without densifying.
//! - **Iterative**: faer's `BiCGSTAB`, or restarted GMRES (implemented here on
//!   faer's matrix-free [`LinOp`] interface, which faer does not ship), with
//!   no preconditioner or a Jacobi (diagonal) one.
//!
//! These solves are numeric only: they take `f64` matrices, so traced model
//! code cannot reach them. Use [`linalg::solve`](crate::linalg::solve)
//! inside traced code.
//!
//! ```
//! use mercury::linsolve::{IterativeOptions, LinearSolvePolicy, SparseMatrix, solve_sparse};
//!
//! // The 1-D Laplacian, tridiagonal (-1, 2, -1).
//! let n = 50;
//! let mut entries = Vec::new();
//! for i in 0..n {
//!     entries.push((i, i, 2.0));
//!     if i + 1 < n {
//!         entries.push((i, i + 1, -1.0));
//!         entries.push((i + 1, i, -1.0));
//!     }
//! }
//! let a = SparseMatrix::from_triplets(n, n, &entries)?;
//! let b = vec![1.0; n];
//! let x = solve_sparse(&a, &b, &LinearSolvePolicy::Iterative(IterativeOptions::default()))?;
//! let r = a.mul_vec(&x)?;
//! assert!(r.iter().zip(&b).all(|(r, b)| (r - b).abs() < 1e-8));
//! # Ok::<(), mercury::Error>(())
//! ```

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::solvers::{Solve, SolveLstsq};
use faer::matrix_free::bicgstab::{BicgError, BicgParams, bicgstab, bicgstab_scratch};
use faer::matrix_free::{InitialGuessStatus, LinOp, Precond};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Mat, MatMut, MatRef, Par, Side};

use crate::{Error, Matrix, Result, Sparsity};

/// A dense factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseSolver {
    /// LU with partial pivoting; square `A`.
    Lu,
    /// QR with column pivoting; square, or tall for least squares.
    Qr,
    /// Cholesky `LLᵀ`; symmetric positive definite `A`, lower triangle read.
    Llt,
    /// `LDLᵀ` without pivoting; symmetric `A` with nonzero pivots, lower
    /// triangle read.
    Ldlt,
}

/// A sparse direct factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseDirectSolver {
    /// Sparse LU with partial pivoting; square `A`.
    Lu,
    /// Sparse QR; square, or tall for least squares.
    Qr,
    /// Sparse Cholesky `LLᵀ`; symmetric positive definite `A`, lower
    /// triangle read.
    Cholesky,
}

/// A Krylov method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IterativeSolver {
    /// faer's stabilized biconjugate gradient method.
    BiCgStab,
    /// Restarted GMRES with right preconditioning, restarting every
    /// [`IterativeOptions::restart`] iterations.
    Gmres,
}

/// A preconditioner for an iterative solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preconditioner {
    /// None.
    None,
    /// Jacobi: the inverse of `A`'s diagonal, which must be nonzero.
    Jacobi,
}

/// Settings for an iterative solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IterativeOptions {
    /// The method. Default [`IterativeSolver::BiCgStab`].
    pub solver: IterativeSolver,
    /// The preconditioner. Default [`Preconditioner::Jacobi`].
    pub preconditioner: Preconditioner,
    /// Converged when `|b - A x| ≤ tolerance · |b|` (2-norms). Default
    /// `1e-10`.
    pub tolerance: f64,
    /// Iteration limit. Default 1000.
    pub max_iterations: usize,
    /// GMRES restart length, nonzero; capped at the system size. Default 30.
    pub restart: usize,
}

impl Default for IterativeOptions {
    fn default() -> Self {
        Self {
            solver: IterativeSolver::BiCgStab,
            preconditioner: Preconditioner::Jacobi,
            tolerance: 1e-10,
            max_iterations: 1000,
            restart: 30,
        }
    }
}

/// Which backend solves `A x = b`. Default: dense column-pivoted QR, as
/// Metis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinearSolvePolicy {
    /// A dense factorization; a sparse `A` is densified first.
    Dense(DenseSolver),
    /// A sparse direct factorization; a dense `A` is converted to sparse,
    /// keeping its nonzeros.
    SparseDirect(SparseDirectSolver),
    /// A Krylov method.
    Iterative(IterativeOptions),
}

impl Default for LinearSolvePolicy {
    fn default() -> Self {
        Self::Dense(DenseSolver::Qr)
    }
}

/// A sparse `f64` matrix: a [`Sparsity`] pattern with one value per
/// structural nonzero, in the pattern's (column-major) order, as
/// [`SparseJacobian`](crate::SparseJacobian) values come.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseMatrix {
    sparsity: Sparsity,
    values: Vec<f64>,
}

impl SparseMatrix {
    /// Pairs a pattern with its values, such as a
    /// [`SparseJacobian`](crate::SparseJacobian)'s pattern and one
    /// evaluation of its values function.
    ///
    /// # Errors
    /// [`Error::Shape`] if `values` does not have one entry per nonzero.
    pub fn new(sparsity: Sparsity, values: Vec<f64>) -> Result<Self> {
        crate::error::expect_len(
            || "SparseMatrix values".to_owned(),
            sparsity.nnz(),
            values.len(),
        )?;
        Ok(Self { sparsity, values })
    }

    /// Builds from `(row, column, value)` entries in any order; duplicates
    /// are summed.
    ///
    /// # Errors
    /// As [`Sparsity::from_triplets`] for an entry out of range.
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        entries: &[(usize, usize, f64)],
    ) -> Result<Self> {
        let mut sorted: Vec<(usize, usize, f64)> = entries.to_vec();
        sorted.sort_by_key(|&(r, c, _)| (c, r));
        let mut positions: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
        let mut values: Vec<f64> = Vec::with_capacity(sorted.len());
        for (r, c, v) in sorted {
            match (positions.last(), values.last_mut()) {
                (Some(&last), Some(sum)) if last == (r, c) => *sum += v,
                _ => {
                    positions.push((r, c));
                    values.push(v);
                }
            }
        }
        Self::new(Sparsity::from_triplets(rows, cols, &positions)?, values)
    }

    /// The nonzero elements of a dense matrix.
    ///
    /// # Errors
    /// None in practice: every element is in range. The signature follows
    /// [`from_triplets`](Self::from_triplets).
    pub fn from_dense(a: &Matrix) -> Result<Self> {
        let (rows, cols) = (a.rows(), a.cols());
        let entries: Vec<(usize, usize, f64)> = (0..cols)
            .flat_map(|c| (0..rows).map(move |r| (r, c)))
            .map(|(r, c)| (r, c, a.as_slice()[c * rows + r]))
            .filter(|&(_, _, v)| v != 0.0)
            .collect();
        Self::from_triplets(rows, cols, &entries)
    }

    /// The pattern.
    pub const fn sparsity(&self) -> &Sparsity {
        &self.sparsity
    }

    /// The values, one per nonzero in the pattern's order.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// `A x`.
    ///
    /// # Errors
    /// [`Error::Shape`] if `x` does not have one entry per column.
    pub fn mul_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        crate::error::expect_len(
            || "SparseMatrix product".to_owned(),
            self.sparsity.cols(),
            x.len(),
        )?;
        let mut y = vec![0.0; self.sparsity.rows()];
        for ((r, c), v) in self.sparsity.triplets().zip(&self.values) {
            y[r] += v * x[c];
        }
        Ok(y)
    }

    /// faer's view of this matrix.
    fn faer(&self) -> SparseColMatRef<'_, usize, f64> {
        let symbolic = SymbolicSparseColMatRef::new_checked(
            self.sparsity.rows(),
            self.sparsity.cols(),
            self.sparsity.colind(),
            None,
            self.sparsity.row_indices(),
        );
        SparseColMatRef::new(symbolic, &self.values)
    }

    fn to_dense(&self) -> Matrix {
        self.sparsity
            .to_dense(&self.values)
            .expect("one value per nonzero")
    }
}

/// Solves `A x = b` for a dense `A` with `policy`.
///
/// # Errors
/// [`Error::Shape`] if `b` does not have one entry per row of `A`;
/// [`Error::Invalid`] if `A` or `b` has an infinite or NaN element, the
/// backend needs a square (or, for QR, square or
/// tall) matrix and `A` is not, the factorization fails (not positive
/// definite, singular), or the result is not finite;
/// [`Error::NotConverged`] if an iterative solve does not reach its
/// tolerance.
pub fn solve_dense(a: &Matrix, b: &[f64], policy: &LinearSolvePolicy) -> Result<Vec<f64>> {
    crate::error::expect_len(
        || "solve_dense right-hand side".to_owned(),
        a.rows(),
        b.len(),
    )?;
    finite_inputs(a.as_slice(), b)?;
    let x = match policy {
        LinearSolvePolicy::Dense(solver) => dense(a, b, *solver)?,
        LinearSolvePolicy::SparseDirect(solver) => {
            sparse_direct(&SparseMatrix::from_dense(a)?, b, *solver)?
        }
        LinearSolvePolicy::Iterative(options) => {
            let m = MatRef::from_column_major_slice(a.as_slice(), a.rows(), a.cols());
            let diagonal: Vec<f64> = (0..a.rows().min(a.cols())).map(|i| m[(i, i)]).collect();
            iterative(m, &diagonal, b, options)?
        }
    };
    finite(x)
}

/// Solves `A x = b` for a sparse `A` with `policy`.
///
/// # Errors
/// As [`solve_dense`].
pub fn solve_sparse(a: &SparseMatrix, b: &[f64], policy: &LinearSolvePolicy) -> Result<Vec<f64>> {
    crate::error::expect_len(
        || "solve_sparse right-hand side".to_owned(),
        a.sparsity.rows(),
        b.len(),
    )?;
    finite_inputs(&a.values, b)?;
    let x = match policy {
        LinearSolvePolicy::Dense(solver) => dense(&a.to_dense(), b, *solver)?,
        LinearSolvePolicy::SparseDirect(solver) => sparse_direct(a, b, *solver)?,
        LinearSolvePolicy::Iterative(options) => {
            let n = a.sparsity.rows().min(a.sparsity.cols());
            let mut diagonal = vec![0.0; n];
            for ((r, c), v) in a.sparsity.triplets().zip(&a.values) {
                if r == c {
                    diagonal[r] = *v;
                }
            }
            iterative(a.faer(), &diagonal, b, options)?
        }
    };
    finite(x)
}

/// Rejects a non-finite `A` or `b` up front, so that the singular-matrix
/// message of [`finite`] only ever means a singular matrix.
fn finite_inputs(a: &[f64], b: &[f64]) -> Result<()> {
    if !a.iter().all(|v| v.is_finite()) {
        return Err(Error::Invalid(
            "linear solve: the matrix has an infinite or NaN element".to_owned(),
        ));
    }
    if let Some(i) = b.iter().position(|v| !v.is_finite()) {
        return Err(Error::Invalid(format!(
            "linear solve: right-hand side element {i} is not finite"
        )));
    }
    Ok(())
}

fn finite(x: Vec<f64>) -> Result<Vec<f64>> {
    if x.iter().all(|v| v.is_finite()) {
        Ok(x)
    } else {
        Err(Error::Invalid(
            "linear solve: the result is not finite; the matrix is singular".to_owned(),
        ))
    }
}

fn square(rows: usize, cols: usize, what: &str) -> Result<()> {
    if rows == cols {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{what} needs a square matrix, got {rows}x{cols}"
        )))
    }
}

fn not_wide(rows: usize, cols: usize, what: &str) -> Result<()> {
    if rows >= cols {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{what} needs at least as many rows as columns, got {rows}x{cols}"
        )))
    }
}

fn column(b: &[f64]) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(b, b.len(), 1)
}

fn into_vec(x: &Mat<f64>) -> Vec<f64> {
    (0..x.nrows()).map(|i| x[(i, 0)]).collect()
}

fn dense(a: &Matrix, b: &[f64], solver: DenseSolver) -> Result<Vec<f64>> {
    let (rows, cols) = (a.rows(), a.cols());
    let m = MatRef::from_column_major_slice(a.as_slice(), rows, cols);
    let rhs = column(b);
    let x = match solver {
        DenseSolver::Lu => {
            square(rows, cols, "dense LU")?;
            m.partial_piv_lu().solve(rhs)
        }
        DenseSolver::Qr => {
            not_wide(rows, cols, "dense QR")?;
            let qr = m.col_piv_qr();
            if rows == cols {
                qr.solve(rhs)
            } else {
                qr.solve_lstsq(rhs)
            }
        }
        DenseSolver::Llt => {
            square(rows, cols, "dense LLT")?;
            m.llt(Side::Lower)
                .map_err(|e| {
                    Error::Invalid(format!(
                        "dense LLT: the matrix is not positive definite ({e})"
                    ))
                })?
                .solve(rhs)
        }
        DenseSolver::Ldlt => {
            square(rows, cols, "dense LDLT")?;
            m.ldlt(Side::Lower)
                .map_err(|e| Error::Invalid(format!("dense LDLT: zero pivot ({e})")))?
                .solve(rhs)
        }
    };
    Ok(into_vec(&x))
}

fn sparse_direct(a: &SparseMatrix, b: &[f64], solver: SparseDirectSolver) -> Result<Vec<f64>> {
    let (rows, cols) = (a.sparsity.rows(), a.sparsity.cols());
    let m = a.faer();
    let rhs = column(b);
    let x = match solver {
        SparseDirectSolver::Lu => {
            square(rows, cols, "sparse LU")?;
            m.sp_lu()
                .map_err(|e| Error::Invalid(format!("sparse LU: the matrix is singular ({e})")))?
                .solve(rhs)
        }
        SparseDirectSolver::Qr => {
            not_wide(rows, cols, "sparse QR")?;
            let qr = m
                .sp_qr()
                .map_err(|e| Error::Invalid(format!("sparse QR failed: {e:?}")))?;
            if rows == cols {
                qr.solve(rhs)
            } else {
                qr.solve_lstsq(rhs)
            }
        }
        SparseDirectSolver::Cholesky => {
            square(rows, cols, "sparse Cholesky")?;
            m.sp_cholesky(Side::Lower)
                .map_err(|e| {
                    Error::Invalid(format!(
                        "sparse Cholesky: the matrix is not positive definite ({e})"
                    ))
                })?
                .solve(rhs)
        }
    };
    Ok(into_vec(&x))
}

/// Right preconditioner: the identity, or the inverse diagonal.
#[derive(Debug)]
struct Diagonal {
    inverse: Vec<f64>,
}

impl LinOp<f64> for Diagonal {
    fn apply_scratch(&self, _: usize, _: Par) -> StackReq {
        StackReq::EMPTY
    }
    fn nrows(&self) -> usize {
        self.inverse.len()
    }
    fn ncols(&self) -> usize {
        self.inverse.len()
    }
    fn apply(&self, mut out: MatMut<'_, f64>, rhs: MatRef<'_, f64>, _: Par, _: &mut MemStack) {
        for j in 0..rhs.ncols() {
            for (i, d) in self.inverse.iter().enumerate() {
                out[(i, j)] = d * rhs[(i, j)];
            }
        }
    }
    fn conj_apply(
        &self,
        out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply(out, rhs, par, stack);
    }
}

impl Precond<f64> for Diagonal {}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn iterative(
    a: impl LinOp<f64>,
    diagonal: &[f64],
    b: &[f64],
    options: &IterativeOptions,
) -> Result<Vec<f64>> {
    let n = a.nrows();
    square(n, a.ncols(), "an iterative solve")?;
    if !(options.tolerance > 0.0 && options.tolerance.is_finite())
        || options.max_iterations == 0
        || options.restart == 0
    {
        return Err(Error::Invalid(
            "IterativeOptions: tolerance must be positive and finite, and max_iterations and \
             restart nonzero"
                .to_owned(),
        ));
    }
    let precond = Diagonal {
        inverse: match options.preconditioner {
            Preconditioner::None => vec![1.0; n],
            Preconditioner::Jacobi => {
                if let Some(i) = diagonal.iter().position(|d| *d == 0.0 || !d.is_finite()) {
                    return Err(Error::Invalid(format!(
                        "Jacobi preconditioner: diagonal element {i} is zero or not finite"
                    )));
                }
                diagonal.iter().map(|d| 1.0 / d).collect()
            }
        },
    };
    let b_norm = norm(b);
    if b_norm == 0.0 {
        return Ok(vec![0.0; n]);
    }
    match options.solver {
        IterativeSolver::BiCgStab => {
            let identity = Diagonal {
                inverse: vec![1.0; n],
            };
            let mut x = Mat::<f64>::zeros(n, 1);
            let params = BicgParams {
                // faer 0.24 leaves the residual uninitialized under
                // `InitialGuessStatus::Zero`, so pass the zero guess as a
                // possibly nonzero one.
                initial_guess: InitialGuessStatus::MaybeNonZero,
                abs_tolerance: 0.0,
                rel_tolerance: options.tolerance,
                max_iters: options.max_iterations,
                ..BicgParams::default()
            };
            let mut buffer = MemBuffer::new(bicgstab_scratch(&identity, &precond, &a, 1, Par::Seq));
            let result = bicgstab(
                x.as_mut(),
                &identity,
                &precond,
                &a,
                column(b),
                params,
                |_| {},
                Par::Seq,
                MemStack::new(&mut buffer),
            );
            match result {
                Ok(_) => Ok(into_vec(&x)),
                Err(BicgError::NoConvergence { rel_residual, .. }) if !rel_residual.is_finite() => {
                    Err(non_finite_iterate("BiCGSTAB"))
                }
                Err(BicgError::NoConvergence { rel_residual, .. }) => Err(Error::NotConverged {
                    what: "BiCGSTAB".to_owned(),
                    iterations: options.max_iterations,
                    residual: rel_residual,
                }),
            }
        }
        IterativeSolver::Gmres => gmres(&a, &precond, b, b_norm, options),
    }
}

/// An iterative solve whose iterate stopped being finite. Not
/// [`Error::NotConverged`], whose residual is a finite ratio.
fn non_finite_iterate(what: &str) -> Error {
    Error::Invalid(format!(
        "{what}: the iterate is not finite; the matrix is singular or the solve overflowed"
    ))
}

fn apply(op: &impl LinOp<f64>, v: &[f64], buffer: &mut MemBuffer) -> Vec<f64> {
    let mut out = Mat::<f64>::zeros(op.nrows(), 1);
    op.apply(out.as_mut(), column(v), Par::Seq, MemStack::new(buffer));
    into_vec(&out)
}

/// Restarted GMRES(m) with right preconditioning `A M⁻¹ u = b, x = M⁻¹ u`,
/// Arnoldi with modified Gram-Schmidt and Givens rotations.
#[allow(clippy::many_single_char_names)] // GMRES's textbook names.
fn gmres(
    a: &impl LinOp<f64>,
    precond: &Diagonal,
    b: &[f64],
    b_norm: f64,
    options: &IterativeOptions,
) -> Result<Vec<f64>> {
    let n = b.len();
    let m = options.restart.min(n.max(1));
    let mut buffer = MemBuffer::new(a.apply_scratch(1, Par::Seq));
    let mut x = vec![0.0; n];
    let mut iterations = 0;
    let mut residual = b.to_vec();
    while iterations < options.max_iterations {
        let beta = norm(&residual);
        if beta / b_norm <= options.tolerance {
            return Ok(x);
        }
        if !beta.is_finite() {
            // A zero pivot in the back substitution (a singular matrix) or
            // an overflow made x non-finite; no later cycle can recover.
            return Err(non_finite_iterate("GMRES"));
        }
        let mut basis: Vec<Vec<f64>> = vec![residual.iter().map(|r| r / beta).collect()];
        // Hessenberg columns after rotation, the rotations, and the
        // rotated right-hand side g.
        let mut h: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut rotations: Vec<(f64, f64)> = Vec::with_capacity(m);
        let mut g = vec![beta];
        for k in 0..m {
            iterations += 1;
            let z: Vec<f64> = basis[k]
                .iter()
                .zip(&precond.inverse)
                .map(|(v, d)| v * d)
                .collect();
            let mut w = apply(a, &z, &mut buffer);
            let mut column = Vec::with_capacity(k + 2);
            for v in &basis {
                let hij: f64 = w.iter().zip(v).map(|(w, v)| w * v).sum();
                for (wi, vi) in w.iter_mut().zip(v) {
                    *wi -= hij * vi;
                }
                column.push(hij);
            }
            let w_norm = norm(&w);
            column.push(w_norm);
            for (i, &(c, s)) in rotations.iter().enumerate() {
                let (p, q) = (column[i], column[i + 1]);
                column[i] = c * p + s * q;
                column[i + 1] = -s * p + c * q;
            }
            let (p, q) = (column[k], column[k + 1]);
            let r = p.hypot(q);
            let (c, s) = if r == 0.0 { (1.0, 0.0) } else { (p / r, q / r) };
            column[k] = r;
            column[k + 1] = 0.0;
            rotations.push((c, s));
            g.push(-s * g[k]);
            g[k] *= c;
            h.push(column);
            let relative = g[k + 1].abs() / b_norm;
            if w_norm > 0.0 {
                basis.push(w.iter().map(|w| w / w_norm).collect());
            }
            // Without a next basis vector (an exact breakdown, or a NaN
            // norm) the cycle ends here.
            if relative <= options.tolerance
                || basis.len() == k + 1
                || iterations >= options.max_iterations
            {
                break;
            }
        }
        // Back-substitute R y = g and update x += M⁻¹ V y.
        let k = h.len();
        let mut y = vec![0.0; k];
        for i in (0..k).rev() {
            let s: f64 = (i + 1..k).map(|j| h[j][i] * y[j]).sum();
            y[i] = (g[i] - s) / h[i][i];
        }
        for (j, yj) in y.iter().enumerate() {
            for ((xi, vi), d) in x.iter_mut().zip(&basis[j]).zip(&precond.inverse) {
                *xi += yj * vi * d;
            }
        }
        let ax = apply(a, &x, &mut buffer);
        residual = b.iter().zip(&ax).map(|(b, ax)| b - ax).collect();
    }
    let relative_true = norm(&residual) / b_norm;
    if relative_true <= options.tolerance {
        return Ok(x);
    }
    if !relative_true.is_finite() {
        return Err(non_finite_iterate("GMRES"));
    }
    Err(Error::NotConverged {
        what: "GMRES".to_owned(),
        iterations,
        residual: relative_true,
    })
}
