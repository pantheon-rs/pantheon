//! Small dense linear algebra for setup code and native solvers: LU with
//! partial pivoting on column-major square matrices.

use crate::scalar::count;

/// An LU factorization `P A = L U`, stored in place.
pub(crate) struct Lu {
    n: usize,
    /// `L` below the diagonal (unit diagonal implied) and `U` on and above,
    /// column-major.
    factors: Vec<f64>,
    /// Row `i` of `P A` is row `perm[i]` of `A`.
    perm: Vec<usize>,
}

impl Lu {
    /// Factors the column-major `n × n` matrix `a`; `None` if a pivot
    /// vanishes relative to the matrix's scale or is not finite.
    pub(crate) fn new(mut a: Vec<f64>, n: usize) -> Option<Self> {
        debug_assert_eq!(a.len(), n * n);
        let scale = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let tiny = count(n) * f64::EPSILON * scale;
        let mut perm: Vec<usize> = (0..n).collect();
        for col in 0..n {
            let pivot =
                (col..n).max_by(|&i, &j| a[col * n + i].abs().total_cmp(&a[col * n + j].abs()))?;
            let p = a[col * n + pivot];
            if p.is_nan() || p.abs() <= tiny {
                return None;
            }
            if pivot != col {
                for c in 0..n {
                    a.swap(c * n + col, c * n + pivot);
                }
                perm.swap(col, pivot);
            }
            for row in col + 1..n {
                let factor = a[col * n + row] / p;
                a[col * n + row] = factor;
                if factor != 0.0 {
                    for c in col + 1..n {
                        a[c * n + row] -= factor * a[c * n + col];
                    }
                }
            }
        }
        Some(Self {
            n,
            factors: a,
            perm,
        })
    }

    /// The determinant of `A`: the product of `U`'s diagonal, negated for
    /// an odd permutation.
    pub(crate) fn determinant(&self) -> f64 {
        let n = self.n;
        let diagonal: f64 = (0..n).map(|i| self.factors[i * n + i]).product();
        // A permutation's parity is that of n minus its cycle count.
        let mut seen = vec![false; n];
        let mut cycles = 0;
        for start in 0..n {
            if !seen[start] {
                cycles += 1;
                let mut i = start;
                while !seen[i] {
                    seen[i] = true;
                    i = self.perm[i];
                }
            }
        }
        if (n - cycles).is_multiple_of(2) {
            diagonal
        } else {
            -diagonal
        }
    }

    /// Solves `A x = b`; `None` if the result is not finite.
    pub(crate) fn solve(&self, b: &[f64]) -> Option<Vec<f64>> {
        let n = self.n;
        let mut x: Vec<f64> = self.perm.iter().map(|&i| b[i]).collect();
        for row in 0..n {
            let s: f64 = (0..row).map(|c| self.factors[c * n + row] * x[c]).sum();
            x[row] -= s;
        }
        for row in (0..n).rev() {
            let s: f64 = (row + 1..n).map(|c| self.factors[c * n + row] * x[c]).sum();
            x[row] = (x[row] - s) / self.factors[row * n + row];
        }
        x.iter().all(|v| v.is_finite()).then_some(x)
    }
}

/// Solves `A x = b` for column-major square `A`; `None` if `A` is
/// numerically singular or the result is not finite.
pub(crate) fn lu_solve(a: Vec<f64>, b: &[f64]) -> Option<Vec<f64>> {
    Lu::new(a, b.len())?.solve(b)
}
