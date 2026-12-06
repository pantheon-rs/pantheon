//! Global-polynomial pseudospectral collocation: one interpolating
//! polynomial per state over the whole horizon, with the dynamics imposed
//! through the spectral differentiation matrix.

use std::ops::Deref;

use super::{FinalTime, Transcription};
use crate::error::expect_len;
use crate::opti::{Constraint, Opti};
use crate::spectral::{cgl_rule, lgl_rule, spectral_diff_matrix};
use crate::{Error, Matrix, Result, Sym};

/// The Gauss-Lobatto node family of a pseudospectral grid. Both include the
/// endpoints, so boundary conditions apply directly to node states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PseudospectralScheme {
    /// Legendre-Gauss-Lobatto nodes and weights, exact for polynomials of
    /// degree `2n - 3`.
    #[default]
    Lgl,
    /// Chebyshev-Gauss-Lobatto nodes with Clenshaw-Curtis weights, exact for
    /// polynomials of degree `n - 1`.
    Cgl,
}

impl PseudospectralScheme {
    /// Nodes on `[-1, 1]` and their quadrature weights.
    pub(super) fn rule(self, n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
        match self {
            Self::Lgl => lgl_rule(n),
            Self::Cgl => cgl_rule(n),
        }
    }
}

/// Options for [`Pseudospectral::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PseudospectralOptions {
    /// Node family.
    pub scheme: PseudospectralScheme,
    /// Number of nodes, endpoints included (at least 2).
    pub n_nodes: usize,
}

impl Default for PseudospectralOptions {
    fn default() -> Self {
        Self {
            scheme: PseudospectralScheme::Lgl,
            n_nodes: 21,
        }
    }
}

/// Pseudospectral transcription on Gauss-Lobatto nodes, with states and
/// controls at every node. Dereferences to the shared [`Transcription`].
///
/// With nodes `τ_i` on `[-1, 1]` and differentiation matrix `D`, the
/// dynamics are the `n_nodes · n_states` defects
/// `Σ_j D_ij x_j = (tf - t0)/2 · f(x_i, u_i, t_i)`, and integrals use the
/// scheme's quadrature weights. For smooth solutions the error falls faster
/// than any power of `1 / n_nodes`.
///
/// The defects fix the state polynomial up to its initial value, and with
/// the boundary conditions they hold one more equation than state
/// unknowns. IPOPT rejects a problem whose equality constraints outnumber
/// its variables. That happens only when nothing is left to optimize: no
/// controls and no free final time.
///
/// ```
/// use mercury::opti::{Opti, SolveOptions};
/// use mercury::transcription::{FinalTime, Pseudospectral, PseudospectralOptions};
///
/// // Least effort from rest at 0 to rest at 1 in 1 s: u = 6 - 12 t, cost 12.
/// let mut opti = Opti::new();
/// let options = PseudospectralOptions { n_nodes: 8, ..Default::default() };
/// let mut ps = Pseudospectral::new(&mut opti, 2, 1, 0.0, FinalTime::Fixed(1.0), &options)?;
/// ps.add_dynamics(&mut opti, |x, u, _t| vec![x[1], u[0]])?;
/// ps.set_initial_state(&mut opti, &[0.0, 0.0])?;
/// ps.set_final_state(&mut opti, &[1.0, 0.0])?;
/// opti.minimize(ps.integrate(|_x, u, _t| u[0] * u[0])?);
/// let sol = opti.solve(&SolveOptions::default())?;
/// assert!((sol.objective() - 12.0).abs() < 1e-6);
/// # Ok::<(), mercury::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Pseudospectral {
    base: Transcription,
    scheme: PseudospectralScheme,
    diff: Matrix,
    weights: Vec<f64>,
    dynamics_added: bool,
}

impl Deref for Pseudospectral {
    type Target = Transcription;

    fn deref(&self) -> &Transcription {
        &self.base
    }
}

impl Pseudospectral {
    /// Creates the state and control variables of a problem on
    /// `[t0, final_time]`, initialized to zero.
    ///
    /// # Errors
    /// As [`Transcription::new`], and [`Error::Invalid`] for fewer than 2
    /// nodes.
    pub fn new(
        opti: &mut Opti,
        n_states: usize,
        n_controls: usize,
        t0: f64,
        final_time: FinalTime,
        options: &PseudospectralOptions,
    ) -> Result<Self> {
        let (nodes, weights) = spectral_grid("pseudospectral", options.scheme, options.n_nodes)?;
        let diff = spectral_diff_matrix(&nodes)?;
        let base = Transcription::new(
            opti,
            n_states,
            n_controls,
            unit_tau(&nodes),
            options.n_nodes,
            t0,
            final_time,
        )?;
        Ok(Self {
            base,
            scheme: options.scheme,
            diff,
            weights,
            dynamics_added: false,
        })
    }

    /// The node family.
    pub const fn scheme(&self) -> PseudospectralScheme {
        self.scheme
    }

    /// The differentiation matrix on `[-1, 1]`.
    pub const fn diff_matrix(&self) -> &Matrix {
        &self.diff
    }

    /// The quadrature weights on `[-1, 1]`; they sum to 2.
    pub fn quadrature_weights(&self) -> &[f64] {
        &self.weights
    }

    /// Constrains the states to follow `xdot = dynamics(x, u, t)`, model
    /// code written once over [`Scalar`](crate::Scalar). Every defect is
    /// built before any is added, so a failure adds nothing.
    ///
    /// # Errors
    /// [`Error::Invalid`] if dynamics were already added;
    /// [`Error::Shape`] if `dynamics` does not return one derivative per
    /// state.
    ///
    /// # Panics
    /// If `dynamics` uses symbols of another trace.
    pub fn add_dynamics<F>(&mut self, opti: &mut Opti, dynamics: F) -> Result<()>
    where
        F: FnMut(&[Sym], &[Sym], Sym) -> Vec<Sym>,
    {
        if self.dynamics_added {
            return Err(Error::Invalid(
                "pseudospectral: dynamics were already added".to_owned(),
            ));
        }
        let rates = node_rates(&self.base, "pseudospectral", dynamics)?;
        let half = self.duration() * 0.5;
        let n = self.n_nodes();
        let mut defects = Vec::with_capacity(n * self.n_states());
        for s in 0..self.n_states() {
            for (i, rate) in rates.iter().enumerate() {
                let derivative = (0..n).fold(Sym::from(0.0), |acc, j| {
                    acc + self.states()[j][s] * self.diff[(i, j)]
                });
                defects.push(derivative - half * rate[s]);
            }
        }
        for defect in defects {
            opti.subject_to(Constraint::eq(defect, 0.0))?;
        }
        self.dynamics_added = true;
        Ok(())
    }

    /// The integral over the horizon of values sampled at the nodes:
    /// `(tf - t0)/2 · Σ w_k g_k`.
    ///
    /// # Errors
    /// [`Error::Shape`] if `integrand` does not have one value per node.
    ///
    /// # Panics
    /// If `integrand` holds symbols of another trace.
    pub fn quadrature(&self, integrand: &[Sym]) -> Result<Sym> {
        weighted_sum(&self.base, "pseudospectral", &self.weights, integrand)
    }

    /// The integral over the horizon of `integrand(x, u, t)`, by
    /// [`quadrature`](Self::quadrature) of its node values.
    ///
    /// # Errors
    /// As [`quadrature`](Self::quadrature).
    ///
    /// # Panics
    /// If `integrand` uses symbols of another trace.
    pub fn integrate<F>(&self, integrand: F) -> Result<Sym>
    where
        F: FnMut(&[Sym], &[Sym], Sym) -> Sym,
    {
        self.quadrature(&node_values(&self.base, integrand)?)
    }
}

/// Nodes and weights on `[-1, 1]` for a spectral transcription.
pub(super) fn spectral_grid(
    what: &str,
    scheme: PseudospectralScheme,
    n_nodes: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if n_nodes < 2 {
        return Err(Error::Invalid(format!(
            "{what}: needs at least 2 nodes, got {n_nodes}"
        )));
    }
    scheme.rule(n_nodes)
}

/// Nodes on `[-1, 1]` mapped to the transcription's `[0, 1]` grid, with the
/// ends exact.
pub(super) fn unit_tau(nodes: &[f64]) -> Vec<f64> {
    let last = nodes.len() - 1;
    nodes
        .iter()
        .enumerate()
        .map(|(k, x)| match k {
            0 => 0.0,
            k if k == last => 1.0,
            _ => (x + 1.0) * 0.5,
        })
        .collect()
}

/// `dynamics` at every node, checked for one derivative per state.
pub(super) fn node_rates<F>(
    base: &Transcription,
    what: &str,
    mut dynamics: F,
) -> Result<Vec<Vec<Sym>>>
where
    F: FnMut(&[Sym], &[Sym], Sym) -> Vec<Sym>,
{
    let n = base.n_states();
    (0..base.n_nodes())
        .map(|k| {
            let xdot = dynamics(&base.states()[k], control_at(base, k), base.time_at(k)?);
            expect_len(|| format!("{what}: dynamics outputs"), n, xdot.len())?;
            Ok(xdot)
        })
        .collect()
}

/// `integrand` at every node.
pub(super) fn node_values<F>(base: &Transcription, mut integrand: F) -> Result<Vec<Sym>>
where
    F: FnMut(&[Sym], &[Sym], Sym) -> Sym,
{
    (0..base.n_nodes())
        .map(|k| {
            Ok(integrand(
                &base.states()[k],
                control_at(base, k),
                base.time_at(k)?,
            ))
        })
        .collect()
}

/// `(tf - t0)/2 · Σ w_k g_k` for weights on `[-1, 1]`.
pub(super) fn weighted_sum(
    base: &Transcription,
    what: &str,
    weights: &[f64],
    integrand: &[Sym],
) -> Result<Sym> {
    expect_len(
        || format!("{what}: integrand"),
        weights.len(),
        integrand.len(),
    )?;
    let sum = integrand
        .iter()
        .zip(weights)
        .fold(Sym::from(0.0), |acc, (g, w)| acc + *g * *w);
    Ok(base.duration() * 0.5 * sum)
}

fn control_at(base: &Transcription, k: usize) -> &[Sym] {
    &base.controls()[k]
}
