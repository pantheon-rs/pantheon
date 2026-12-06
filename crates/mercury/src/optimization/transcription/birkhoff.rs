//! Birkhoff pseudospectral collocation: the integral form of
//! pseudospectral collocation, with state derivatives as decision
//! variables and states recovered through the integration matrix.

use std::ops::Deref;

use super::pseudospectral::{node_rates, node_values, spectral_grid, unit_tau, weighted_sum};
use super::{FinalTime, PseudospectralOptions, PseudospectralScheme, Transcription};
use crate::opti::{Constraint, Opti, Var};
use crate::spectral::birkhoff_integration_matrix;
use crate::{Error, Matrix, Result, Sym};

/// Birkhoff pseudospectral transcription on Gauss-Lobatto nodes, with
/// states, controls and state derivatives at every node. Dereferences to
/// the shared [`Transcription`].
///
/// With nodes `τ_i` on `[-1, 1]`, Birkhoff integration matrix
/// `B_ij = ∫_{-1}^{τ_i} ℓ_j`, and derivative variables `v_i = dx/dτ` at
/// each node, the dynamics are
///
/// - `v_i = (tf - t0)/2 · f(x_i, u_i, t_i)` at every node, and
/// - `x_i = x_0 + Σ_j B_ij v_j` at every node after the first.
///
/// Compared with [`Pseudospectral`](super::Pseudospectral) on the same
/// nodes, the state is a polynomial one degree higher than the derivative
/// interpolant, so the `n_nodes` derivative conditions do not over-determine
/// it: without controls there are exactly as many equations as unknowns,
/// and coarse grids can be far more accurate (on the brachistochrone with 5
/// nodes, 1.6e-6 s against 0.23 s). The integration matrix also stays
/// well conditioned as the node count grows. Both agree when the solution
/// is a polynomial of degree below `n_nodes`. Integrals use the last row of
/// `B` as quadrature weights.
///
/// ```
/// use mercury::opti::{Opti, SolveOptions};
/// use mercury::transcription::{Birkhoff, FinalTime, PseudospectralOptions};
///
/// // Least effort from rest at 0 to rest at 1 in 1 s: cost 12.
/// let mut opti = Opti::new();
/// let options = PseudospectralOptions { n_nodes: 8, ..Default::default() };
/// let mut bk = Birkhoff::new(&mut opti, 2, 1, 0.0, FinalTime::Fixed(1.0), &options)?;
/// bk.add_dynamics(&mut opti, |x, u, _t| vec![x[1], u[0]])?;
/// bk.set_initial_state(&mut opti, &[0.0, 0.0])?;
/// bk.set_final_state(&mut opti, &[1.0, 0.0])?;
/// opti.minimize(bk.integrate(|_x, u, _t| u[0] * u[0])?);
/// let sol = opti.solve(&SolveOptions::default())?;
/// assert!((sol.objective() - 12.0).abs() < 1e-6);
/// # Ok::<(), mercury::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Birkhoff {
    base: Transcription,
    scheme: PseudospectralScheme,
    integration: Matrix,
    weights: Vec<f64>,
    derivatives: Vec<Vec<Sym>>,
    dynamics_added: bool,
}

impl Deref for Birkhoff {
    type Target = Transcription;

    fn deref(&self) -> &Transcription {
        &self.base
    }
}

impl Birkhoff {
    /// Creates the state, control and derivative variables of a problem on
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
        let (nodes, _) = spectral_grid("birkhoff", options.scheme, options.n_nodes)?;
        let integration = birkhoff_integration_matrix(&nodes)?;
        let last = options.n_nodes - 1;
        let weights = (0..options.n_nodes)
            .map(|j| integration[(last, j)])
            .collect();
        let base = Transcription::new(
            opti,
            n_states,
            n_controls,
            unit_tau(&nodes),
            options.n_nodes,
            t0,
            final_time,
        )?;
        let derivatives = (0..options.n_nodes)
            .map(|_| opti.variables(Var::vector(n_states, 0.0)))
            .collect::<Result<_>>()?;
        Ok(Self {
            base,
            scheme: options.scheme,
            integration,
            weights,
            derivatives,
            dynamics_added: false,
        })
    }

    /// The node family.
    pub const fn scheme(&self) -> PseudospectralScheme {
        self.scheme
    }

    /// The integration matrix `B` on `[-1, 1]`.
    pub const fn integration_matrix(&self) -> &Matrix {
        &self.integration
    }

    /// The quadrature weights on `[-1, 1]`: the last row of `B`.
    pub fn quadrature_weights(&self) -> &[f64] {
        &self.weights
    }

    /// The derivative variables `dx/dτ` on `[-1, 1]`, one row per node.
    pub fn derivatives(&self) -> &[Vec<Sym>] {
        &self.derivatives
    }

    /// Constrains the states to follow `xdot = dynamics(x, u, t)`, model
    /// code written once over [`Scalar`](crate::Scalar). Every constraint
    /// is built before any is added, so a failure adds nothing.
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
                "birkhoff: dynamics were already added".to_owned(),
            ));
        }
        let rates = node_rates(&self.base, "birkhoff", dynamics)?;
        let half = self.duration() * 0.5;
        let n = self.n_nodes();
        let (states, v) = (self.states(), &self.derivatives);
        let mut constraints = Vec::with_capacity((2 * n - 1) * self.n_states());
        for s in 0..self.n_states() {
            for (i, rate) in rates.iter().enumerate() {
                constraints.push(v[i][s] - half * rate[s]);
            }
            for i in 1..n {
                let integral = (0..n).fold(Sym::from(0.0), |acc, j| {
                    acc + v[j][s] * self.integration[(i, j)]
                });
                constraints.push(states[i][s] - states[0][s] - integral);
            }
        }
        for constraint in constraints {
            opti.subject_to(Constraint::eq(constraint, 0.0))?;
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
        weighted_sum(&self.base, "birkhoff", &self.weights, integrand)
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
