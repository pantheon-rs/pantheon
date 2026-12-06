//! Direct collocation: states and controls at every node, dynamics imposed
//! as one defect per state per interval.

use std::ops::Deref;

use super::{FinalTime, Transcription};
use crate::error::expect_len;
use crate::opti::{Constraint, Opti};
use crate::{Error, Result, Sym, linspace};

/// How [`DirectCollocation`] integrates the dynamics over an interval.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CollocationScheme {
    /// `x[k+1] - x[k] = h/2 · (f[k] + f[k+1])`, second order.
    #[default]
    Trapezoidal,
    /// Simpson's rule with the midpoint state from Hermite interpolation
    /// and the midpoint control averaged, fourth order (compressed form).
    HermiteSimpson,
}

/// Options for [`DirectCollocation::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollocationOptions {
    /// Defect scheme.
    pub scheme: CollocationScheme,
    /// Number of uniformly spaced nodes, endpoints included (at least 2).
    pub n_nodes: usize,
}

impl Default for CollocationOptions {
    fn default() -> Self {
        Self {
            scheme: CollocationScheme::Trapezoidal,
            n_nodes: 21,
        }
    }
}

/// Direct collocation on a uniform grid, with states and controls at every
/// node. Dereferences to the shared [`Transcription`].
#[derive(Clone, Debug)]
pub struct DirectCollocation {
    base: Transcription,
    scheme: CollocationScheme,
    dynamics_added: bool,
    /// Hermite-Simpson interval midpoints `(x, u, t)`, once dynamics are added.
    midpoints: Vec<Midpoint>,
}

type Midpoint = (Vec<Sym>, Vec<Sym>, Sym);

impl Deref for DirectCollocation {
    type Target = Transcription;

    fn deref(&self) -> &Transcription {
        &self.base
    }
}

impl DirectCollocation {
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
        options: &CollocationOptions,
    ) -> Result<Self> {
        if options.n_nodes < 2 {
            return Err(Error::Invalid(format!(
                "collocation: needs at least 2 nodes, got {}",
                options.n_nodes
            )));
        }
        let tau = linspace(0.0, 1.0, options.n_nodes)?;
        let base = Transcription::new(
            opti,
            n_states,
            n_controls,
            tau,
            options.n_nodes,
            t0,
            final_time,
        )?;
        Ok(Self {
            base,
            scheme: options.scheme,
            dynamics_added: false,
            midpoints: Vec::new(),
        })
    }

    /// The defect scheme.
    pub const fn scheme(&self) -> CollocationScheme {
        self.scheme
    }

    /// Number of intervals, `n_nodes - 1`.
    pub fn n_intervals(&self) -> usize {
        self.n_nodes() - 1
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
    pub fn add_dynamics<F>(&mut self, opti: &mut Opti, mut dynamics: F) -> Result<()>
    where
        F: FnMut(&[Sym], &[Sym], Sym) -> Vec<Sym>,
    {
        if self.dynamics_added {
            return Err(Error::Invalid(
                "collocation: dynamics were already added".to_owned(),
            ));
        }
        let n = self.n_states();
        let mut f = |x: &[Sym], u: &[Sym], t: Sym| -> Result<Vec<Sym>> {
            let xdot = dynamics(x, u, t);
            expect_len(|| "collocation: dynamics outputs".to_owned(), n, xdot.len())?;
            Ok(xdot)
        };
        let h = self.duration() / count(self.n_intervals());
        let times = (0..self.n_nodes())
            .map(|k| self.time_at(k))
            .collect::<Result<Vec<_>>>()?;
        let rates = (0..self.n_nodes())
            .map(|k| f(&self.states()[k], &self.controls()[k], times[k]))
            .collect::<Result<Vec<_>>>()?;
        let mut defects = Vec::with_capacity(self.n_intervals() * n);
        let mut midpoints = Vec::new();
        for k in 0..self.n_intervals() {
            let (x0, x1) = (&self.states()[k], &self.states()[k + 1]);
            let (f0, f1) = (&rates[k], &rates[k + 1]);
            match self.scheme {
                CollocationScheme::Trapezoidal => {
                    defects.extend((0..n).map(|i| x1[i] - x0[i] - h * 0.5 * (f0[i] + f1[i])));
                }
                CollocationScheme::HermiteSimpson => {
                    let x_mid: Vec<Sym> = (0..n)
                        .map(|i| (x0[i] + x1[i]) * 0.5 + h / 8.0 * (f0[i] - f1[i]))
                        .collect();
                    let (u0, u1) = (&self.controls()[k], &self.controls()[k + 1]);
                    let u_mid: Vec<Sym> = u0.iter().zip(u1).map(|(a, b)| (*a + *b) * 0.5).collect();
                    let t_mid = (times[k] + times[k + 1]) * 0.5;
                    let fm = f(&x_mid, &u_mid, t_mid)?;
                    defects.extend(
                        (0..n).map(|i| x1[i] - x0[i] - h / 6.0 * (f0[i] + fm[i] * 4.0 + f1[i])),
                    );
                    midpoints.push((x_mid, u_mid, t_mid));
                }
            }
        }
        for defect in defects {
            opti.subject_to(Constraint::eq(defect, 0.0))?;
        }
        self.dynamics_added = true;
        self.midpoints = midpoints;
        Ok(())
    }

    /// The integral over the horizon of `integrand(x, u, t)`, with the
    /// scheme's own rule on each interval: the trapezoid, or for
    /// Hermite-Simpson Simpson's rule at the interval's collocation midpoint.
    /// Use it for running costs; it couples every node, unlike
    /// [`quadrature`](Self::quadrature).
    ///
    /// # Errors
    /// [`Error::Invalid`] for Hermite-Simpson before
    /// [`add_dynamics`](Self::add_dynamics), which defines the midpoints.
    ///
    /// # Panics
    /// If `integrand` uses symbols of another trace.
    pub fn integrate<F>(&self, mut integrand: F) -> Result<Sym>
    where
        F: FnMut(&[Sym], &[Sym], Sym) -> Sym,
    {
        if self.scheme == CollocationScheme::HermiteSimpson && !self.dynamics_added {
            return Err(Error::Invalid(
                "collocation: Hermite-Simpson integrate needs add_dynamics first".to_owned(),
            ));
        }
        let h = self.duration() / count(self.n_intervals());
        let nodes = (0..self.n_nodes())
            .map(|k| {
                Ok(integrand(
                    &self.states()[k],
                    &self.controls()[k],
                    self.time_at(k)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let sum = (0..self.n_intervals()).fold(Sym::from(0.0), |acc, k| {
            acc + match self.scheme {
                CollocationScheme::Trapezoidal => (nodes[k] + nodes[k + 1]) * 0.5,
                CollocationScheme::HermiteSimpson => {
                    let (x, u, t) = &self.midpoints[k];
                    (nodes[k] + integrand(x, u, *t) * 4.0 + nodes[k + 1]) / 6.0
                }
            }
        });
        Ok(h * sum)
    }

    /// The integral over the horizon of `integrand`, sampled at the nodes:
    /// composite Simpson for [`HermiteSimpson`](CollocationScheme::HermiteSimpson)
    /// with an even number of intervals, composite trapezoid otherwise.
    ///
    /// Simpson's node weights alternate, so a cost on controls integrated
    /// this way lets the optimal control oscillate node to node under
    /// Hermite-Simpson; [`integrate`](Self::integrate) does not.
    ///
    /// # Errors
    /// [`Error::Shape`] if `integrand` does not have one value per node.
    ///
    /// # Panics
    /// If `integrand` holds symbols of another trace.
    pub fn quadrature(&self, integrand: &[Sym]) -> Result<Sym> {
        let n = self.n_nodes();
        expect_len(|| "collocation: integrand".to_owned(), n, integrand.len())?;
        let h = self.duration() / count(n - 1);
        let last = n - 1;
        if self.scheme == CollocationScheme::HermiteSimpson && last.is_multiple_of(2) {
            let sum = (1..last).fold(integrand[0] + integrand[last], |acc, k| {
                acc + integrand[k] * if k % 2 == 0 { 2.0 } else { 4.0 }
            });
            return Ok(h / 3.0 * sum);
        }
        let ends = (integrand[0] + integrand[last]) * 0.5;
        Ok(h * (1..last).fold(ends, |acc, k| acc + integrand[k]))
    }
}

fn count(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("node count exceeds u32::MAX"))
}
