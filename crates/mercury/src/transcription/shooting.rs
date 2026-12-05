//! Multiple shooting: states at interval boundaries, controls held constant
//! over each interval, and continuity imposed through an ODE solver.

use std::ops::Deref;

use super::{FinalTime, Transcription};
use crate::opti::{Constraint, Opti};
use crate::scalar::count;
use crate::{Error, Function, OdeOptions, Result, Sym, linspace};

/// Options for [`MultipleShooting::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShootingOptions {
    /// Number of shooting intervals (at least 1); there is one more state
    /// node than intervals.
    pub n_intervals: usize,
    /// The solver that integrates each interval, CVODES by default.
    pub ode: OdeOptions,
}

impl Default for ShootingOptions {
    fn default() -> Self {
        Self {
            n_intervals: 20,
            ode: OdeOptions::default(),
        }
    }
}

/// Multiple shooting on a uniform grid. Dereferences to the shared
/// [`Transcription`].
///
/// States are decision variables at the `n_intervals + 1` interval
/// boundaries; controls are constant over each interval, one per interval.
/// [`add_dynamics`](Self::add_dynamics) integrates each interval from its
/// start state with a CasADi integrator and constrains the next boundary
/// state to the result. The integrator is one call node in the problem, so
/// IPOPT gets its sensitivities from the solver.
///
/// A running cost enters as an extra state whose derivative is the
/// integrand.
///
/// ```
/// use mercury::opti::{Opti, SolveOptions};
/// use mercury::transcription::{FinalTime, MultipleShooting, ShootingOptions};
///
/// // x' = u from x(0) = 0 to x(1) = 1 with least effort: u = 1.
/// let mut opti = Opti::new();
/// let options = ShootingOptions { n_intervals: 4, ..Default::default() };
/// let mut ms = MultipleShooting::new(&mut opti, 1, 1, 0.0, FinalTime::Fixed(1.0), &options)?;
/// ms.add_dynamics(&mut opti, |_x, u, _t| vec![u[0]])?;
/// ms.set_initial_state(&mut opti, &[0.0])?;
/// ms.set_final_state(&mut opti, &[1.0])?;
/// let u = ms.control_trajectory(0)?;
/// opti.minimize(u.iter().fold(mercury::Sym::from(0.0), |acc, u| acc + *u * *u));
/// let sol = opti.solve(&SolveOptions::default())?;
/// assert!((sol.value(u[2])? - 1.0).abs() < 1e-8);
/// # Ok::<(), mercury::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct MultipleShooting {
    base: Transcription,
    ode: OdeOptions,
    dynamics_added: bool,
}

impl Deref for MultipleShooting {
    type Target = Transcription;

    fn deref(&self) -> &Transcription {
        &self.base
    }
}

impl MultipleShooting {
    /// Creates the state and control variables of a problem on
    /// `[t0, final_time]`, initialized to zero.
    ///
    /// # Errors
    /// As [`Transcription::new`], and [`Error::Invalid`] for no intervals.
    pub fn new(
        opti: &mut Opti,
        n_states: usize,
        n_controls: usize,
        t0: f64,
        final_time: FinalTime,
        options: &ShootingOptions,
    ) -> Result<Self> {
        if options.n_intervals == 0 {
            return Err(Error::Invalid(
                "multiple shooting: needs at least 1 interval".to_owned(),
            ));
        }
        let tau = linspace(0.0, 1.0, options.n_intervals + 1)?;
        let base = Transcription::new(
            opti,
            n_states,
            n_controls,
            tau,
            options.n_intervals,
            t0,
            final_time,
        )?;
        Ok(Self {
            base,
            ode: options.ode,
            dynamics_added: false,
        })
    }

    /// Number of shooting intervals.
    pub fn n_intervals(&self) -> usize {
        self.n_nodes() - 1
    }

    /// Constrains the states to follow `xdot = dynamics(x, u, t)`: the
    /// solution from each interval's start state, under that interval's
    /// control, must reach the next state. `t` is the true time along
    /// each interval, so time-varying dynamics are integrated correctly.
    ///
    /// `dynamics` is traced once into its own function, so it may use only
    /// its arguments, not other symbols of the problem. Every constraint is
    /// built before any is added, so a failure adds nothing.
    ///
    /// # Errors
    /// [`Error::Invalid`] if dynamics were already added or the ODE options
    /// are invalid; [`Error::Shape`] if `dynamics` does not return one
    /// derivative per state; [`Error::Casadi`] if CasADi rejects the
    /// integrator.
    ///
    /// # Panics
    /// If `dynamics` uses symbols other than its arguments.
    pub fn add_dynamics<F>(&mut self, opti: &mut Opti, mut dynamics: F) -> Result<()>
    where
        F: FnMut(&[Sym], &[Sym], Sym) -> Vec<Sym>,
    {
        if self.dynamics_added {
            return Err(Error::Invalid(
                "multiple shooting: dynamics were already added".to_owned(),
            ));
        }
        let (n_states, n_controls) = (self.n_states(), self.n_controls());
        // One interval in normalized time s ∈ [0, 1] with parameters
        // p = [u; t_start; h]: x' = h · f(x, u, t_start + s·h).
        let interval = Function::trace_shaped(
            "shooting_dynamics",
            &[
                ("s", (1, 1)),
                ("x", (n_states, 1)),
                ("p", (n_controls + 2, 1)),
            ],
            &[("xdot", (n_states, 1))],
            |a| {
                let (s, x, p) = (a[0][0], &a[1], &a[2]);
                let (start, step) = (p[n_controls], p[n_controls + 1]);
                let rates = dynamics(x, &p[..n_controls], start + s * step);
                vec![rates.into_iter().map(|r| r * step).collect()]
            },
        )?;
        let flow = Function::integrator("shooting", &interval, 0.0, &[1.0], &self.ode)?;
        let h = self.duration() / count(self.n_intervals());
        let mut defects = Vec::with_capacity(self.n_intervals() * n_states);
        for k in 0..self.n_intervals() {
            let mut p = self.controls()[k].clone();
            p.push(self.time_at(k)?);
            p.push(h);
            let reached = flow.call(&[&self.states()[k], &p])?;
            let next = &self.states()[k + 1];
            defects.extend(next.iter().zip(&reached[0]).map(|(x, y)| *x - *y));
        }
        for defect in defects {
            opti.subject_to(Constraint::eq(defect, 0.0))?;
        }
        self.dynamics_added = true;
        Ok(())
    }
}
