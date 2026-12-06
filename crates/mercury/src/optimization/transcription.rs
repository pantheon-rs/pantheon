//! Optimal-control transcription: states and controls on a time grid as
//! [`Opti`] decision variables, with dynamics imposed as constraints.
//!
//! [`Transcription`] holds what every method shares: the node grid, the
//! state and control variables, a fixed or free final time, boundary
//! conditions and initial guesses. A method such as [`DirectCollocation`]
//! builds one and adds its own dynamics constraints and integration rule.
//!
//! ```
//! use mercury::opti::{Opti, SolveOptions};
//! use mercury::transcription::{CollocationOptions, DirectCollocation, FinalTime};
//!
//! // Move a unit mass from rest at 0 to rest at 1 in 2 s with least effort.
//! let mut opti = Opti::new();
//! let mut dc = DirectCollocation::new(
//!     &mut opti, 2, 1, 0.0, FinalTime::Fixed(2.0), &CollocationOptions::default(),
//! )?;
//! dc.add_dynamics(&mut opti, |x, u, _t| vec![x[1], u[0]])?;
//! dc.set_initial_state(&mut opti, &[0.0, 0.0])?;
//! dc.set_final_state(&mut opti, &[1.0, 0.0])?;
//! opti.minimize(dc.integrate(|_x, u, _t| u[0] * u[0])?);
//! let sol = opti.solve(&SolveOptions::default())?;
//! assert!((sol.value(dc.state(10)?[0])? - 0.5).abs() < 1e-6);
//! # Ok::<(), mercury::Error>(())
//! ```

mod birkhoff;
mod collocation;
mod pseudospectral;
mod shooting;

pub use birkhoff::Birkhoff;
pub use collocation::{CollocationOptions, CollocationScheme, DirectCollocation};
pub use pseudospectral::{Pseudospectral, PseudospectralOptions, PseudospectralScheme};
pub use shooting::{MultipleShooting, ShootingOptions};

use crate::error::expect_len;
use crate::opti::{Constraint, Opti, Var};
use crate::{Error, Result, Sym};

/// The end of the time horizon.
#[derive(Clone, Copy, Debug)]
pub enum FinalTime {
    /// A known final time, greater than the initial time.
    Fixed(f64),
    /// A decision variable (or expression) of the same [`Opti`]; bound it
    /// above the initial time yourself.
    Free(Sym),
}

/// The variables and time grid shared by every transcription method.
///
/// States sit on the nodes of a normalized grid `tau` in `[0, 1]`, mapped to
/// time as `t0 + tau · (tf - t0)`. Controls are indexed by control node; a
/// method decides how many there are.
///
/// Its symbols belong to the [`Opti`] it was created in, so use it only
/// while that problem is alive.
#[derive(Clone, Debug)]
pub struct Transcription {
    states: Vec<Vec<Sym>>,
    controls: Vec<Vec<Sym>>,
    tau: Vec<f64>,
    t0: f64,
    final_time: FinalTime,
}

impl Transcription {
    /// Creates `n_states` state variables at each point of `tau` and
    /// `n_controls` control variables at each of `n_control_nodes` control
    /// nodes, all initialized to zero.
    ///
    /// # Errors
    /// [`Error::Invalid`] for no states, fewer than 2 nodes, a `tau` that is
    /// not strictly increasing within `[0, 1]`, a non-finite `t0`, a fixed
    /// final time not greater than `t0`, or a free final time from another
    /// problem.
    pub fn new(
        opti: &mut Opti,
        n_states: usize,
        n_controls: usize,
        tau: Vec<f64>,
        n_control_nodes: usize,
        t0: f64,
        final_time: FinalTime,
    ) -> Result<Self> {
        if n_states == 0 {
            return Err(Error::Invalid(
                "transcription: needs at least 1 state".to_owned(),
            ));
        }
        if tau.len() < 2 {
            return Err(Error::Invalid(format!(
                "transcription: needs at least 2 nodes, got {}",
                tau.len()
            )));
        }
        let in_unit = |t: &f64| (0.0..=1.0).contains(t);
        if !tau.iter().all(in_unit) || tau.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::Invalid(
                "transcription: tau must increase strictly within [0, 1]".to_owned(),
            ));
        }
        if !t0.is_finite() {
            return Err(Error::Invalid(format!(
                "transcription: initial time {t0} is not finite"
            )));
        }
        match final_time {
            FinalTime::Fixed(tf) if !(tf.is_finite() && tf > t0) => {
                return Err(Error::Invalid(format!(
                    "transcription: final time {tf} must be finite and after {t0}"
                )));
            }
            FinalTime::Free(tf) if !opti.owns(tf) => {
                return Err(Error::Invalid(
                    "transcription: free final time is not a symbol of this Opti".to_owned(),
                ));
            }
            _ => {}
        }
        let mut nodes = |n_nodes: usize, width: usize| -> Result<Vec<Vec<Sym>>> {
            (0..n_nodes)
                .map(|_| {
                    if width == 0 {
                        Ok(Vec::new())
                    } else {
                        opti.variables(Var::vector(width, 0.0))
                    }
                })
                .collect()
        };
        let states = nodes(tau.len(), n_states)?;
        let controls = nodes(n_control_nodes, n_controls)?;
        Ok(Self {
            states,
            controls,
            tau,
            t0,
            final_time,
        })
    }

    /// State variables, one row per node.
    pub fn states(&self) -> &[Vec<Sym>] {
        &self.states
    }

    /// Control variables, one row per control node.
    pub fn controls(&self) -> &[Vec<Sym>] {
        &self.controls
    }

    /// The state at node `k`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `k` is out of range.
    pub fn state(&self, k: usize) -> Result<&[Sym]> {
        row("state node", &self.states, k)
    }

    /// The control at control node `k`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `k` is out of range.
    pub fn control(&self, k: usize) -> Result<&[Sym]> {
        row("control node", &self.controls, k)
    }

    /// State component `i` at every node, for bounds and path constraints.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `i` is out of range.
    pub fn state_trajectory(&self, i: usize) -> Result<Vec<Sym>> {
        column("state", &self.states, self.n_states(), i)
    }

    /// Control component `i` at every control node.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `i` is out of range.
    pub fn control_trajectory(&self, i: usize) -> Result<Vec<Sym>> {
        column("control", &self.controls, self.n_controls(), i)
    }

    /// The normalized node grid.
    pub fn tau(&self) -> &[f64] {
        &self.tau
    }

    /// Number of state nodes.
    pub const fn n_nodes(&self) -> usize {
        self.states.len()
    }

    /// Number of states per node.
    pub fn n_states(&self) -> usize {
        self.states[0].len()
    }

    /// Number of controls per control node.
    pub fn n_controls(&self) -> usize {
        self.controls.first().map_or(0, Vec::len)
    }

    /// The initial time.
    pub const fn t0(&self) -> f64 {
        self.t0
    }

    /// The final time, fixed or free.
    pub const fn final_time(&self) -> FinalTime {
        self.final_time
    }

    /// `tf - t0`, symbolic when the final time is free.
    ///
    /// # Panics
    /// Outside the life of the problem the transcription was created in.
    pub fn duration(&self) -> Sym {
        match self.final_time {
            FinalTime::Fixed(tf) => Sym::from(tf - self.t0),
            FinalTime::Free(tf) => tf - self.t0,
        }
    }

    /// The time at normalized position `tau`: `t0 + tau · (tf - t0)`.
    ///
    /// # Panics
    /// Outside the life of the problem the transcription was created in.
    pub fn time_at_tau(&self, tau: f64) -> Sym {
        self.duration() * tau + self.t0
    }

    /// The time at state node `k`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `k` is out of range.
    pub fn time_at(&self, k: usize) -> Result<Sym> {
        let tau = self.tau.get(k).ok_or_else(|| out_of_range("node", k))?;
        Ok(self.time_at_tau(*tau))
    }

    /// Constrains the first node's state to `x0`.
    ///
    /// # Errors
    /// [`Error::Shape`] if `x0` does not have one value per state;
    /// [`Error::Invalid`] for a NaN value.
    pub fn set_initial_state(&self, opti: &mut Opti, x0: &[f64]) -> Result<()> {
        pin(opti, &self.states[0], x0)
    }

    /// Constrains the last node's state to `xf`.
    ///
    /// # Errors
    /// As [`set_initial_state`](Self::set_initial_state).
    pub fn set_final_state(&self, opti: &mut Opti, xf: &[f64]) -> Result<()> {
        pin(opti, &self.states[self.n_nodes() - 1], xf)
    }

    /// Constrains state component `i` at the first node to `value`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `i` is out of range or `value` is NaN.
    pub fn set_initial_state_component(&self, opti: &mut Opti, i: usize, value: f64) -> Result<()> {
        let x = self.states[0]
            .get(i)
            .ok_or_else(|| out_of_range("state", i))?;
        pin(opti, &[*x], &[value])
    }

    /// Constrains state component `i` at the last node to `value`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `i` is out of range or `value` is NaN.
    pub fn set_final_state_component(&self, opti: &mut Opti, i: usize, value: f64) -> Result<()> {
        let x = self.states[self.n_nodes() - 1]
            .get(i)
            .ok_or_else(|| out_of_range("state", i))?;
        pin(opti, &[*x], &[value])
    }

    /// Initial guess for state component `i`: linear in `tau` from `start`
    /// to `end`.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `i` is out of range or a value is not finite.
    pub fn guess_state(&self, opti: &mut Opti, i: usize, start: f64, end: f64) -> Result<()> {
        let xs = self.state_trajectory(i)?;
        for (x, tau) in xs.iter().zip(&self.tau) {
            opti.set_initial(*x, start + (end - start) * tau)?;
        }
        Ok(())
    }

    /// Initial guess `value` for control component `i` at every control
    /// node.
    ///
    /// # Errors
    /// [`Error::Invalid`] if `i` is out of range or `value` is not finite.
    pub fn guess_control(&self, opti: &mut Opti, i: usize, value: f64) -> Result<()> {
        for u in self.control_trajectory(i)? {
            opti.set_initial(u, value)?;
        }
        Ok(())
    }
}

fn pin(opti: &mut Opti, xs: &[Sym], values: &[f64]) -> Result<()> {
    expect_len(
        || "boundary state: values".to_owned(),
        xs.len(),
        values.len(),
    )?;
    if values.iter().any(|v| v.is_nan()) {
        return Err(Error::Invalid("boundary state value is NaN".to_owned()));
    }
    for (x, v) in xs.iter().zip(values) {
        opti.subject_to(Constraint::eq(*x, *v))?;
    }
    Ok(())
}

fn row<'a>(what: &str, rows: &'a [Vec<Sym>], k: usize) -> Result<&'a [Sym]> {
    rows.get(k)
        .map(Vec::as_slice)
        .ok_or_else(|| out_of_range(what, k))
}

fn column(what: &str, rows: &[Vec<Sym>], width: usize, i: usize) -> Result<Vec<Sym>> {
    if i >= width {
        return Err(out_of_range(what, i));
    }
    Ok(rows.iter().map(|r| r[i]).collect())
}

fn out_of_range(what: &str, i: usize) -> Error {
    Error::Invalid(format!("transcription: {what} index {i} is out of range"))
}
