//! Adaptive explicit simulation of `y' = f(t, y)`, after Metis `solve_ivp`.
//!
//! [`solve_ivp`] is Dormand-Prince 5(4) with error control and dense
//! output, in plain Rust on `f64`: it never calls CasADi. For a solve that
//! must be differentiated or traced, use
//! [`Function::integrator`](crate::Function::integrator) instead.
//!
//! ```
//! use mercury::ivp::{IvpOptions, solve_ivp};
//!
//! // y' = -y/2 from y(0) = 2.5, sampled at t = 0, 1, ..., 10.
//! let t_eval: Vec<f64> = (0..=10).map(f64::from).collect();
//! let sol = solve_ivp(
//!     |_t, y: &[f64]| vec![-0.5 * y[0]],
//!     (0.0, 10.0),
//!     &[2.5],
//!     Some(&t_eval),
//!     &IvpOptions::default(),
//! )?;
//! for (t, y) in sol.t.iter().zip(&sol.y) {
//!     assert!((y[0] - 2.5 * (-0.5 * t).exp()).abs() < 1e-6);
//! }
//! # Ok::<(), mercury::Error>(())
//! ```

use crate::error::{Error, Result, expect_len};

/// Tolerances and limits for [`solve_ivp`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IvpOptions {
    /// Relative tolerance on each component's local error.
    pub rtol: f64,
    /// Absolute tolerance on each component's local error.
    pub atol: f64,
    /// Largest step magnitude; `f64::INFINITY` for none.
    pub max_step: f64,
    /// Magnitude of the first step; `None` picks it from the dynamics
    /// (Hairer, Nørsett and Wanner's estimate).
    pub first_step: Option<f64>,
    /// Most right-hand-side evaluations before the solve fails.
    pub max_evals: usize,
}

impl Default for IvpOptions {
    /// Metis' tolerances (`rtol = 1e-6`, `atol = 1e-8`), no step limit, an
    /// automatic first step and at most a million evaluations.
    fn default() -> Self {
        Self {
            rtol: 1e-6,
            atol: 1e-8,
            max_step: f64::INFINITY,
            first_step: None,
            max_evals: 1_000_000,
        }
    }
}

/// The trajectory and work of a successful [`solve_ivp`].
#[derive(Clone, Debug, PartialEq)]
pub struct IvpSolution {
    /// Output times: `t_eval`, or every accepted step from `t0` to `tf`.
    pub t: Vec<f64>,
    /// The state at each output time.
    pub y: Vec<Vec<f64>>,
    /// Right-hand-side evaluations.
    pub n_evals: usize,
    /// Accepted steps.
    pub n_steps: usize,
    /// Rejected step attempts.
    pub n_rejected: usize,
}

// Dormand-Prince 5(4): nodes, stage matrix, fifth-order weights, the
// difference to the embedded fourth-order weights, and the coefficients of
// the fourth-order continuous extension in powers θ, θ², θ³, θ⁴ (as in
// Hairer's DOPRI5 and SciPy's RK45).
const C: [f64; 6] = [0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0];
const A: [[f64; 5]; 6] = [
    [0.0; 5],
    [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0],
    [
        19372.0 / 6561.0,
        -25360.0 / 2187.0,
        64448.0 / 6561.0,
        -212.0 / 729.0,
        0.0,
    ],
    [
        9017.0 / 3168.0,
        -355.0 / 33.0,
        46732.0 / 5247.0,
        49.0 / 176.0,
        -5103.0 / 18656.0,
    ],
];
const B: [f64; 6] = [
    35.0 / 384.0,
    0.0,
    500.0 / 1113.0,
    125.0 / 192.0,
    -2187.0 / 6784.0,
    11.0 / 84.0,
];
const E: [f64; 7] = [
    71.0 / 57600.0,
    0.0,
    -71.0 / 16695.0,
    71.0 / 1920.0,
    -17253.0 / 339_200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
];
const P: [[f64; 4]; 7] = [
    [
        1.0,
        -8_048_581_381.0 / 2_820_520_608.0,
        8_663_915_743.0 / 2_820_520_608.0,
        -12_715_105_075.0 / 11_282_082_432.0,
    ],
    [0.0; 4],
    [
        0.0,
        131_558_114_200.0 / 32_700_410_799.0,
        -68_118_460_800.0 / 10_900_136_933.0,
        87_487_479_700.0 / 32_700_410_799.0,
    ],
    [
        0.0,
        -1_754_552_775.0 / 470_086_768.0,
        14_199_869_525.0 / 1_410_260_304.0,
        -10_690_763_975.0 / 1_880_347_072.0,
    ],
    [
        0.0,
        127_303_824_393.0 / 49_829_197_408.0,
        -318_862_633_887.0 / 49_829_197_408.0,
        701_980_252_875.0 / 199_316_789_632.0,
    ],
    [
        0.0,
        -282_668_133.0 / 205_662_961.0,
        2_019_193_451.0 / 616_988_883.0,
        -1_453_857_185.0 / 822_651_844.0,
    ],
    [
        0.0,
        40_617_522.0 / 29_380_423.0,
        -110_615_467.0 / 29_380_423.0,
        69_997_945.0 / 29_380_423.0,
    ],
];

const SAFETY: f64 = 0.9;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;
/// `1 / (q + 1)` for the fourth-order error estimate.
const ERROR_EXPONENT: f64 = -0.2;

/// Solves `y' = f(t, y)` from `y(t0) = y0` over `t_span = (t0, tf)`
/// (backward if `tf < t0`) with adaptive Dormand-Prince 5(4) steps.
///
/// Each step keeps every component's local error estimate within
/// `atol + rtol·|y|` in the RMS sense. With `t_eval` the trajectory is
/// sampled there from each step's fourth-order continuous extension;
/// without it the output is every accepted step.
///
/// # Errors
/// - [`Error::Invalid`] for an empty state, equal or non-finite endpoints,
///   tolerances that are not positive (`atol` may be zero), a non-positive
///   step limit or first step, or `t_eval` outside `t_span` or not strictly
///   monotone in the direction of integration.
/// - [`Error::Shape`] if `f` returns a vector of another length.
/// - [`Error::Integration`] with the time reached when the step size
///   underflows (also how a state that keeps turning non-finite ends) or
///   the evaluation budget runs out. No partial trajectory is returned.
pub fn solve_ivp<F>(
    mut f: F,
    t_span: (f64, f64),
    y0: &[f64],
    t_eval: Option<&[f64]>,
    opts: &IvpOptions,
) -> Result<IvpSolution>
where
    F: FnMut(f64, &[f64]) -> Vec<f64>,
{
    validate(t_span, y0, t_eval, opts)?;
    let (t0, tf) = t_span;
    let dim = y0.len();
    let mut solver = Solver {
        rhs: |time: f64, state: &[f64]| -> Result<Vec<f64>> {
            let dy = f(time, state);
            expect_len(
                || format!("solve_ivp: f(t, y) at t = {time}"),
                dim,
                dy.len(),
            )?;
            Ok(dy)
        },
        opts,
        dir: (tf - t0).signum(),
        n_evals: 0,
        n_rejected: 0,
    };
    let mut output = Output::new(t_eval);

    let mut time = t0;
    let mut state = y0.to_vec();
    let mut slope = solver.eval(time, &state)?;
    let mut h_abs = match opts.first_step {
        Some(h) => h.min((tf - t0).abs()),
        None => solver.initial_step(t_span, &state, &slope)?,
    };
    output.start(time, &state);
    let mut n_steps = 0;
    loop {
        let mut step = solver.step(time, tf, &state, slope, h_abs)?;
        n_steps += 1;
        output.record(time, &state, &step);
        if step.last {
            break;
        }
        h_abs = step.next_h_abs;
        time = step.time;
        state = step.state;
        slope = step.stages.swap_remove(6);
    }

    Ok(IvpSolution {
        t: output.t,
        y: output.y,
        n_evals: solver.n_evals,
        n_steps,
        n_rejected: solver.n_rejected,
    })
}

/// An accepted step: where it ended, its stages for dense output, and the
/// step size to try next.
struct Step {
    time: f64,
    last: bool,
    state: Vec<f64>,
    h: f64,
    stages: Vec<Vec<f64>>,
    next_h_abs: f64,
}

struct Solver<'a, R> {
    rhs: R,
    opts: &'a IvpOptions,
    dir: f64,
    n_evals: usize,
    n_rejected: usize,
}

impl<R> Solver<'_, R>
where
    R: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
{
    fn eval(&mut self, time: f64, state: &[f64]) -> Result<Vec<f64>> {
        self.n_evals += 1;
        (self.rhs)(time, state)
    }

    /// Attempts steps from `(time, state)` toward `tf`, shrinking on
    /// rejection, until one is accepted.
    fn step(
        &mut self,
        time: f64,
        tf: f64,
        state: &[f64],
        slope: Vec<f64>,
        h_abs: f64,
    ) -> Result<Step> {
        let min_step = 10.0 * (next_up(time.abs()) - time.abs());
        let mut h_abs = h_abs.min(self.opts.max_step).max(min_step);
        let mut rejected = false;
        let mut non_finite = false;
        let mut stages = vec![slope; 7];
        loop {
            if h_abs < min_step {
                let reason = if non_finite {
                    "step size underflow; the state turned non-finite"
                } else {
                    "step size underflow"
                };
                return Err(Error::Integration {
                    t: time,
                    reason: reason.to_owned(),
                });
            }
            if self.n_evals + 6 > self.opts.max_evals {
                return Err(Error::Integration {
                    t: time,
                    reason: format!("evaluation limit of {} reached", self.opts.max_evals),
                });
            }
            let mut end = h_abs.mul_add(self.dir, time);
            let last = (end - tf) * self.dir >= 0.0;
            if last {
                end = tf;
            }
            let h = end - time;
            h_abs = h.abs();
            let (next, norm) = self.attempt(time, state, h, &mut stages)?;
            if norm.is_nan() || !next.iter().chain(&stages[6]).all(|v| v.is_finite()) {
                non_finite = true;
                rejected = true;
                self.n_rejected += 1;
                h_abs *= MIN_FACTOR;
            } else if norm < 1.0 {
                let mut factor = if norm == 0.0 {
                    MAX_FACTOR
                } else {
                    (SAFETY * norm.powf(ERROR_EXPONENT)).min(MAX_FACTOR)
                };
                if rejected {
                    factor = factor.min(1.0);
                }
                return Ok(Step {
                    time: end,
                    last,
                    state: next,
                    h,
                    stages,
                    next_h_abs: h_abs * factor,
                });
            } else {
                rejected = true;
                self.n_rejected += 1;
                h_abs *= (SAFETY * norm.powf(ERROR_EXPONENT)).max(MIN_FACTOR);
            }
        }
    }

    /// One Dormand-Prince step of size `h`, given `stages[0] = f(time,
    /// state)`: fills the other stages (the last is the derivative at the
    /// new state) and returns the new state and the RMS of the scaled error
    /// estimate.
    fn attempt(
        &mut self,
        time: f64,
        state: &[f64],
        h: f64,
        stages: &mut [Vec<f64>],
    ) -> Result<(Vec<f64>, f64)> {
        let dim = state.len();
        let combine = |weights: &[f64], stages: &[Vec<f64>]| -> Vec<f64> {
            (0..dim)
                .map(|i| {
                    let incr: f64 = weights.iter().zip(stages).map(|(w, k)| w * k[i]).sum();
                    h.mul_add(incr, state[i])
                })
                .collect()
        };
        for s in 1..6 {
            let at = combine(&A[s][..s], stages);
            stages[s] = self.eval(C[s].mul_add(h, time), &at)?;
        }
        let next = combine(&B, stages);
        stages[6] = self.eval(time + h, &next)?;
        let opts = self.opts;
        let norm = rms((0..dim).map(|i| {
            let err = h * E.iter().zip(&*stages).map(|(e, k)| e * k[i]).sum::<f64>();
            err / opts
                .rtol
                .mul_add(state[i].abs().max(next[i].abs()), opts.atol)
        }));
        Ok((next, norm))
    }

    /// Hairer, Nørsett and Wanner's first-step estimate (II.4), as in
    /// `SciPy`.
    fn initial_step(&mut self, (t0, tf): (f64, f64), y0: &[f64], f0: &[f64]) -> Result<f64> {
        let opts = self.opts;
        let interval = (tf - t0).abs();
        let scale: Vec<f64> = y0
            .iter()
            .map(|y| opts.rtol.mul_add(y.abs(), opts.atol))
            .collect();
        let d0 = rms(y0.iter().zip(&scale).map(|(y, s)| y / s));
        let d1 = rms(f0.iter().zip(&scale).map(|(f, s)| f / s));
        let h0 = if d0 < 1e-5 || d1 < 1e-5 {
            1e-6
        } else {
            0.01 * d0 / d1
        }
        .min(interval);
        let y1: Vec<f64> = y0
            .iter()
            .zip(f0)
            .map(|(y, f)| (h0 * self.dir).mul_add(*f, *y))
            .collect();
        let f1 = self.eval(h0.mul_add(self.dir, t0), &y1)?;
        let d2 = rms(f1.iter().zip(f0).zip(&scale).map(|((a, b), s)| (a - b) / s)) / h0;
        let h1 = if d1 <= 1e-15 && d2 <= 1e-15 {
            (h0 * 1e-3).max(1e-6)
        } else {
            (0.01 / d1.max(d2)).powf(0.2)
        };
        let h = (100.0 * h0).min(h1).min(interval).min(opts.max_step);
        // Non-finite dynamics at the start leave the step to the rejection
        // loop.
        Ok(if h.is_finite() && h > 0.0 { h } else { h0 })
    }
}

/// The samples [`solve_ivp`] returns: at `t_eval`, or at every step.
struct Output<'a> {
    t_eval: Option<&'a [f64]>,
    next: usize,
    t: Vec<f64>,
    y: Vec<Vec<f64>>,
}

impl<'a> Output<'a> {
    const fn new(t_eval: Option<&'a [f64]>) -> Self {
        Self {
            t_eval,
            next: 0,
            t: Vec::new(),
            y: Vec::new(),
        }
    }

    fn push(&mut self, time: f64, state: Vec<f64>) {
        self.t.push(time);
        self.y.push(state);
    }

    #[allow(clippy::float_cmp)] // Only a requested time exactly at t0 is y0.
    fn start(&mut self, t0: f64, y0: &[f64]) {
        match self.t_eval {
            None => self.push(t0, y0.to_vec()),
            Some(te) => {
                if te.first() == Some(&t0) {
                    self.next = 1;
                    self.push(t0, y0.to_vec());
                }
            }
        }
    }

    /// Samples the step from `(time, state)` that ended at `step.time`.
    #[allow(clippy::float_cmp)] // A requested time exactly at a step end is that state.
    fn record(&mut self, time: f64, state: &[f64], step: &Step) {
        let Some(te) = self.t_eval else {
            self.push(step.time, step.state.clone());
            return;
        };
        let dir = step.h.signum();
        while let Some(&at) = te.get(self.next) {
            if (at - step.time) * dir > 0.0 {
                break;
            }
            let sample = if at == step.time {
                step.state.clone()
            } else {
                dense(state, &step.stages, step.h, (at - time) / step.h)
            };
            self.push(at, sample);
            self.next += 1;
        }
    }
}

fn validate(
    (t0, tf): (f64, f64),
    y0: &[f64],
    t_eval: Option<&[f64]>,
    opts: &IvpOptions,
) -> Result<()> {
    let invalid = |what: &str| Err(Error::Invalid(format!("solve_ivp: {what}")));
    if y0.is_empty() {
        return invalid("y0 must be non-empty");
    }
    if !(t0.is_finite() && tf.is_finite()) || (tf - t0).abs() == 0.0 {
        return invalid("t_span endpoints must be finite and differ");
    }
    if !(opts.rtol > 0.0 && opts.rtol.is_finite() && opts.atol >= 0.0 && opts.atol.is_finite()) {
        return invalid("rtol must be positive and atol non-negative, both finite");
    }
    if opts.max_step.is_nan() || opts.max_step <= 0.0 {
        return invalid("max_step must be positive");
    }
    if opts.first_step.is_some_and(|h| h.is_nan() || h <= 0.0) {
        return invalid("first_step must be positive");
    }
    if let Some(te) = t_eval {
        let dir = (tf - t0).signum();
        let inside = |t: f64| (t - t0) * dir >= 0.0 && (t - tf) * dir <= 0.0;
        if !te.iter().all(|&t| inside(t)) {
            return invalid("t_eval must lie within t_span");
        }
        if !te.windows(2).all(|w| (w[1] - w[0]) * dir > 0.0) {
            return invalid("t_eval must be strictly monotone in the direction of integration");
        }
    }
    Ok(())
}

/// The continuous extension at `θ ∈ (0, 1)` of a step of size `h` from `y`
/// with stages `k`.
fn dense(y: &[f64], k: &[Vec<f64>], h: f64, theta: f64) -> Vec<f64> {
    let powers = [theta, theta * theta, theta.powi(3), theta.powi(4)];
    let b: Vec<f64> = P
        .iter()
        .map(|row| row.iter().zip(&powers).map(|(p, q)| p * q).sum())
        .collect();
    y.iter()
        .enumerate()
        .map(|(i, yi)| yi + h * (0..7).map(|j| b[j] * k[j][i]).sum::<f64>())
        .collect()
}

fn rms(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0_u32), |(s, c), v| (v.mul_add(v, s), c + 1));
    (sum / f64::from(count.max(1))).sqrt()
}

/// The next `f64` above a non-negative finite `x`.
const fn next_up(x: f64) -> f64 {
    f64::from_bits(x.to_bits() + 1)
}
