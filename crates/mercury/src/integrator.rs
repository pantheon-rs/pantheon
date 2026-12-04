//! Fixed-step explicit integrator steps for model code that steps its own
//! loop.
//!
//! Each function takes one step of size `dt` from time `t`. Dynamics are
//! closures generic in nothing but the scalar they are called with, so the
//! same step runs natively with `f64` and unrolls into the graph with
//! [`Sym`](crate::Sym): a loop of `n` steps traces `n` copies of the stages.
//!
//! The first-order steps integrate `x' = f(t, x)`; the dynamics closure is
//! called as `f(t, x)` and returns `x'`. The second-order steps integrate
//! `q'' = a(t, q)` with velocity `v = q'`; the closure is called as
//! `a(t, q)` and returns `q''`.
//!
//! ```
//! use mercury::integrator::rk4_step;
//!
//! // y' = -y from y(0) = 1, ten steps to t = 1.
//! let mut y = vec![1.0];
//! for i in 0..10 {
//!     y = rk4_step(|_t, y: &[f64]| vec![-y[0]], &y, f64::from(i) * 0.1, 0.1)?;
//! }
//! assert!((y[0] - (-1.0_f64).exp()).abs() < 1e-6);
//! # Ok::<(), mercury::Error>(())
//! ```

use crate::error::expect_len;
use crate::{Result, Scalar};

/// Coordinates and velocities after a second-order step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecondOrderStep<T> {
    /// Generalized coordinates at `t + dt`.
    pub q: Vec<T>,
    /// Generalized velocities at `t + dt`.
    pub v: Vec<T>,
}

/// The two solutions and error estimate of a Dormand-Prince step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rk45Step<T> {
    /// Fifth-order solution, the one to propagate.
    pub y5: Vec<T>,
    /// Embedded fourth-order solution.
    pub y4: Vec<T>,
    /// Local error estimate: the Euclidean norm of `y5 - y4`.
    pub error: T,
}

/// Forward Euler, first order: `x + dt f(t, x)`.
///
/// # Errors
/// [`Error::Shape`](crate::Error::Shape) if `f` returns a vector whose length
/// differs from `x`.
pub fn euler_step<T, F>(mut f: F, x: &[T], t: T, dt: T) -> Result<Vec<T>>
where
    T: Scalar,
    F: FnMut(T, &[T]) -> Vec<T>,
{
    let k1 = stage(&mut f, t, x)?;
    Ok(combine(x, dt, &[(1.0, &k1)]))
}

/// Heun's method, second order: the average of the slopes at `x` and at the
/// Euler predictor.
///
/// # Errors
/// [`Error::Shape`](crate::Error::Shape) if `f` returns a vector whose length
/// differs from `x`.
pub fn rk2_step<T, F>(mut f: F, x: &[T], t: T, dt: T) -> Result<Vec<T>>
where
    T: Scalar,
    F: FnMut(T, &[T]) -> Vec<T>,
{
    let k1 = stage(&mut f, t, x)?;
    let k2 = stage(&mut f, t + dt, &combine(x, dt, &[(1.0, &k1)]))?;
    Ok(combine(x, dt, &[(0.5, &k1), (0.5, &k2)]))
}

/// The classic fourth-order Runge-Kutta step.
///
/// # Errors
/// [`Error::Shape`](crate::Error::Shape) if `f` returns a vector whose length
/// differs from `x`.
pub fn rk4_step<T, F>(mut f: F, x: &[T], t: T, dt: T) -> Result<Vec<T>>
where
    T: Scalar,
    F: FnMut(T, &[T]) -> Vec<T>,
{
    let t_half = t + dt * 0.5;
    let k1 = stage(&mut f, t, x)?;
    let k2 = stage(&mut f, t_half, &combine(x, dt, &[(0.5, &k1)]))?;
    let k3 = stage(&mut f, t_half, &combine(x, dt, &[(0.5, &k2)]))?;
    let k4 = stage(&mut f, t + dt, &combine(x, dt, &[(1.0, &k3)]))?;
    Ok(combine(
        x,
        dt,
        &[
            (1.0 / 6.0, &k1),
            (1.0 / 3.0, &k2),
            (1.0 / 3.0, &k3),
            (1.0 / 6.0, &k4),
        ],
    ))
}

/// One Dormand-Prince 5(4) step with its embedded error estimate.
///
/// The fifth- and fourth-order solutions come from the same seven stages;
/// their difference estimates the local error for step size control. The
/// step size itself stays fixed; adapting it is the
/// caller's loop, which cannot branch on a traced error.
///
/// # Errors
/// [`Error::Shape`](crate::Error::Shape) if `f` returns a vector whose length
/// differs from `x`.
pub fn rk45_step<T, F>(mut f: F, x: &[T], t: T, dt: T) -> Result<Rk45Step<T>>
where
    T: Scalar,
    F: FnMut(T, &[T]) -> Vec<T>,
{
    let k1 = stage(&mut f, t, x)?;
    let k2 = stage(&mut f, t + dt * 0.2, &combine(x, dt, &[(0.2, &k1)]))?;
    let k3 = stage(
        &mut f,
        t + dt * 0.3,
        &combine(x, dt, &[(3.0 / 40.0, &k1), (9.0 / 40.0, &k2)]),
    )?;
    let k4 = stage(
        &mut f,
        t + dt * 0.8,
        &combine(
            x,
            dt,
            &[(44.0 / 45.0, &k1), (-56.0 / 15.0, &k2), (32.0 / 9.0, &k3)],
        ),
    )?;
    let k5 = stage(
        &mut f,
        t + dt * (8.0 / 9.0),
        &combine(
            x,
            dt,
            &[
                (19372.0 / 6561.0, &k1),
                (-25360.0 / 2187.0, &k2),
                (64448.0 / 6561.0, &k3),
                (-212.0 / 729.0, &k4),
            ],
        ),
    )?;
    let k6 = stage(
        &mut f,
        t + dt,
        &combine(
            x,
            dt,
            &[
                (9017.0 / 3168.0, &k1),
                (-355.0 / 33.0, &k2),
                (46732.0 / 5247.0, &k3),
                (49.0 / 176.0, &k4),
                (-5103.0 / 18656.0, &k5),
            ],
        ),
    )?;
    // The fifth-order weights; the seventh stage is evaluated at y5 (FSAL).
    let y5 = combine(
        x,
        dt,
        &[
            (35.0 / 384.0, &k1),
            (500.0 / 1113.0, &k3),
            (125.0 / 192.0, &k4),
            (-2187.0 / 6784.0, &k5),
            (11.0 / 84.0, &k6),
        ],
    );
    let k7 = stage(&mut f, t + dt, &y5)?;
    let y4 = combine(
        x,
        dt,
        &[
            (5179.0 / 57600.0, &k1),
            (7571.0 / 16695.0, &k3),
            (393.0 / 640.0, &k4),
            (-92097.0 / 339_200.0, &k5),
            (187.0 / 2100.0, &k6),
            (1.0 / 40.0, &k7),
        ],
    );
    let error = y5
        .iter()
        .zip(&y4)
        .fold(T::from(0.0), |sum, (&a, &b)| sum + (a - b) * (a - b))
        .sqrt();
    Ok(Rk45Step { y5, y4, error })
}

/// Störmer-Verlet (velocity Verlet), second order and symplectic: for
/// separable Hamiltonians with `a` depending on `q` only, energy error stays
/// bounded instead of drifting.
///
/// # Errors
/// [`Error::Shape`](crate::Error::Shape) if `v` and `q` differ in length, or
/// `a` returns a vector whose length differs from `q`.
pub fn stormer_verlet_step<T, A>(
    mut a: A,
    q: &[T],
    v: &[T],
    t: T,
    dt: T,
) -> Result<SecondOrderStep<T>>
where
    T: Scalar,
    A: FnMut(T, &[T]) -> Vec<T>,
{
    expect_len(|| "velocity v".to_owned(), q.len(), v.len())?;
    let a0 = stage(&mut a, t, q)?;
    let v_half = combine(v, dt, &[(0.5, &a0)]);
    let q_next = combine(q, dt, &[(1.0, &v_half)]);
    let a1 = stage(&mut a, t + dt, &q_next)?;
    let v_next = combine(&v_half, dt, &[(0.5, &a1)]);
    Ok(SecondOrderStep {
        q: q_next,
        v: v_next,
    })
}

/// Fourth-order Runge-Kutta-Nyström step: integrates `q'' = a(t, q)`
/// directly, without rewriting it as a first-order system. The stages are
/// those of the classic RK4 step on `[q, v]`, reduced to `q`:
///
/// ```text
/// k1 = a(t,        q)
/// k2 = a(t + dt/2, q + dt/2 v)
/// k3 = a(t + dt/2, q + dt/2 v + dt²/4 k1)
/// k4 = a(t + dt,   q + dt v   + dt²/2 k2)
/// q' = q + dt v + dt²/6 (k1 + k2 + k3)
/// v' = v + dt/6 (k1 + 2 k2 + 2 k3 + k4)
/// ```
///
/// # Errors
/// [`Error::Shape`](crate::Error::Shape) if `v` and `q` differ in length, or
/// `a` returns a vector whose length differs from `q`.
pub fn rkn4_step<T, A>(mut a: A, q: &[T], v: &[T], t: T, dt: T) -> Result<SecondOrderStep<T>>
where
    T: Scalar,
    A: FnMut(T, &[T]) -> Vec<T>,
{
    expect_len(|| "velocity v".to_owned(), q.len(), v.len())?;
    let dt2 = dt * dt;
    let t_half = t + dt * 0.5;
    // q + c dt v + d dt² k, element by element.
    let drift = |c: f64, d: f64, k: &[T]| -> Vec<T> {
        q.iter()
            .zip(v)
            .zip(k)
            .map(|((&qi, &vi), &ki)| qi + dt * vi * c + dt2 * ki * d)
            .collect()
    };
    let k1 = stage(&mut a, t, q)?;
    let k2 = stage(&mut a, t_half, &drift(0.5, 0.0, &k1))?;
    let k3 = stage(&mut a, t_half, &drift(0.5, 0.25, &k1))?;
    let k4 = stage(&mut a, t + dt, &drift(1.0, 0.5, &k2))?;
    let q_next = q
        .iter()
        .zip(v)
        .enumerate()
        .map(|(i, (&qi, &vi))| qi + dt * vi + dt2 * (k1[i] + k2[i] + k3[i]) * (1.0 / 6.0))
        .collect();
    let v_next = combine(
        v,
        dt,
        &[
            (1.0 / 6.0, &k1),
            (1.0 / 3.0, &k2),
            (1.0 / 3.0, &k3),
            (1.0 / 6.0, &k4),
        ],
    );
    Ok(SecondOrderStep {
        q: q_next,
        v: v_next,
    })
}

/// Calls the dynamics and checks the length of what they return.
fn stage<T, F>(f: &mut F, t: T, x: &[T]) -> Result<Vec<T>>
where
    T: Scalar,
    F: FnMut(T, &[T]) -> Vec<T>,
{
    let k = f(t, x);
    expect_len(|| "dynamics output".to_owned(), x.len(), k.len())?;
    Ok(k)
}

/// `x + dt * Σ c_j k_j`, element by element.
fn combine<T: Scalar>(x: &[T], dt: T, terms: &[(f64, &[T])]) -> Vec<T> {
    (0..x.len())
        .map(|i| {
            let slope = terms
                .iter()
                .map(|&(c, k)| k[i] * c)
                .reduce(|acc, term| acc + term)
                .unwrap_or_else(|| T::from(0.0));
            x[i] + dt * slope
        })
        .collect()
}
