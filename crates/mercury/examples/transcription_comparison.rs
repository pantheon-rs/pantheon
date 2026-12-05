//! The brachistochrone solved by every transcription: direct collocation,
//! multiple shooting, pseudospectral and Birkhoff pseudospectral. Prints
//! the optimal time, its error against the analytic cycloid, problem size,
//! IPOPT iterations and solve time for each, then a convergence sweep.

use std::f64::consts::PI;
use std::time::Instant;

use mercury::opti::{Opti, SolveOptions, Var};
use mercury::transcription::{
    Birkhoff, CollocationOptions, CollocationScheme, DirectCollocation, FinalTime,
    MultipleShooting, Pseudospectral, PseudospectralOptions, PseudospectralScheme, ShootingOptions,
    Transcription,
};
use mercury::{Result, Scalar, Sym};

/// Standard gravity [m/s²].
const G: f64 = 9.806_65;

/// `(ẋ, ẏ, v̇)` for state `(x, y, v)` and path angle `theta` from the
/// downward vertical.
fn dynamics<T: Scalar>(state: &[T], theta: T) -> Vec<T> {
    let v = state[2];
    vec![v * theta.sin(), -v * theta.cos(), theta.cos() * G]
}

/// Travel time along the cycloid from (0, 10) to (10, 5).
fn cycloid_time() -> f64 {
    let ratio = |phi: f64| (phi - phi.sin()) / (1.0 - phi.cos()) - 2.0;
    let (mut lo, mut hi) = (1e-3, 2.0 * PI - 1e-3);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if ratio(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let phi = 0.5 * (lo + hi);
    phi * (5.0 / (1.0 - phi.cos()) / G).sqrt()
}

#[derive(Clone, Copy, Debug)]
enum Method {
    Collocation,
    Shooting,
    Pseudospectral,
    Birkhoff,
}

impl Method {
    const ALL: [Self; 4] = [
        Self::Collocation,
        Self::Shooting,
        Self::Pseudospectral,
        Self::Birkhoff,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Collocation => "Collocation (Hermite-Simpson)",
            Self::Shooting => "Multiple shooting (CVODES)",
            Self::Pseudospectral => "Pseudospectral (LGL)",
            Self::Birkhoff => "Birkhoff (LGL)",
        }
    }
}

struct Run {
    time: f64,
    n_variables: usize,
    n_constraints: usize,
    iterations: Option<usize>,
    millis: f64,
}

/// Boundary conditions, guesses and bounds shared by every method.
fn constrain(opti: &mut Opti, tr: &Transcription) -> Result<()> {
    tr.set_initial_state(opti, &[0.0, 10.0, 0.0])?;
    tr.set_final_state_component(opti, 0, 10.0)?;
    tr.set_final_state_component(opti, 1, 5.0)?;
    tr.guess_state(opti, 0, 0.0, 10.0)?;
    tr.guess_state(opti, 1, 10.0, 5.0)?;
    tr.guess_state(opti, 2, 0.0, 10.0)?;
    tr.guess_control(opti, 0, PI / 4.0)?;
    opti.subject_to_lower(&tr.state_trajectory(2)?, 0.0)?;
    opti.subject_to_bounds(&tr.control_trajectory(0)?, 0.0, PI)
}

/// Solves on `n` nodes (intervals for multiple shooting).
fn run(method: Method, n: usize) -> Result<Run> {
    let mut opti = Opti::new();
    let time = opti.variable(Var::new(2.0).bounds(0.1, 10.0))?;
    let free = FinalTime::Free(time);
    let f = |s: &[Sym], u: &[Sym], _t: Sym| dynamics(s, u[0]);
    let spectral = PseudospectralOptions {
        scheme: PseudospectralScheme::Lgl,
        n_nodes: n,
    };
    // After the dynamics, only the shared grid and variables are needed.
    let base: Transcription = match method {
        Method::Collocation => {
            let options = CollocationOptions {
                scheme: CollocationScheme::HermiteSimpson,
                n_nodes: n,
            };
            let mut dc = DirectCollocation::new(&mut opti, 3, 1, 0.0, free, &options)?;
            dc.add_dynamics(&mut opti, f)?;
            (*dc).clone()
        }
        Method::Shooting => {
            let options = ShootingOptions {
                n_intervals: n,
                ..ShootingOptions::default()
            };
            let mut ms = MultipleShooting::new(&mut opti, 3, 1, 0.0, free, &options)?;
            ms.add_dynamics(&mut opti, f)?;
            (*ms).clone()
        }
        Method::Pseudospectral => {
            let mut ps = Pseudospectral::new(&mut opti, 3, 1, 0.0, free, &spectral)?;
            ps.add_dynamics(&mut opti, f)?;
            (*ps).clone()
        }
        Method::Birkhoff => {
            let mut bk = Birkhoff::new(&mut opti, 3, 1, 0.0, free, &spectral)?;
            bk.add_dynamics(&mut opti, f)?;
            (*bk).clone()
        }
    };
    constrain(&mut opti, &base)?;
    opti.minimize(time);
    let start = Instant::now();
    let sol = opti.solve(&SolveOptions::default())?;
    let millis = start.elapsed().as_secs_f64() * 1e3;
    Ok(Run {
        time: sol.value(time)?,
        n_variables: opti.n_variables(),
        n_constraints: opti.n_constraints(),
        iterations: sol.iterations(),
        millis,
    })
}

fn iterations(run: &Run) -> String {
    run.iterations
        .map_or_else(|| "-".to_owned(), |i| i.to_string())
}

fn main() -> Result<()> {
    let exact = cycloid_time();
    println!("Brachistochrone, cycloid time {exact:.6} s\n");
    println!(
        "{:<30} {:>4} {:>9} {:>10} {:>5} {:>6} {:>6} {:>9}",
        "method", "N", "T* [s]", "|T* - T|", "iter", "vars", "cons", "solve ms"
    );
    for (method, n) in Method::ALL.into_iter().zip([31, 20, 31, 31]) {
        let r = run(method, n)?;
        println!(
            "{:<30} {n:>4} {:>9.6} {:>10.2e} {:>5} {:>6} {:>6} {:>9.1}",
            method.label(),
            r.time,
            (r.time - exact).abs(),
            iterations(&r),
            r.n_variables,
            r.n_constraints,
            r.millis
        );
    }
    println!("\nConvergence (N is nodes, or intervals for multiple shooting)");
    for method in Method::ALL {
        println!("\n{}", method.label());
        println!(
            "{:>4} {:>9} {:>10} {:>8} {:>5} {:>9}",
            "N", "T* [s]", "|T* - T|", "drop", "iter", "solve ms"
        );
        let mut previous: Option<f64> = None;
        for n in [5, 7, 9, 11, 15, 21] {
            let r = run(method, n)?;
            let error = (r.time - exact).abs();
            let drop = previous.map_or_else(|| "-".to_owned(), |p| format!("{:.1}x", p / error));
            println!(
                "{n:>4} {:>9.6} {:>10.2e} {drop:>8} {:>5} {:>9.1}",
                r.time,
                error,
                iterations(&r),
                r.millis
            );
            previous = Some(error);
        }
    }
    Ok(())
}
