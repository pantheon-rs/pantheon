//! Error against node count for pseudospectral and direct collocation on
//! the same smooth problem: x' = -x + u from x(0) = 1 with least effort,
//! whose solution is u = 0, x(1) = e⁻¹. The pseudospectral error falls
//! exponentially; collocation's falls like a fixed power of the node count.

use mercury::opti::{Opti, SolveOptions};
use mercury::transcription::{
    CollocationOptions, CollocationScheme, DirectCollocation, FinalTime, Pseudospectral,
    PseudospectralOptions, PseudospectralScheme,
};
use mercury::{Result, Sym};

fn decay(x: &[Sym], u: &[Sym], _t: Sym) -> Vec<Sym> {
    vec![-x[0] + u[0]]
}

fn tight() -> SolveOptions {
    SolveOptions {
        tol: 1e-14,
        ..SolveOptions::default()
    }
}

/// `|x(1) - e⁻¹|` by pseudospectral transcription.
fn spectral_error(scheme: PseudospectralScheme, n_nodes: usize) -> Result<f64> {
    let mut opti = Opti::new();
    let options = PseudospectralOptions { scheme, n_nodes };
    let mut ps = Pseudospectral::new(&mut opti, 1, 1, 0.0, FinalTime::Fixed(1.0), &options)?;
    ps.add_dynamics(&mut opti, decay)?;
    ps.set_initial_state(&mut opti, &[1.0])?;
    opti.minimize(ps.integrate(|_x, u, _t| u[0] * u[0])?);
    let sol = opti.solve(&tight())?;
    Ok((sol.value(ps.state(n_nodes - 1)?[0])? - (-1.0_f64).exp()).abs())
}

/// `|x(1) - e⁻¹|` by direct collocation.
fn collocation_error(scheme: CollocationScheme, n_nodes: usize) -> Result<f64> {
    let mut opti = Opti::new();
    let options = CollocationOptions { scheme, n_nodes };
    let mut dc = DirectCollocation::new(&mut opti, 1, 1, 0.0, FinalTime::Fixed(1.0), &options)?;
    dc.add_dynamics(&mut opti, decay)?;
    dc.set_initial_state(&mut opti, &[1.0])?;
    opti.minimize(dc.integrate(|_x, u, _t| u[0] * u[0])?);
    let sol = opti.solve(&tight())?;
    Ok((sol.value(dc.state(n_nodes - 1)?[0])? - (-1.0_f64).exp()).abs())
}

fn main() -> Result<()> {
    println!(
        "{:>3} {:>10} {:>10} {:>10} {:>10}",
        "N", "LGL", "CGL", "Hermite-S", "trapezoid"
    );
    for n in (3..=21).step_by(2) {
        println!(
            "{n:>3} {:>10.2e} {:>10.2e} {:>10.2e} {:>10.2e}",
            spectral_error(PseudospectralScheme::Lgl, n)?,
            spectral_error(PseudospectralScheme::Cgl, n)?,
            collocation_error(CollocationScheme::HermiteSimpson, n)?,
            collocation_error(CollocationScheme::Trapezoidal, n)?,
        );
    }
    Ok(())
}
