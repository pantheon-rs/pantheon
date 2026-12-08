//! One model function, written once over `T: Float`, evaluated as `f64` and
//! traced into a CasADi graph that mercury differentiates.

use mercury::{Float, Function};
use vulcan::atmosphere::ussa1976;
use vulcan::constants::atmosphere::RHO0_KGPM3;
use vulcan::earth::WGS84;
use vulcan::units::{kelvin_to_celsius, m_to_ft};

/// Air density of the 1976 standard atmosphere. Generic, so the same code
/// runs on numbers and on symbols.
fn air_density<T: Float>(altitude_m: T) -> T {
    ussa1976::density_kgpm3(altitude_m)
}

fn main() -> mercury::Result<()> {
    println!("Numeric");
    let altitude_m = 10_000.0;
    let atmosphere = ussa1976::state(altitude_m);
    println!(
        "  density at 10 km         {:.5} kg/m3",
        air_density(altitude_m)
    );
    println!(
        "  temperature at 10 km     {:.3} K",
        atmosphere.temperature_k
    );
    println!(
        "  speed of sound at 10 km  {:.2} m/s",
        atmosphere.speed_of_sound_mps
    );
    // The 1976 standard's geometric-altitude table at 10 km.
    assert!((air_density(altitude_m) - 0.413_51).abs() < 5e-6);
    assert!((atmosphere.temperature_k - 223.252).abs() < 5e-4);
    assert!((atmosphere.speed_of_sound_mps - 299.53).abs() < 5e-3);

    println!("\nUnits and constants");
    println!("  10 km                    {:.1} ft", m_to_ft(altitude_m));
    println!(
        "  {:.3} K                {:.3} C",
        atmosphere.temperature_k,
        kelvin_to_celsius(atmosphere.temperature_k)
    );
    println!("  WGS 84 GM                {:.6e} m3/s2", WGS84.gm_m3ps2);
    println!("  WGS 84 a                 {:.1} m", WGS84.a_m);
    println!("  sea-level density        {RHO0_KGPM3} kg/m3");

    println!("\nSymbolic");
    let rho = Function::trace("rho", &[("h", 1)], &["rho"], |x| {
        vec![vec![air_density(x[0][0])]]
    })?;
    let drho_dh = rho.gradient(0, 0)?;
    let h = 5_000.0;
    let traced = rho.eval(&[&[h]])?[0][0];
    let slope = drho_dh.eval(&[&[h]])?[0][0];
    println!("  density at 5 km          {traced:.6} kg/m3");
    println!("  d(density)/dh at 5 km    {slope:.6e} kg/m4");

    // The traced graph returns what the f64 code does, and its exact
    // derivative matches a central difference of the f64 code.
    let step = 1e-2;
    let central = (air_density(h + step) - air_density(h - step)) / (2.0 * step);
    println!("  central difference       {central:.6e} kg/m4");
    assert!((traced - air_density(h)).abs() <= 1e-12 * traced.abs());
    assert!((slope - central).abs() <= 1e-9 * slope.abs());
    Ok(())
}
