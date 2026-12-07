//! A profile of the U.S. Standard Atmosphere 1976 from sea level to
//! 1000 km beside the exponential model, and the error of the exponential
//! model's density against the standard.

use vulcan::atmosphere::{exponential, ussa1976};

fn main() {
    println!(
        "{:>8} {:>9} {:>12} {:>12} {:>9} {:>11} {:>10}",
        "alt km", "T K", "P Pa", "rho kg/m3", "a m/s", "mu uPa s", "exp/std"
    );
    let altitudes_km = [
        0.0, 5.0, 11.0, 20.0, 32.0, 47.0, 51.0, 71.0, 86.0, 100.0, 120.0, 200.0, 500.0, 1000.0,
    ];
    let mut previous_density = f64::INFINITY;
    for z_km in altitudes_km {
        let z_m = z_km * 1000.0;
        let s = ussa1976::state(z_m);
        let ratio = exponential::STANDARD.density_kgpm3(z_m) / s.density_kgpm3;
        println!(
            "{z_km:>8.0} {:>9.3} {:>12.5e} {:>12.5e} {:>9.2} {:>11.3} {:>10.3}",
            s.temperature_k,
            s.pressure_pa,
            s.density_kgpm3,
            s.speed_of_sound_mps,
            s.dynamic_viscosity_pas * 1e6,
            ratio,
        );
        assert!(
            s.density_kgpm3 < previous_density,
            "density falls with altitude"
        );
        previous_density = s.density_kgpm3;
    }
}
