//! A small spacecraft's mass budget: a bus, two propellant tanks and two
//! solar panels joined into one body, then the CG and inertia as the
//! tanks drain, and the principal axes of the result.

use atlas::linalg::Vector3;
use vulcan::mass::{MassProperties, aggregate};

/// A spherical tank of propellant (a solid sphere of liquid, for this
/// sketch) at `cg_m`.
fn tank(propellant_kg: f64, cg_m: Vector3<f64>) -> MassProperties<f64> {
    MassProperties::solid_sphere(propellant_kg, 0.35, cg_m)
}

fn main() {
    // Body axes: x forward, z down through the launch adapter.
    let bus = MassProperties::solid_box(420.0, [1.2, 1.0, 1.4], Vector3::new(0.0, 0.0, 0.0));
    let panel =
        |y_m: f64| MassProperties::solid_box(18.0, [0.9, 2.4, 0.03], Vector3::new(0.0, y_m, -0.3));
    let dry = aggregate(&[bus, panel(1.75), panel(-1.75)]);
    dry.check_physical().expect("a physical dry body");

    println!(
        "{:>10} {:>9} {:>9} {:>9} {:>9}",
        "fill %", "mass kg", "cg z m", "Ixx", "Izz"
    );
    for fill in [1.0_f64, 0.75, 0.5, 0.25, 0.0] {
        // The forward tank drains first.
        let forward = tank(
            90.0 * (2.0 * fill - 1.0).max(0.0),
            Vector3::new(0.35, 0.0, 0.2),
        );
        let aft = tank(90.0 * (2.0 * fill).min(1.0), Vector3::new(-0.35, 0.0, 0.2));
        let wet = dry + forward + aft;
        println!(
            "{:>10.0} {:>9.1} {:>9.4} {:>9.2} {:>9.2}",
            fill * 100.0,
            wet.mass_kg,
            wet.cg_m.z,
            wet.inertia_kgm2[(0, 0)],
            wet.inertia_kgm2[(2, 2)],
        );
    }

    // With the forward tank empty the products of inertia tilt the axes.
    let half = dry + tank(90.0, Vector3::new(-0.35, 0.0, 0.2));
    let principal = half.principal_axes().expect("a symmetric tensor");
    println!();
    println!(
        "principal moments, kg m²: {:.2?}",
        principal.values.as_slice()
    );
    // The tank sits aft and below: the axes near x and z turn about y.
    let largest = principal.vectors.column(2);
    let tilt_deg = largest.z.atan2(largest.x).to_degrees();
    println!(
        "largest-moment axis, in body axes: {:.4?}",
        largest.as_slice()
    );
    println!("it is turned {tilt_deg:.2}° about y from x");
}
