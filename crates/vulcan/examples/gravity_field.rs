//! Gravity over the globe from the three models: a point mass, `J₂`–`J₄`
//! in closed form and EGM2008 to degree 70, with the size of what each
//! leaves out, and the cost of truncating the full field.

use atlas::linalg::Vector3;
use vulcan::earth::WGS84;
use vulcan::geodetic::{Lla, ecef_from_lla};
use vulcan::gravity::{SphericalHarmonics, Zonal, point_mass_acceleration_mps2};

fn main() {
    let egm2008 = SphericalHarmonics::EGM2008;
    println!(
        "{:>7} {:>7} {:>8} {:>11} {:>14} {:>14}",
        "lat °", "lon °", "alt km", "|g| m/s²", "J2–J4 err mGal", "point err mGal"
    );
    for (lat_deg, lon_deg, alt_m) in [
        (0.0, 0.0, 0.0),
        (0.0, 90.0, 0.0),
        (45.0, -100.0, 0.0),
        (-33.9, 18.4, 0.0),
        (89.0, 0.0, 0.0),
        (90.0, 0.0, 0.0),
        (28.5, -80.6, 400e3),
        (0.0, 75.0, 35_786e3),
    ] {
        let place = Lla {
            lat_rad: f64::to_radians(lat_deg),
            lon_rad: f64::to_radians(lon_deg),
            alt_m,
        };
        let r_ecef_m = ecef_from_lla(&place, &WGS84);
        let full = egm2008.acceleration_mps2(&r_ecef_m);
        let zonal = Zonal::EGM2008.acceleration_mps2(&r_ecef_m);
        let point = point_mass_acceleration_mps2(&r_ecef_m, egm2008.gm_m3ps2());
        // 1 mGal = 1e-5 m/s².
        println!(
            "{lat_deg:>7.1} {lon_deg:>7.1} {:>8.0} {:>11.6} {:>14.2} {:>14.2}",
            alt_m / 1e3,
            full.norm(),
            (zonal - full).norm() * 1e5,
            (point - full).norm() * 1e5,
        );
    }

    // How far a truncation is from degree 70 at the surface.
    let r_ecef_m = ecef_from_lla(
        &Lla {
            lat_rad: 45.0_f64.to_radians(),
            lon_rad: (-100.0_f64).to_radians(),
            alt_m: 0.0,
        },
        &WGS84,
    );
    let full: Vector3<f64> = egm2008.acceleration_mps2(&r_ecef_m);
    println!();
    println!("{:>7} {:>16}", "degree", "error mGal");
    for degree in [2, 4, 8, 16, 32, 70] {
        let g = egm2008.truncated(degree).acceleration_mps2(&r_ecef_m);
        println!("{degree:>7} {:>16.3}", (g - full).norm() * 1e5);
    }
}
