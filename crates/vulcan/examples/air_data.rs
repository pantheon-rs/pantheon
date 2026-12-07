//! Air data for an aircraft climbing through a crosswind: the wind is
//! taken out of the ground velocity, the result rotated into body axes,
//! and the flight condition computed from the standard atmosphere.

use atlas::linalg::Vector3;
use atlas::rotation::rotation_matrix_from_euler_angles;
use vulcan::air_data::{air_data, air_velocity_mps};
use vulcan::angle::{deg_to_rad, rad_to_deg};
use vulcan::atmosphere::ussa1976;

fn main() {
    // Flying north at 220 m/s and climbing at 10 m/s (NED, so -10 down),
    // with a 15 m/s wind blowing toward the east.
    let v_ground_ned_mps = Vector3::new(220.0, 0.0, -10.0);
    let v_wind_ned_mps = Vector3::new(0.0, 15.0, 0.0);
    let v_air_ned_mps = air_velocity_mps(&v_ground_ned_mps, &v_wind_ned_mps);

    // Heading north with wings level, pitched up 5°. The Euler-angle
    // rotation maps body to NED; its transpose maps NED to body.
    let dcm_ned_from_body = rotation_matrix_from_euler_angles(0.0, deg_to_rad(5.0), 0.0);
    let dcm_body_from_ned = dcm_ned_from_body.transpose();
    let v_air_body_mps = dcm_body_from_ned * v_air_ned_mps;

    println!(
        "{:>8} {:>9} {:>7} {:>9} {:>7} {:>7}",
        "alt km", "q Pa", "Mach", "Re/1e6", "α °", "β °"
    );
    for z_km in [0.0, 3.0, 6.0, 9.0, 12.0] {
        let atmosphere = ussa1976::state(z_km * 1000.0);
        // A 4 m mean aerodynamic chord.
        let data = air_data(&atmosphere, &v_air_body_mps, 4.0);
        println!(
            "{z_km:>8.0} {:>9.0} {:>7.3} {:>9.1} {:>7.3} {:>7.3}",
            data.dynamic_pressure_pa,
            data.mach,
            data.reynolds / 1e6,
            rad_to_deg(data.alpha_rad),
            rad_to_deg(data.beta_rad),
        );
    }
}
