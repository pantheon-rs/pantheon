//! A satellite's road from a parking orbit to geostationary: the
//! quantities of each orbit, a Hohmann transfer with the plane change
//! made at apogee, the transfer orbit sampled in time through Kepler's
//! equation, and the final orbit seen in classical and equinoctial
//! elements.

use atlas::linalg::Vector3;
use vulcan::earth::WGS84;
use vulcan::orbital::InertialState;
use vulcan::orbital::anomaly::mean_to_true;
use vulcan::orbital::elements::OrbitalElements;
use vulcan::orbital::equinoctial::ModifiedEquinoctial;
use vulcan::orbital::quantities::{circular_speed_mps, period_s, vis_viva_speed_mps};
use vulcan::orbital::transfer::{
    combined_maneuver_delta_v_mps, hohmann_delta_v_mps, hohmann_transfer_time_s,
};

fn main() {
    let gm = WGS84.gm_m3ps2;
    let parking_m = WGS84.a_m + 300e3;
    let geo_m = 42_164e3;
    let incl = 28.5_f64.to_radians();

    for (name, r) in [("parking", parking_m), ("GEO", geo_m)] {
        println!(
            "{name:>8}: r {:>8.0} km, period {:>7.1} min, speed {:.3} km/s",
            r / 1e3,
            period_s(r, gm) / 60.0,
            circular_speed_mps(r, gm) / 1e3
        );
    }

    // Coplanar Hohmann, then the 28.5° plane change made at apogee,
    // where the speed is lowest, together with circularization.
    let [dv1, dv2] = hohmann_delta_v_mps(parking_m, geo_m, gm);
    let a_transfer = f64::midpoint(parking_m, geo_m);
    let apogee_speed = vis_viva_speed_mps(geo_m, a_transfer, gm);
    let dv2_with_plane =
        combined_maneuver_delta_v_mps(apogee_speed, circular_speed_mps(geo_m, gm), incl);
    println!(
        "\nHohmann: {:.1} + {:.1} m/s coplanar; with the plane change at apogee {:.1} + {:.1} = {:.1} m/s, {:.2} h",
        dv1,
        dv2,
        dv1,
        dv2_with_plane,
        dv1 + dv2_with_plane,
        hohmann_transfer_time_s(parking_m, geo_m, gm) / 3600.0
    );

    // The transfer orbit hour by hour: equal steps of mean anomaly.
    let e = (geo_m - parking_m) / (geo_m + parking_m);
    let n = 2.0 * core::f64::consts::PI / period_s(a_transfer, gm);
    println!("\n{:>6} {:>10} {:>11}", "t h", "ν deg", "r km");
    let transfer_time = hohmann_transfer_time_s(parking_m, geo_m, gm);
    for hour in 0..=5 {
        let t = (f64::from(hour) * 3600.0).min(transfer_time);
        let nu = mean_to_true(n * t, e);
        let r = a_transfer * (1.0 - e * e) / (1.0 + e * nu.cos());
        println!(
            "{:>6.2} {:>10.2} {:>11.0}",
            t / 3600.0,
            nu.to_degrees(),
            r / 1e3
        );
    }

    // On station: circular and equatorial, where the classical angles
    // collapse to the true longitude and the equinoctial set stays plain.
    let speed = circular_speed_mps(geo_m, gm);
    let angle = 75_f64.to_radians();
    let station = InertialState {
        r_m: Vector3::new(angle.cos(), angle.sin(), 0.0) * geo_m,
        v_mps: Vector3::new(-angle.sin(), angle.cos(), 0.0) * speed,
    };
    let oe = OrbitalElements::from_state(&station, gm);
    let mee = ModifiedEquinoctial::from_state(&station, gm);
    println!(
        "\nGEO classical: a {:.0} km, e {:.1e}, i {:.1e}°, Ω {:.0}°, ω {:.0}°, ν {:.2}°",
        oe.semi_major_axis_m / 1e3,
        oe.eccentricity,
        oe.inclination_rad.to_degrees(),
        oe.raan_rad.to_degrees(),
        oe.arg_periapsis_rad.to_degrees(),
        oe.true_anomaly_rad.to_degrees()
    );
    println!(
        "GEO equinoctial: p {:.0} km, f {:.1e}, g {:.1e}, h {:.1e}, k {:.1e}, L {:.2}°",
        mee.semi_latus_rectum_m / 1e3,
        mee.f,
        mee.g,
        mee.h,
        mee.k,
        mee.true_longitude_rad.to_degrees()
    );
}
