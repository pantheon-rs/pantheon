//! A ground station tracks a satellite at 550 km: look angles and their
//! rates, the point under the satellite, whether the Earth blocks the view
//! to a second satellite, where a sensor boresight meets the ground, and
//! whether a target sits in its field of view.

use atlas::linalg::Vector3;
use vulcan::earth::WGS84;
use vulcan::geodetic::{Lla, ecef_from_lla};
use vulcan::line_of_sight::{
    earth_clearance, ground_track_point, horizon_arc_m, horizon_range_m, los_angles_rad,
    los_rates_radps, off_axis_angle_rad, point_in_cone, ray_ellipsoid_crossing,
};
use vulcan::local_frames::dcm_ned_from_ecef;

fn main() {
    let deg = f64::to_radians;
    let station = Lla {
        lat_rad: deg(64.86),
        lon_rad: deg(-147.85),
        alt_m: 200.0,
    };
    let r_station = ecef_from_lla(&station, &WGS84);
    let c_ned_from_ecef = dcm_ned_from_ecef(station.lat_rad, station.lon_rad);

    // A satellite at 550 km, 6° north and 3° east of the station, moving
    // north at 7.6 km/s (ECEF velocity of a polar orbit, Earth rate aside).
    let sat = Lla {
        lat_rad: station.lat_rad + deg(6.0),
        lon_rad: station.lon_rad + deg(3.0),
        alt_m: 550e3,
    };
    let r_sat = ecef_from_lla(&sat, &WGS84);
    let north_ecef =
        dcm_ned_from_ecef(sat.lat_rad, sat.lon_rad).transpose() * Vector3::new(1.0, 0.0, 0.0);
    let v_sat = north_ecef * 7.6e3;

    let r_rel_ned = c_ned_from_ecef * (r_sat - r_station);
    let v_rel_ned = c_ned_from_ecef * v_sat;
    let (az, el) = los_angles_rad(&r_rel_ned);
    let (az_rate, el_rate) = los_rates_radps(&r_rel_ned, &v_rel_ned);
    println!("Station to satellite");
    println!("  range         {:>10.3} km", r_rel_ned.norm() / 1e3);
    println!(
        "  azimuth       {:>10.4}°   rate {:>8.4}°/s",
        az.to_degrees(),
        az_rate.to_degrees()
    );
    println!(
        "  elevation     {:>10.4}°   rate {:>8.4}°/s",
        el.to_degrees(),
        el_rate.to_degrees()
    );
    let under = ground_track_point(&r_sat, &WGS84);
    println!(
        "  ground track  {:>10.4}° {:>10.4}°",
        under.lat_rad.to_degrees(),
        under.lon_rad.to_degrees()
    );

    // The horizon from 550 km, and a second satellite at 550 km further
    // south along the meridian.
    let r = WGS84.mean_radius_m();
    println!("Horizon from 550 km");
    println!(
        "  range {:>8.1} km, arc {:>8.1} km",
        horizon_range_m(550e3, r) / 1e3,
        horizon_arc_m(550e3, r) / 1e3
    );
    for dlat in [20.0, 40.0, 60.0] {
        let other = ecef_from_lla(
            &Lla {
                lat_rad: sat.lat_rad - deg(dlat),
                ..sat
            },
            &WGS84,
        );
        let clearance = earth_clearance(&r_sat, &other, &WGS84);
        println!(
            "  satellite {dlat:>4.0}° south: clearance {:>9.5} ({})",
            clearance,
            if clearance >= 0.0 {
                "in view"
            } else {
                "blocked"
            }
        );
    }

    // The satellite's sensor looks a little nadir-ward of the station.
    let nadir = -r_sat.normalize();
    let to_station = (r_station - r_sat).normalize();
    let boresight = (to_station + nadir * 0.1).normalize();
    let hit = ray_ellipsoid_crossing(&r_sat, &boresight, &WGS84);
    if let Some(t) = hit.first_m() {
        let on_ground = ground_track_point(&(r_sat + boresight * t), &WGS84);
        println!(
            "Boresight meets the ground {:.1} km out, at {:.4}° {:.4}°",
            t / 1e3,
            on_ground.lat_rad.to_degrees(),
            on_ground.lon_rad.to_degrees()
        );
    }
    let off_axis = off_axis_angle_rad(&r_station, &r_sat, &boresight);
    let seen = point_in_cone(&r_station, &r_sat, &boresight, deg(10.0)) > 0.5;
    println!(
        "Station {:.2}° off the boresight: {} a 10° half-angle field of view",
        off_axis.to_degrees(),
        if seen { "inside" } else { "outside" }
    );
}
