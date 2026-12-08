//! Distances, bearings and destinations: the great circle on a sphere
//! against Karney's geodesic on WGS 84, from Heathrow to JFK, a waypoint
//! 500 nmi out of Kennedy Space Center, and Wellington to Salamanca,
//! nearly antipodal, where Vincenty's method fails to converge.

use vulcan::earth::WGS84;
use vulcan::geodesic::{
    geodesic_direct, geodesic_inverse, great_circle_destination, great_circle_distance_m,
    great_circle_final_bearing_rad, great_circle_initial_bearing_rad,
};

fn main() {
    let r = WGS84.mean_radius_m();
    let deg = f64::to_radians;

    // Heathrow to JFK.
    let (lhr_lat, lhr_lon) = (deg(51.4700), deg(-0.4543));
    let (jfk_lat, jfk_lon) = (deg(40.6413), deg(-73.7781));
    let sphere_m = great_circle_distance_m(lhr_lat, lhr_lon, jfk_lat, jfk_lon, r);
    let inv = geodesic_inverse(lhr_lat, lhr_lon, jfk_lat, jfk_lon, &WGS84);
    println!("LHR to JFK");
    println!("  great circle  {:>12.3} km", sphere_m / 1e3);
    println!("  geodesic      {:>12.3} km", inv.distance_m / 1e3);
    println!(
        "  difference    {:>12.3} %",
        100.0 * (sphere_m - inv.distance_m) / inv.distance_m
    );
    println!(
        "  initial bearing {:>8.3}° sphere, {:>8.3}° ellipsoid",
        great_circle_initial_bearing_rad(lhr_lat, lhr_lon, jfk_lat, jfk_lon).to_degrees(),
        inv.azimuth1_rad.to_degrees().rem_euclid(360.0)
    );
    println!(
        "  final bearing   {:>8.3}° sphere, {:>8.3}° ellipsoid",
        great_circle_final_bearing_rad(lhr_lat, lhr_lon, jfk_lat, jfk_lon).to_degrees(),
        inv.azimuth2_rad.to_degrees().rem_euclid(360.0)
    );

    // 500 nmi north-east of Kennedy Space Center.
    let (ksc_lat, ksc_lon) = (deg(28.5729), deg(-80.6490));
    let distance_m = 500.0 * 1852.0;
    let (s_lat, s_lon) = great_circle_destination(ksc_lat, ksc_lon, deg(45.0), distance_m, r);
    let d = geodesic_direct(ksc_lat, ksc_lon, deg(45.0), distance_m, &WGS84);
    println!("KSC, 500 nmi on 045°");
    println!(
        "  great circle  {:>10.5}° {:>10.5}°",
        s_lat.to_degrees(),
        s_lon.to_degrees()
    );
    println!(
        "  geodesic      {:>10.5}° {:>10.5}°, arriving on {:.3}°",
        d.lat2_rad.to_degrees(),
        d.lon2_rad.to_degrees(),
        d.azimuth2_rad.to_degrees()
    );
    let back = geodesic_inverse(ksc_lat, ksc_lon, d.lat2_rad, d.lon2_rad, &WGS84);
    assert!((back.distance_m - distance_m).abs() < 1e-6);

    // Wellington to Salamanca, nearly antipodal (GeographicLib's GeodSolve76).
    let inv = geodesic_inverse(
        deg(-(41.0 + 19.0 / 60.0)),
        deg(174.0 + 49.0 / 60.0),
        deg(40.0 + 58.0 / 60.0),
        deg(-5.5),
        &WGS84,
    );
    println!("Wellington to Salamanca");
    println!(
        "  geodesic      {:>12.6} km on {:.6}°",
        inv.distance_m / 1e3,
        inv.azimuth1_rad.to_degrees()
    );
    assert!((inv.distance_m - 19_960_543.857_179).abs() < 1e-6);
}
