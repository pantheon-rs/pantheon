//! Look angles from a ground station to a satellite: the satellite's
//! position in the station's east-north-up frame gives azimuth,
//! elevation and range; the satellite's own geodetic position gives its
//! ground track point.

use vulcan::earth::WGS84;
use vulcan::geodetic::{Lla, ecef_from_lla, lla_from_ecef};
use vulcan::local_frames::enu_from_ecef_m;

fn main() {
    // A station near Fairbanks, Alaska, 200 m above the ellipsoid.
    let station = Lla {
        lat_rad: 64.86_f64.to_radians(),
        lon_rad: (-147.85_f64).to_radians(),
        alt_m: 200.0,
    };
    println!(
        "{:>9} {:>9} {:>9} {:>10} {:>9} {:>9}",
        "sat lat", "sat lon", "az °", "el °", "range km", "alt km"
    );
    // A polar pass at 550 km, 3° of longitude east of the station.
    for lat_deg in [50.0, 58.0, 64.0, 70.0, 78.0] {
        let satellite = Lla {
            lat_rad: f64::to_radians(lat_deg),
            lon_rad: station.lon_rad + 3.0_f64.to_radians(),
            alt_m: 550e3,
        };
        let r_sat_ecef_m = ecef_from_lla(&satellite, &WGS84);
        let enu = enu_from_ecef_m(&r_sat_ecef_m, &station, &WGS84);
        let azimuth_deg = enu.x.atan2(enu.y).to_degrees().rem_euclid(360.0);
        let elevation_deg = enu.z.atan2(enu.x.hypot(enu.y)).to_degrees();
        let back = lla_from_ecef(&r_sat_ecef_m, &WGS84);
        assert!((back.alt_m - 550e3).abs() < 1e-6, "lla round trip");
        println!(
            "{lat_deg:>9.1} {:>9.2} {azimuth_deg:>9.1} {elevation_deg:>10.2} {:>9.1} {:>9.3}",
            back.lon_rad.to_degrees(),
            enu.norm() / 1e3,
            back.alt_m / 1e3,
        );
    }
}
