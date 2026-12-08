//! A ground station at Cape Canaveral carried into the GCRS over two days
//! from 2024-01-01 00:00 UTC, with the IERS final Earth orientation
//! parameters for those days. Every six hours the station is placed by
//! the IAU 2006/2000A chain, and each lower fidelity's distance from that
//! position is printed.

use atlas::linalg::Vector3;
use vulcan::calendar::Date;
use vulcan::earth::WGS84;
use vulcan::earth_orientation::{
    EarthOrientation, EarthOrientationParameters, EopTable, OrientationClock,
};
use vulcan::epoch::{Epoch, UtcTime};
use vulcan::geodetic::{Lla, ecef_from_lla};

/// Radians per arcsecond.
const RAD_PER_ARCSEC: f64 = std::f64::consts::PI / 648_000.0;

/// One day of IERS Bulletin B, as `finals2000A` lists it: `x_p` and `y_p`
/// in arcseconds, `UT1 − UTC` in s, `dX` and `dY` in milliarcseconds.
fn bulletin_b(
    x_p: f64,
    y_p: f64,
    ut1_minus_utc_s: f64,
    dx: f64,
    dy: f64,
) -> EarthOrientationParameters {
    EarthOrientationParameters {
        ut1_minus_utc_s,
        x_p_rad: x_p * RAD_PER_ARCSEC,
        y_p_rad: y_p * RAD_PER_ARCSEC,
        dx_rad: dx * 1e-3 * RAD_PER_ARCSEC,
        dy_rad: dy * 1e-3 * RAD_PER_ARCSEC,
    }
}

fn main() {
    // finals2000A, MJD 60310 to 60312 (2024-01-01 to 01-03).
    let rows = [
        bulletin_b(0.136_894, 0.202_185, 0.008_757_2, 0.283, -0.183),
        bulletin_b(0.134_917, 0.202_555, 0.008_475_7, 0.353, -0.139),
        bulletin_b(0.133_109, 0.203_087, 0.008_115_7, 0.396, -0.091),
    ];
    let table = EopTable {
        first_mjd: 60_310,
        rows: &rows,
    };

    let station = Lla {
        lat_rad: 28.4889_f64.to_radians(),
        lon_rad: (-80.5778_f64).to_radians(),
        alt_m: 3.0,
    };
    let r_itrs_m = ecef_from_lla(&station, &WGS84);

    let date = Date::new(2024, 1, 1).expect("a valid date");
    let start = Epoch::from_utc(UtcTime::new(date, 0, 0, 0, 0)).expect("covered by the table");

    println!(
        "{:>6} {:>13} {:>13} {:>13} {:>12} {:>10} {:>10}",
        "hours", "x GCRS m", "y GCRS m", "z GCRS m", "constant m", "GMST m", "2000B mm"
    );
    for hours in (0..=42).step_by(6) {
        let secs = f64::from(hours) * 3_600.0;
        // The parameters at each instant; the clock holds them fixed, so
        // it is started anew at every row rather than run for two days.
        let mjd_utc = 60_310.0 + secs / 86_400.0;
        let eop = table.at(mjd_utc).expect("inside the table");
        let clock = OrientationClock::new(start, &eop).expect("covered by the table");
        let r_gcrs = |model| -> Vector3<f64> {
            clock.dcm_itrs_from_gcrs(model, secs).transpose() * r_itrs_m
        };
        let reference = r_gcrs(EarthOrientation::Iau2006A);
        let off = |model| (r_gcrs(model) - reference).norm();
        println!(
            "{:>6} {:>13.3} {:>13.3} {:>13.3} {:>12.1} {:>10.1} {:>10.3}",
            hours,
            reference.x,
            reference.y,
            reference.z,
            off(EarthOrientation::ConstantRate),
            off(EarthOrientation::Gmst82),
            off(EarthOrientation::Iau2000B) * 1e3,
        );
    }
}
