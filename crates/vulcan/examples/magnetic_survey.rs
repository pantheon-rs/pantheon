//! The geomagnetic field at a few places and heights: WMM2025, IGRF-14
//! and their centered dipole side by side, and how the declination at one
//! site drifts over a century of IGRF.

use vulcan::calendar::Date;
use vulcan::earth::WGS84;
use vulcan::geodetic::Lla;
use vulcan::magnetic::{FieldElements, IGRF14, WMM2025};

fn main() {
    let year = Date::new(2026, 12, 8)
        .expect("a valid date")
        .decimal_year(0.5);
    let wmm = WMM2025.coefficients_at(year).expect("inside WMM2025");
    let igrf = IGRF14.coefficients_at(year).expect("inside IGRF-14");
    let dipole = wmm.dipole();

    println!("decimal year {year:.4}");
    println!(
        "{:<14} {:>7} {:>9} {:>9} {:>9} {:>10} {:>10}",
        "site", "alt km", "F nT", "D deg", "I deg", "IGRF-WMM", "dipole F"
    );
    let sites = [
        ("Boulder", 40.015, -105.27),
        ("London", 51.5, -0.13),
        ("Cape Town", -33.92, 18.42),
        ("Singapore", 1.35, 103.82),
        ("South Atlantic", -26.0, -45.0),
    ];
    for (name, lat_deg, lon_deg) in sites {
        for alt_km in [0.0, 550.0] {
            let site = Lla {
                lat_rad: f64::to_radians(lat_deg),
                lon_rad: f64::to_radians(lon_deg),
                alt_m: alt_km * 1e3,
            };
            let b = wmm.field_ned_t(&site, &WGS84);
            let elements = FieldElements::from_ned(&b);
            let gap = (igrf.field_ned_t(&site, &WGS84) - b).norm();
            let dipole_f = dipole.field_ned_t(&site, &WGS84).norm();
            println!(
                "{name:<14} {alt_km:>7.0} {:>9.0} {:>9.2} {:>9.2} {:>10.1} {:>10.0}",
                elements.total_t * 1e9,
                elements.declination_rad.to_degrees(),
                elements.inclination_rad.to_degrees(),
                gap * 1e9,
                dipole_f * 1e9
            );
        }
    }

    println!("\ndeclination at London by IGRF-14");
    let london = Lla {
        lat_rad: f64::to_radians(51.5),
        lon_rad: f64::to_radians(-0.13),
        alt_m: 0.0,
    };
    for year in (1900..=2025).step_by(25) {
        let field = IGRF14
            .coefficients_at(f64::from(year))
            .expect("inside IGRF-14");
        let d = FieldElements::from_ned(&field.field_ned_t(&london, &WGS84)).declination_rad;
        println!("{year}  {:>7.2} deg", d.to_degrees());
    }
}
