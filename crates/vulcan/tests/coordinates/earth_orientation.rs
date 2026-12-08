//! Earth orientation against ERFA: the CIP series, the CIO and TIO
//! locators, the Earth rotation angle, the matrices, and the whole GCRS
//! to ITRS chain from a UTC epoch with Earth orientation parameters; the
//! EOP table's interpolation; and the chain traced through Mercury.

use atlas::linalg::Matrix3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::calendar::Date;
use vulcan::earth_orientation::{
    EarthOrientation, EarthOrientationParameters, EopError, EopTable, OrientationClock,
    cio_locator_rad, cip_xy_2000b_rad, cip_xy_2006a_rad, dcm_cirs_from_gcrs,
    dcm_ecliptic_from_gcrs, dcm_itrs_from_tirs, earth_rotation_angle_rad, tio_locator_rad,
};
use vulcan::epoch::{Epoch, TimeError, UtcTime};
use vulcan::julian_date::JulianDate;

use super::erfa_orientation::{C2IXYS, CHAIN, ECM06, ERA, POM00, SERIES};

/// One microarcsecond, in rad.
const UAS: f64 = 4.848_136_811_095_36e-12;

fn centuries(d1: f64, d2: f64) -> f64 {
    ((d1 - 2_451_545.0) + d2) / 36_525.0
}

fn matrix(rows: &[f64]) -> Matrix3<f64> {
    Matrix3::from_row_slice(rows)
}

#[test]
fn cip_series_match_erfa() {
    for &[d1, d2, x, y, s, sp, xb, yb] in SERIES {
        let t = centuries(d1, d2);
        let (gx, gy) = cip_xy_2006a_rad(t);
        assert!(
            (gx - x).abs() < 0.1 * UAS,
            "{d1} {d2}: X off {} µas",
            (gx - x) / UAS
        );
        assert!(
            (gy - y).abs() < 0.1 * UAS,
            "{d1} {d2}: Y off {} µas",
            (gy - y) / UAS
        );
        let gs = cio_locator_rad(t, x, y);
        assert!(
            (gs - s).abs() < 0.1 * UAS,
            "{d1} {d2}: s off {} µas",
            (gs - s) / UAS
        );
        assert!((tio_locator_rad(t) - sp).abs() < 1e-3 * UAS);
        let (bx, by) = cip_xy_2000b_rad(t);
        assert!(
            (bx - xb).abs() < 0.1 * UAS,
            "{d1} {d2}: 2000B X off {} µas",
            (bx - xb) / UAS
        );
        assert!(
            (by - yb).abs() < 0.1 * UAS,
            "{d1} {d2}: 2000B Y off {} µas",
            (by - yb) / UAS
        );
        // And IAU 2000B is within a few mas of the full series.
        assert!((bx - x).hypot(by - y) < 5e3 * UAS, "{d1} {d2}");
    }
}

#[test]
fn earth_rotation_angle_matches_erfa() {
    for &[d1, d2, era] in ERA {
        let got = earth_rotation_angle_rad(JulianDate::new(d1, d2), 0.0);
        assert!(
            (got - era).abs() < UAS,
            "{d1} {d2}: {} µas",
            (got - era) / UAS
        );
        // The same instant reached by elapsed seconds.
        let later = earth_rotation_angle_rad(JulianDate::new(d1, d2 - 0.25), 21_600.0);
        let gap = vulcan::angle::wrap_to_pi(later - era);
        assert!(gap.abs() < 2.0 * UAS, "{d1} {d2}: {} µas", gap / UAS);
    }
}

#[test]
fn the_ecliptic_of_date_matches_erfa() {
    for row in ECM06 {
        let got = dcm_ecliptic_from_gcrs(centuries(row[0], row[1]));
        // 1e-14 rad is 2 µas.
        assert!((got - matrix(&row[2..])).abs().max() < 1e-14, "{row:?}");
    }
}

#[test]
fn matrices_match_erfa() {
    for row in C2IXYS {
        let got = dcm_cirs_from_gcrs(row[0], row[1], row[2]);
        assert!((got - matrix(&row[3..])).abs().max() < 1e-15, "{row:?}");
    }
    for row in POM00 {
        let got = dcm_itrs_from_tirs(row[0], row[1], row[2]);
        assert!((got - matrix(&row[3..])).abs().max() < 1e-15, "{row:?}");
    }
}

#[test]
fn the_whole_chain_matches_erfa() {
    for &(y, mo, d, h, mi, s, extra, [dut1, xp, yp, dx, dy], rows) in CHAIN {
        let utc = UtcTime::new(Date::new(y, mo, d).unwrap(), h, mi, s, 0);
        let eop = EarthOrientationParameters {
            ut1_minus_utc_s: dut1,
            x_p_rad: xp,
            y_p_rad: yp,
            dx_rad: dx,
            dy_rad: dy,
        };
        let clock = OrientationClock::new(Epoch::from_utc(utc).unwrap(), &eop).unwrap();
        let got = clock.dcm_itrs_from_gcrs(EarthOrientation::Iau2006A, extra);
        // A microarcsecond on a unit matrix.
        let off = (got - matrix(&rows)).abs().max();
        assert!(off < 2.0 * UAS, "{utc} + {extra} s: {} µas", off / UAS);
        assert!(((got * got.transpose()) - Matrix3::identity()).abs().max() < 1e-15);
    }
}

#[test]
fn fidelities_agree_as_documented() {
    let epoch = Epoch::from_utc(UtcTime::new(Date::new(2024, 3, 1).unwrap(), 0, 0, 0, 0)).unwrap();
    let clock = OrientationClock::new(epoch, &EarthOrientationParameters::ZERO).unwrap();
    let full = clock.dcm_itrs_from_gcrs(EarthOrientation::Iau2006A, 0.0);
    let b = clock.dcm_itrs_from_gcrs(EarthOrientation::Iau2000B, 0.0);
    assert!((full - b).abs().max() < 5e3 * UAS);
    // Without precession the pole is off by the 24 years of it, ~0.13°.
    for model in [EarthOrientation::ConstantRate, EarthOrientation::Gmst82] {
        let rough = clock.dcm_itrs_from_gcrs(model, 0.0);
        let pole_gap = (rough.row(2) - full.row(2)).norm();
        assert!((1e-3..5e-3).contains(&pole_gap), "{model:?}: {pole_gap}");
    }
    // The constant rate starts at the epoch's rotation angle and turns at
    // WGS 84's ω.
    let start = clock.dcm_itrs_from_gcrs(EarthOrientation::ConstantRate, 0.0);
    let hour = clock.dcm_itrs_from_gcrs(EarthOrientation::ConstantRate, 3_600.0);
    let turned = (hour * start.transpose())[(0, 1)].asin();
    assert!((turned - 3_600.0 * vulcan::earth::WGS84.omega_radps).abs() < 1e-12);
}

#[test]
fn eop_tables_interpolate_across_a_leap_second() {
    let row = |ut1_minus_utc_s: f64, x: f64| EarthOrientationParameters {
        ut1_minus_utc_s,
        x_p_rad: x,
        y_p_rad: 2.0 * x,
        dx_rad: 0.0,
        dy_rad: -x,
    };
    // 2016-12-31 and 2017-01-01: UT1 − UTC jumps by the leap second.
    let rows = [row(-0.40, 1e-6), row(0.59, 2e-6), row(0.588, 3e-6)];
    let table = EopTable {
        first_mjd: 57_753,
        rows: &rows,
    };
    let noon = table.at(57_753.5).unwrap();
    assert!((noon.ut1_minus_utc_s - (-0.405)).abs() < 1e-12, "{noon:?}");
    assert!((noon.x_p_rad - 1.5e-6).abs() < 1e-18);
    assert!((noon.y_p_rad - 3e-6).abs() < 1e-18);
    let next = table.at(57_754.25).unwrap();
    assert!((next.ut1_minus_utc_s - 0.5895).abs() < 1e-12);
    for mjd in [57_752.9, 57_755.0, 57_756.0, 1e300, f64::INFINITY, f64::NAN] {
        assert_eq!(table.at(mjd), Err(EopError::OutsideTable), "{mjd}");
    }
    let empty = EopTable {
        first_mjd: 0,
        rows: &[],
    };
    assert_eq!(empty.at(0.0), Err(EopError::OutsideTable));
}

#[test]
fn the_clock_reads_tt_and_ut1_at_its_epoch() {
    let epoch = Epoch::from_utc(UtcTime::new(Date::new(2024, 3, 1).unwrap(), 0, 0, 0, 0)).unwrap();
    let eop = EarthOrientationParameters {
        ut1_minus_utc_s: -0.0102,
        ..EarthOrientationParameters::ZERO
    };
    let clock = OrientationClock::new(epoch, &eop).unwrap();
    let tt = clock.tt_at_zero();
    assert_eq!(
        (tt.day, tt.fraction),
        (epoch.tt_jd().day, epoch.tt_jd().fraction)
    );
    // UT1 = UTC − 0.0102 s, and UTC is 69.184 s behind TT in 2024.
    let ut1 = clock.ut1_at_zero();
    let ut1_minus_tt_s = ((ut1.day - tt.day) + (ut1.fraction - tt.fraction)) * 86_400.0;
    assert!(
        (ut1_minus_tt_s - (-0.0102 - 69.184)).abs() < 1e-9,
        "{ut1_minus_tt_s}"
    );
}

#[test]
fn the_clock_needs_utc_the_table_covers() {
    // UT1 is found through UTC, which the leap-second table starts in 1972.
    let before = Epoch::from_tt_jd(JulianDate::new(2_440_000.5, 0.0)).unwrap();
    assert_eq!(
        OrientationClock::new(before, &EarthOrientationParameters::ZERO),
        Err(EopError::Time(TimeError::BeforeUtc))
    );
}

#[test]
fn implausible_parameters_are_refused() {
    let epoch = Epoch::TAI_J2000;
    let zero = EarthOrientationParameters::ZERO;
    let arcsec = 1.0_f64.to_radians() / 3600.0;
    let bad = [
        EarthOrientationParameters {
            ut1_minus_utc_s: f64::NAN,
            ..zero
        },
        EarthOrientationParameters {
            ut1_minus_utc_s: 1.5,
            ..zero
        },
        EarthOrientationParameters {
            x_p_rad: f64::INFINITY,
            ..zero
        },
        // 0.3″ given as radians, and as degrees.
        EarthOrientationParameters {
            x_p_rad: 0.3,
            ..zero
        },
        EarthOrientationParameters {
            y_p_rad: 0.3 / 3600.0,
            ..zero
        },
        EarthOrientationParameters {
            dx_rad: 3.0 * arcsec,
            ..zero
        },
        EarthOrientationParameters {
            dy_rad: -f64::NAN,
            ..zero
        },
    ];
    for eop in bad {
        assert_eq!(eop.validated(), Err(EopError::Implausible), "{eop:?}");
        assert_eq!(
            OrientationClock::new(epoch, &eop),
            Err(EopError::Implausible)
        );
        let rows = [zero, eop];
        let table = EopTable {
            first_mjd: 51_544,
            rows: &rows,
        };
        assert_eq!(table.at(51_544.5), Err(EopError::Implausible), "{eop:?}");
    }
    // The extremes IERS has published pass: UT1 − UTC of −0.9 s, a pole
    // 0.6″ off, offsets of a milliarcsecond.
    let edge = EarthOrientationParameters {
        ut1_minus_utc_s: -0.9,
        x_p_rad: 0.6 * arcsec,
        y_p_rad: -0.6 * arcsec,
        dx_rad: 1e-3 * arcsec,
        dy_rad: -1e-3 * arcsec,
    };
    assert_eq!(edge.validated(), Ok(edge));
    assert!(OrientationClock::new(epoch, &edge).is_ok());
}

#[test]
fn the_chain_traces_and_differentiates() {
    let m = model!(|x| {
        let epoch = Epoch::from_utc(UtcTime::new(Date::new(2024, 3, 1).unwrap(), 0, 0, 0, 0))
            .unwrap_or_else(|_| unreachable!());
        let eop = EarthOrientationParameters {
            ut1_minus_utc_s: 0.01,
            x_p_rad: 1e-6,
            y_p_rad: 2e-6,
            dx_rad: 1e-9,
            dy_rad: -1e-9,
        };
        let clock = OrientationClock::new(epoch, &eop).unwrap_or_else(|_| unreachable!());
        let mut out = Vec::new();
        for model in [
            EarthOrientation::ConstantRate,
            EarthOrientation::Gmst82,
            EarthOrientation::Iau2000B,
            EarthOrientation::Iau2006A,
        ] {
            out.extend(clock.dcm_itrs_from_gcrs(model, x[0] * 1e3).iter().copied());
        }
        out
    });
    let points: [&[f64]; 2] = [&[0.5], &[40.0]];
    assert_differentiable(&m, &points, &Options::default());
}
