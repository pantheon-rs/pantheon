//! A mission clock across the last leap second: a 1 kHz loop counts
//! integer nanoseconds from a UTC launch time, and each second the epoch
//! is read in UTC (23:59:60 included), TT, GPS and as Earth rotation angles.

use atlas::time::Time;
use vulcan::calendar::Date;
use vulcan::earth::WGS84;
use vulcan::earth_rotation::EarthRotation;
use vulcan::epoch::{Epoch, UtcTime};
use vulcan::leap_seconds::next_leap_second;

fn main() {
    let launch_date = Date::new(2016, 12, 31).expect("a valid date");
    let launch = Epoch::from_utc(UtcTime::new(launch_date, 23, 59, 58, 0))
        .expect("covered by the leap-second table");
    let gmst = EarthRotation::Gmst82 {
        // UTC for UT1, within 0.9 s.
        ut1_at_zero: launch.utc_jd().expect("covered by the table"),
    };
    let constant = EarthRotation::constant_rate(&WGS84, gmst.angle_rad(0.0));

    println!(
        "{:<31} {:>15} {:>6} {:>12} {:>12} {:>12}",
        "UTC", "TT MJD", "week", "GPS sow s", "GMST rad", "drift µrad"
    );
    let row = |now: Epoch| {
        let t_s = now.secs_since(launch);
        let gps = now.gps_week();
        let gmst_rad: f64 = gmst.angle_rad(t_s);
        let drift = vulcan::angle::wrap_to_pi(gmst_rad - constant.angle_rad(t_s));
        println!(
            "{:<31} {:>15.9} {:>6} {:>12.3} {:>12.9} {:>12.4}",
            now.to_utc().expect("covered by the table").to_string(),
            now.tt_jd().mjd(),
            gps.week,
            gps.seconds_of_week.as_secs_f64(),
            gmst_rad,
            drift * 1e6
        );
    };
    let tick = Time::from_millis(1).expect("fits");
    let mut now = launch;
    for step in 0..5_000 {
        if step % 1_000 == 0 {
            row(now);
        }
        now = now.checked_add(tick).expect("within range");
    }
    row(now);

    // Five thousand ticks, across the leap second, land exactly; the UTC
    // clock shows only four seconds gone.
    let elapsed = now.since(launch).expect("close");
    println!("elapsed: {} ns", elapsed.as_nanos());
    let new_year = Date::new(2017, 1, 1).expect("a valid date");
    match next_leap_second(new_year) {
        Ok(Some(date)) => println!("next leap second: end of {date:?}"),
        Ok(None) => println!("no leap second announced through the table's expiry"),
        Err(e) => println!("past the table: {e:?}"),
    }
}
