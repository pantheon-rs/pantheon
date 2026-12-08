//! Earth orientation: the rotation from the celestial frame (GCRS) to the
//! terrestrial frame (ITRS).
//!
//! It follows the IERS Conventions' CIO-based chain, at four fidelities,
//! with Earth orientation parameters from an IERS table.
//!
//! ```text
//! r_itrs = W(x_p, y_p, s') · R₃(θ) · C(X, Y, s) · r_gcrs
//! ```
//!
//! - `C(X, Y, s)`, GCRS to CIRS: precession and nutation as the celestial
//!   pole `X, Y` and the CIO locator `s` (IERS Conventions 2010, eq. 5.10).
//! - `R₃(θ)`, CIRS to TIRS: the Earth rotation angle from UT1 (eq. 5.15).
//! - `W`, TIRS to ITRS: polar motion and the TIO locator `s'` (eq. 5.3).
//!
//! | [`EarthOrientation`] | Pole | Accuracy vs. the full chain |
//! | --- | --- | --- |
//! | `ConstantRate` | fixed at the J2000 axis, no polar motion | arcminutes in a decade |
//! | `Gmst82` | as `ConstantRate`, angle by IAU 1982 GMST | the same; the angle to 0.1″ |
//! | `Iau2000B` | IAU 2006 precession, 77-term IAU 2000B nutation | about 1 mas, 1995–2050 |
//! | `Iau2006A` | the full IAU 2006/2000A X, Y and s series, ~2900 terms | µas, as ERFA |
//!
//! The time is a generic float, seconds since an [`OrientationClock`]'s
//! epoch, so the whole rotation traces. Matrices follow SOFA: a rotation
//! `R_k(a)` turns the frame by `a` about axis `k`.
//!
//! ```
//! use vulcan::calendar::Date;
//! use vulcan::earth_orientation::{
//!     EarthOrientation, EarthOrientationParameters, OrientationClock,
//! };
//! use vulcan::epoch::{Epoch, UtcTime};
//!
//! let epoch =
//!     Epoch::from_utc(UtcTime::new(Date::new(2024, 3, 1).unwrap(), 0, 0, 0, 0)).unwrap();
//! let eop = EarthOrientationParameters::ZERO;
//! let clock = OrientationClock::new(epoch, &eop).unwrap();
//! let full = clock.dcm_itrs_from_gcrs(EarthOrientation::Iau2006A, 0.0);
//! let fast = clock.dcm_itrs_from_gcrs(EarthOrientation::Iau2000B, 0.0);
//! // The 77-term nutation is within a few mas of the full series.
//! assert!((full - fast).abs().max() < 5e-8);
//! ```

use core::f64::consts::TAU;

use atlas::Float;
use atlas::linalg::Matrix3;

use super::cip_series::{
    NUTATION_2000B, S_XY2_POLYNOMIAL_UAS, S_XY2_TERMS, X_POLYNOMIAL_UAS, X_TERMS, Y_POLYNOMIAL_UAS,
    Y_TERMS,
};
use super::earth_rotation::gmst82_rad;
use crate::constants::time::{
    DAYS_PER_JULIAN_CENTURY, SECONDS_PER_DAY, SECONDS_PER_JULIAN_CENTURY,
};
use crate::earth::WGS84;
use crate::epoch::{Epoch, TimeError};
use crate::julian_date::JulianDate;

/// Radians per arcsecond.
const RAD_PER_ARCSEC: f64 = TAU / 1_296_000.0;
/// Radians per microarcsecond.
const RAD_PER_UAS: f64 = RAD_PER_ARCSEC * 1e-6;

/// The fidelity of the GCRS to ITRS rotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EarthOrientation {
    /// A rotation about the pole at WGS 84's rate from the Earth rotation
    /// angle at the clock's epoch; no precession, nutation or polar
    /// motion. Matches the C++ Vulcan's ECI.
    ConstantRate,
    /// A rotation about the pole by IAU 1982 GMST; no precession,
    /// nutation or polar motion.
    Gmst82,
    /// IAU 2006 precession with the IAU 2000B nutation, polar motion and
    /// the parameters' `dX, dY`.
    Iau2000B,
    /// The IAU 2006/2000A CIP series, polar motion and the parameters'
    /// `dX, dY`.
    Iau2006A,
}

/// Earth orientation parameters at one instant, as the IERS publishes
/// them (`finals2000A`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarthOrientationParameters {
    /// `UT1 − UTC`, in s.
    pub ut1_minus_utc_s: f64,
    /// Polar motion `x_p`, in rad.
    pub x_p_rad: f64,
    /// Polar motion `y_p`, in rad.
    pub y_p_rad: f64,
    /// Celestial pole offset `dX` from the IAU 2006/2000A model, in rad.
    pub dx_rad: f64,
    /// Celestial pole offset `dY`, in rad.
    pub dy_rad: f64,
}

impl EarthOrientationParameters {
    /// All zero: UT1 taken as UTC, no polar motion, the model pole. Within
    /// 0.9 s of UT1 and 0.6″ of the pole.
    pub const ZERO: Self = Self {
        ut1_minus_utc_s: 0.0,
        x_p_rad: 0.0,
        y_p_rad: 0.0,
        dx_rad: 0.0,
        dy_rad: 0.0,
    };

    /// The largest plausible `|UT1 − UTC|`: leap seconds keep it within
    /// 0.9 s.
    pub const MAX_UT1_MINUS_UTC_S: f64 = 1.0;

    /// The largest plausible polar motion or pole offset, 2″. The pole
    /// wanders within about 0.6″ and `dX`, `dY` stay under a
    /// milliarcsecond, so this passes every IERS row and refuses
    /// arcseconds or degrees given as radians.
    pub const MAX_ANGLE_RAD: f64 = 2.0 * RAD_PER_ARCSEC;

    /// These parameters, if every one is finite and within the bounds
    /// above.
    ///
    /// # Errors
    ///
    /// [`EopError::Implausible`] otherwise.
    pub fn validated(self) -> Result<Self, EopError> {
        let angles = [self.x_p_rad, self.y_p_rad, self.dx_rad, self.dy_rad];
        // Written so that NaN fails.
        let plausible = Float::abs(self.ut1_minus_utc_s) <= Self::MAX_UT1_MINUS_UTC_S
            && angles.iter().all(|&a| Float::abs(a) <= Self::MAX_ANGLE_RAD);
        if plausible {
            Ok(self)
        } else {
            Err(EopError::Implausible)
        }
    }
}

/// Why there are no Earth orientation parameters, or no clock, for a date.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EopError {
    /// The date is outside the table, or not finite.
    OutsideTable,
    /// A parameter is not finite or out of its plausible range; see
    /// [`EarthOrientationParameters::validated`].
    Implausible,
    /// The epoch has no UTC: the leap-second table's error.
    Time(TimeError),
}

impl From<TimeError> for EopError {
    fn from(error: TimeError) -> Self {
        Self::Time(error)
    }
}

/// Daily Earth orientation parameters from the UTC day `first_mjd` on,
/// taken from IERS `finals2000A` for a mission's window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EopTable<'a> {
    /// The modified Julian date of the first row, UTC midnight.
    pub first_mjd: i64,
    /// One row per day.
    pub rows: &'a [EarthOrientationParameters],
}

impl EopTable<'_> {
    /// The parameters at UTC modified Julian date `mjd_utc`, linear
    /// between the two rows around it. `UT1 − UTC` steps by a second at
    /// a leap second; the step is taken out before interpolating, so the
    /// value is `UT1 − UTC` of the earlier day's UTC.
    ///
    /// # Errors
    ///
    /// [`EopError::OutsideTable`] before the first row, from the last on,
    /// or for a date that is not finite; [`EopError::Implausible`] if
    /// either row around the date is.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn at(&self, mjd_utc: f64) -> Result<EarthOrientationParameters, EopError> {
        let days = mjd_utc - self.first_mjd as f64;
        // Refuses NaN too. Past the table the cast saturates and the row
        // lookup below fails.
        if days.is_nan() || days < 0.0 {
            return Err(EopError::OutsideTable);
        }
        let k = Float::floor(days) as usize;
        let (Some(a), Some(b)) = (self.rows.get(k), self.rows.get(k.saturating_add(1))) else {
            return Err(EopError::OutsideTable);
        };
        let (a, b) = (a.validated()?, b.validated()?);
        let w = days - Float::floor(days);
        let lerp = |p: f64, q: f64| p + (q - p) * w;
        // A leap second makes UT1 − UTC jump by about +1 s.
        let jump = Float::round(b.ut1_minus_utc_s - a.ut1_minus_utc_s);
        Ok(EarthOrientationParameters {
            ut1_minus_utc_s: lerp(a.ut1_minus_utc_s, b.ut1_minus_utc_s - jump),
            x_p_rad: lerp(a.x_p_rad, b.x_p_rad),
            y_p_rad: lerp(a.y_p_rad, b.y_p_rad),
            dx_rad: lerp(a.dx_rad, b.dx_rad),
            dy_rad: lerp(a.dy_rad, b.dy_rad),
        })
    }
}

/// An epoch and its Earth orientation parameters, from which the rotation
/// is taken at a generic number of seconds later.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientationClock {
    tt_at_zero: JulianDate,
    ut1_at_zero: JulianDate,
    eop: EarthOrientationParameters,
}

impl OrientationClock {
    /// The clock at `epoch` with parameters `eop` for it (held fixed;
    /// they change by about a millisecond and a few mas a day).
    ///
    /// # Errors
    ///
    /// [`EopError::Implausible`] for parameters that
    /// [`validated`](EarthOrientationParameters::validated) refuses, and
    /// [`EopError::Time`] with the leap-second table's errors: UT1 is
    /// found through UTC.
    pub fn new(epoch: Epoch, eop: &EarthOrientationParameters) -> Result<Self, EopError> {
        let eop = eop.validated()?;
        let tai_minus_utc_s = f64::from(epoch.tai_minus_utc_s()?);
        // UT1 = TT − (32.184 s + (TAI − UTC)) + (UT1 − UTC).
        let ut1_minus_tt_s = eop.ut1_minus_utc_s - tai_minus_utc_s - 32.184;
        let tt = epoch.tt_jd();
        Ok(Self {
            tt_at_zero: tt,
            ut1_at_zero: JulianDate::new(tt.day, tt.fraction + ut1_minus_tt_s / SECONDS_PER_DAY),
            eop,
        })
    }

    /// The TT Julian date at the clock's epoch.
    pub const fn tt_at_zero(&self) -> JulianDate {
        self.tt_at_zero
    }

    /// The UT1 Julian date at the clock's epoch.
    pub const fn ut1_at_zero(&self) -> JulianDate {
        self.ut1_at_zero
    }

    /// The rotation from GCRS to ITRS `secs_since_zero` seconds after the
    /// clock's epoch, at fidelity `model`.
    pub fn dcm_itrs_from_gcrs<T: Float>(
        &self,
        model: EarthOrientation,
        secs_since_zero: T,
    ) -> Matrix3<T> {
        let t = secs_since_zero;
        match model {
            EarthOrientation::ConstantRate => {
                let start = earth_rotation_angle_rad(self.ut1_at_zero, 0.0);
                frame_rz(T::from(start) + t * WGS84.omega_radps)
            }
            EarthOrientation::Gmst82 => frame_rz(gmst82_rad(self.ut1_at_zero, t)),
            EarthOrientation::Iau2000B | EarthOrientation::Iau2006A => {
                let centuries =
                    T::from(self.tt_at_zero.days_since_j2000() / DAYS_PER_JULIAN_CENTURY)
                        + t / SECONDS_PER_JULIAN_CENTURY;
                let (x, y) = if model == EarthOrientation::Iau2006A {
                    cip_xy_2006a_rad(centuries)
                } else {
                    cip_xy_2000b_rad(centuries)
                };
                let (x, y) = (x + self.eop.dx_rad, y + self.eop.dy_rad);
                let s = cio_locator_rad(centuries, x, y);
                let era = earth_rotation_angle_rad(self.ut1_at_zero, t);
                let polar = dcm_itrs_from_tirs(
                    T::from(self.eop.x_p_rad),
                    T::from(self.eop.y_p_rad),
                    tio_locator_rad(centuries),
                );
                polar * frame_rz(era) * dcm_cirs_from_gcrs(x, y, s)
            }
        }
    }
}

/// A row of the CIP series: the power `j` of `t`, the integer multiples of
/// the 14 fundamental arguments that make `ARG`, and `a_s`, `a_c` of
/// `(a_s sin ARG + a_c cos ARG) tʲ`, in µas.
pub(super) type Term = (u8, [i8; 14], f64, f64);

/// A row of the IAU 2000B nutation, in 0.1 µas: multipliers of
/// `l, l', F, D, Ω`, then `Δψ` sin, t sin, cos and `Δε` cos, t cos, sin.
pub(super) type NutationTerm = ([i8; 5], [f64; 6]);

/// The 14 fundamental arguments of the IERS Conventions (2003), at `t`
/// Julian centuries of TT since J2000.0, in rad.
///
/// They are the Delaunay arguments
/// `l, l', F, D, Ω` (Simon et al. 1994), the mean longitudes of Mercury to
/// Neptune (Souchay et al. 1999) and the general precession `p_A` (Kinoshita
/// and Souchay 1990). As ERFA's `eraFal03` to `eraFapa03`, without the
/// reduction to one turn, which the sines do not need.
pub fn fundamental_arguments_rad<T: Float>(t: T) -> [T; 14] {
    let arcsec = |c: [f64; 5]| {
        (T::from(c[0]) + t * (T::from(c[1]) + t * (T::from(c[2]) + t * (T::from(c[3]) + t * c[4]))))
            * RAD_PER_ARCSEC
    };
    let linear = |a: f64, b: f64| T::from(a) + t * b;
    [
        arcsec([
            485_868.249_036,
            1_717_915_923.217_8,
            31.879_2,
            0.051_635,
            -0.000_244_70,
        ]),
        arcsec([
            1_287_104.793_048,
            129_596_581.048_1,
            -0.553_2,
            0.000_136,
            -0.000_011_49,
        ]),
        arcsec([
            335_779.526_232,
            1_739_527_262.847_8,
            -12.751_2,
            -0.001_037,
            0.000_004_17,
        ]),
        arcsec([
            1_072_260.703_692,
            1_602_961_601.209_0,
            -6.370_6,
            0.006_593,
            -0.000_031_69,
        ]),
        arcsec([
            450_160.398_036,
            -6_962_890.543_1,
            7.472_2,
            0.007_702,
            -0.000_059_39,
        ]),
        linear(4.402_608_842, 2_608.790_314_157_4),
        linear(3.176_146_697, 1_021.328_554_621_1),
        linear(1.753_470_314, 628.307_584_999_1),
        linear(6.203_480_913, 334.061_242_670_0),
        linear(0.599_546_497, 52.969_096_264_1),
        linear(0.874_016_757, 21.329_910_496_0),
        linear(5.481_293_872, 7.478_159_856_7),
        linear(5.311_886_287, 3.813_303_563_8),
        (t * 0.000_005_386_91 + 0.024_381_750) * t,
    ]
}

/// A series' value in µas at `t` centuries: its polynomial and its terms.
fn sum_series<T: Float>(t: T, arguments: &[T; 14], polynomial: &[f64; 6], terms: &[Term]) -> T {
    let mut powers = [T::one(); 6];
    let mut power = T::one();
    for slot in &mut powers {
        *slot = power;
        power *= t;
    }
    let mut total = T::zero();
    for (p, c) in powers.iter().zip(polynomial) {
        total += *p * *c;
    }
    // Smallest terms first, as the tables run largest first.
    for (j, multiples, sin_uas, cos_uas) in terms.iter().rev() {
        let mut arg = T::zero();
        for (a, &n) in arguments.iter().zip(multiples) {
            if n != 0 {
                arg += *a * f64::from(n);
            }
        }
        let power = powers.get(usize::from(*j)).copied().unwrap_or_else(T::zero);
        total += (arg.sin() * *sin_uas + arg.cos() * *cos_uas) * power;
    }
    total
}

/// The CIP coordinates `X, Y` in GCRS, in rad, at `t` Julian centuries of
/// TT since J2000.0, by the IAU 2006/2000A series of the IERS Conventions
/// (2010), tables 5.2a and 5.2b (ERFA `eraXy06`).
pub fn cip_xy_2006a_rad<T: Float>(t: T) -> (T, T) {
    let arguments = fundamental_arguments_rad(t);
    (
        sum_series(t, &arguments, &X_POLYNOMIAL_UAS, &X_TERMS) * RAD_PER_UAS,
        sum_series(t, &arguments, &Y_POLYNOMIAL_UAS, &Y_TERMS) * RAD_PER_UAS,
    )
}

/// The CIP coordinates `X, Y` in GCRS, in rad, at `t` Julian centuries of
/// TT since J2000.0, by IAU 2006 precession and IAU 2000B nutation.
///
/// The precession is in Fukushima-Williams angles (ERFA `eraPfw06`), the
/// nutation the 77 luni-solar terms of IAU 2000B with its fixed planetary
/// offsets (`eraNut00b`), combined as `eraFw2xy` does.
pub fn cip_xy_2000b_rad<T: Float>(t: T) -> (T, T) {
    let [gamma, phi, psi, epsilon] = fukushima_williams_rad(t);
    let (dpsi, deps) = nutation_2000b_rad(t);
    // The third row of R₁(−ε) R₃(−ψ) R₁(φ) R₃(γ) (ERFA `eraFw2m`,
    // `eraBpn2xy`).
    let (psi, epsilon) = (psi + dpsi, epsilon + deps);
    let r = frame_rx(-epsilon) * frame_rz(-psi) * frame_rx(phi) * frame_rz(gamma);
    (r[(2, 0)], r[(2, 1)])
}

/// The rotation from GCRS to the mean ecliptic and equinox of date, at `t`
/// Julian centuries of TT since J2000.0: IAU 2006 precession with the
/// frame bias (ERFA `eraEcm06`).
///
/// It is `R₁(ε_A) · R₁(−ε_A) R₃(−ψ̄) R₁(φ̄) R₃(γ̄) = R₃(−ψ̄) R₁(φ̄) R₃(γ̄)`, in
/// the Fukushima-Williams angles of `eraPfw06`. Analytical theories of the
/// Sun and Moon give positions in this frame; its transpose takes them to
/// GCRS.
pub fn dcm_ecliptic_from_gcrs<T: Float>(t: T) -> Matrix3<T> {
    let [gamma, phi, psi, _] = fukushima_williams_rad(t);
    frame_rz(-psi) * frame_rx(phi) * frame_rz(gamma)
}

/// The IAU 2006 Fukushima-Williams precession angles `γ̄, φ̄, ψ̄, ε_A`, in
/// rad, at `t` Julian centuries of TT (ERFA `eraPfw06`).
fn fukushima_williams_rad<T: Float>(t: T) -> [T; 4] {
    let arcsec = |c: [f64; 6]| {
        (T::from(c[0])
            + t * (T::from(c[1])
                + t * (T::from(c[2]) + t * (T::from(c[3]) + t * (T::from(c[4]) + t * c[5])))))
            * RAD_PER_ARCSEC
    };
    let gamma = arcsec([
        -0.052_928,
        10.556_378,
        0.493_204_4,
        -0.000_312_38,
        -0.000_002_788,
        0.000_000_026_0,
    ]);
    let phi = arcsec([
        84_381.412_819,
        -46.811_016,
        0.051_126_8,
        0.000_532_89,
        -0.000_000_440,
        -0.000_000_017_6,
    ]);
    let psi = arcsec([
        -0.041_775,
        5_038.481_484,
        1.558_417_5,
        -0.000_185_22,
        -0.000_026_452,
        -0.000_000_014_8,
    ]);
    let epsilon = arcsec([
        84_381.406,
        -46.836_769,
        -0.000_183_1,
        0.002_003_40,
        -0.000_000_576,
        -0.000_000_043_4,
    ]);
    [gamma, phi, psi, epsilon]
}

/// IAU 2000B nutation in longitude and obliquity, in rad.
fn nutation_2000b_rad<T: Float>(t: T) -> (T, T) {
    // Linear Delaunay arguments, as eraNut00b has them.
    let args = [
        (t * 1_717_915_923.217_8 + 485_868.249_036) * RAD_PER_ARCSEC,
        (t * 129_596_581.048_1 + 1_287_104.793_05) * RAD_PER_ARCSEC,
        (t * 1_739_527_262.847_8 + 335_779.526_232) * RAD_PER_ARCSEC,
        (t * 1_602_961_601.209_0 + 1_072_260.703_69) * RAD_PER_ARCSEC,
        (t * -6_962_890.543_1 + 450_160.398_036) * RAD_PER_ARCSEC,
    ];
    let (mut dp, mut de) = (T::zero(), T::zero());
    for (multiples, coefficients) in NUTATION_2000B.iter().rev() {
        let mut arg = T::zero();
        for (a, &n) in args.iter().zip(multiples) {
            if n != 0 {
                arg += *a * f64::from(n);
            }
        }
        let (sin, cos) = (arg.sin(), arg.cos());
        let [ps, pst, pc, ec, ect, es] = *coefficients;
        dp += (t * pst + ps) * sin + cos * pc;
        de += (t * ect + ec) * cos + sin * es;
    }
    // 0.1 µas, plus the fixed offsets in lieu of the planetary terms.
    let unit = RAD_PER_UAS * 0.1;
    (
        dp * unit + RAD_PER_ARCSEC * -0.135e-3,
        de * unit + RAD_PER_ARCSEC * 0.388e-3,
    )
}

/// The CIO locator `s`, in rad, at `t` Julian centuries of TT, given the
/// CIP's `X, Y`: the table 5.2d series for `s + XY/2`, less `XY/2`
/// (ERFA `eraS06`).
pub fn cio_locator_rad<T: Float>(t: T, x: T, y: T) -> T {
    let arguments = fundamental_arguments_rad(t);
    sum_series(t, &arguments, &S_XY2_POLYNOMIAL_UAS, &S_XY2_TERMS) * RAD_PER_UAS - x * y * 0.5
}

/// The TIO locator `s' = −47 µas t`, in rad (ERFA `eraSp00`).
pub fn tio_locator_rad<T: Float>(t: T) -> T {
    t * (-47.0 * RAD_PER_UAS)
}

/// The Earth rotation angle, in `[0, 2π)`, `secs` seconds of UT1 after
/// `ut1_at_zero`.
///
/// `θ = 2π (0.779 057 273 264 + 1.002 737 811 911 354 48 Tᵤ)`, with `Tᵤ` the
/// UT1 days since J2000.0 (IERS Conventions 2010, eq. 5.15; ERFA
/// `eraEra00`). The whole days are taken off first, as ERFA does.
pub fn earth_rotation_angle_rad<T: Float>(ut1_at_zero: JulianDate, secs: T) -> T {
    let days_from_j2000 = ut1_at_zero.days_since_j2000();
    // Fractions of the two parts, kept apart from the large count.
    let day_fraction = (ut1_at_zero.day % 1.0) + (ut1_at_zero.fraction % 1.0);
    let elapsed_days = secs / SECONDS_PER_DAY;
    let turns =
        T::from(day_fraction + 0.779_057_273_264_0 + 0.002_737_811_911_354_48 * days_from_j2000)
            + elapsed_days * (1.0 + 0.002_737_811_911_354_48);
    crate::angle::wrap_to_2pi(turns * TAU)
}

/// The rotation from GCRS to CIRS given the CIP's `X, Y` and the CIO
/// locator `s`: `R₃(−s) · Mᵀ` with
///
/// ```text
///     | 1 − aX²   −aXY     X           |
/// M = | −aXY      1 − aY²  Y           |,   a = 1 / (1 + √(1 − X² − Y²))
///     | −X        −Y       1 − a(X²+Y²) |
/// ```
///
/// (IERS Conventions 2010, eq. 5.10), branch-free where ERFA's
/// `eraC2ixys` takes `atan2(Y, X)`.
pub fn dcm_cirs_from_gcrs<T: Float>(x: T, y: T, s: T) -> Matrix3<T> {
    let r2 = x * x + y * y;
    let a = T::one() / ((-r2 + 1.0).sqrt() + 1.0);
    let m_transposed = Matrix3::new(
        -a * x * x + 1.0,
        -a * x * y,
        -x,
        -a * x * y,
        -a * y * y + 1.0,
        -y,
        x,
        y,
        -a * r2 + 1.0,
    );
    frame_rz(-s) * m_transposed
}

/// The rotation from TIRS to ITRS for polar motion `x_p, y_p` and TIO
/// locator `s'`: `R₁(−y_p) R₂(−x_p) R₃(s')` (ERFA `eraPom00`).
pub fn dcm_itrs_from_tirs<T: Float>(x_p_rad: T, y_p_rad: T, sp_rad: T) -> Matrix3<T> {
    frame_rx(-y_p_rad) * frame_ry(-x_p_rad) * frame_rz(sp_rad)
}

/// `R₁(a)`: the frame turned by `a` about x.
fn frame_rx<T: Float>(a: T) -> Matrix3<T> {
    let (s, c) = (a.sin(), a.cos());
    Matrix3::new(
        T::one(),
        T::zero(),
        T::zero(),
        T::zero(),
        c,
        s,
        T::zero(),
        -s,
        c,
    )
}

/// `R₂(a)`: the frame turned by `a` about y.
fn frame_ry<T: Float>(a: T) -> Matrix3<T> {
    let (s, c) = (a.sin(), a.cos());
    Matrix3::new(
        c,
        T::zero(),
        -s,
        T::zero(),
        T::one(),
        T::zero(),
        s,
        T::zero(),
        c,
    )
}

/// `R₃(a)`: the frame turned by `a` about z.
fn frame_rz<T: Float>(a: T) -> Matrix3<T> {
    let (s, c) = (a.sin(), a.cos());
    Matrix3::new(
        c,
        s,
        T::zero(),
        -s,
        c,
        T::zero(),
        T::zero(),
        T::zero(),
        T::one(),
    )
}
