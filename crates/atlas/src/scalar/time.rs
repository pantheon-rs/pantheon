//! Time as a whole number of nanoseconds.
//!
//! A [`Time`] is a signed count of nanoseconds in an `i64`: about ±292
//! years at one-nanosecond resolution, with every step exact. An `f64` of
//! seconds cannot do that over a long run: at 10⁹ s (32 years) one unit in
//! the last place is 119 ns, and a Julian date in one `f64` resolves only
//! about 40 µs. Simulation clocks, epochs and step sizes keep time here and
//! convert to `f64` seconds only for the model code that integrates over
//! it, with [`Time::secs_since`].
//!
//! A `Time` is a span; an instant is a span from an origin the caller
//! names (a simulation start, J2000 in TAI). Arithmetic is checked and
//! returns `None` on overflow rather than wrapping or panicking.
//!
//! ```
//! use atlas::time::Time;
//!
//! // A 1 kHz loop run for a year lands exactly on its count of steps.
//! let step = Time::from_micros(1_000).unwrap();
//! let steps = 365 * 86_400 * 1_000;
//! let t = step.checked_mul(steps).unwrap();
//! assert_eq!(t, Time::from_secs(365 * 86_400).unwrap());
//! // Elapsed seconds since an instant, for model code.
//! let start = Time::from_secs(10).unwrap();
//! let now = start.checked_add(Time::from_nanos(250_000_000)).unwrap();
//! assert_eq!(now.secs_since(start), Some(0.25));
//! ```

/// Nanoseconds in a second.
pub const NANOS_PER_SECOND: i64 = 1_000_000_000;

/// A span of time as a whole number of nanoseconds; see the
/// [module docs](self).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Time {
    nanos: i64,
}

impl Time {
    /// No time.
    pub const ZERO: Self = Self { nanos: 0 };
    /// The longest span, about 292 years.
    pub const MAX: Self = Self { nanos: i64::MAX };
    /// The most negative span.
    pub const MIN: Self = Self { nanos: i64::MIN };

    /// `nanos` nanoseconds.
    pub const fn from_nanos(nanos: i64) -> Self {
        Self { nanos }
    }

    /// `micros` microseconds, or `None` if that does not fit.
    pub const fn from_micros(micros: i64) -> Option<Self> {
        Self::scaled(micros, 1_000)
    }

    /// `millis` milliseconds, or `None` if that does not fit.
    pub const fn from_millis(millis: i64) -> Option<Self> {
        Self::scaled(millis, 1_000_000)
    }

    /// `secs` seconds, or `None` if that does not fit.
    pub const fn from_secs(secs: i64) -> Option<Self> {
        Self::scaled(secs, NANOS_PER_SECOND)
    }

    /// `secs` and `nanos` nanoseconds, `secs + nanos / 10⁹` (either may be
    /// negative or `nanos` past a second), or `None` if that does not fit.
    pub const fn from_secs_nanos(secs: i64, nanos: i64) -> Option<Self> {
        match Self::from_secs(secs) {
            Some(whole) => whole.checked_add(Self::from_nanos(nanos)),
            None => None,
        }
    }

    /// `secs` seconds rounded to the nearest nanosecond (ties away from
    /// zero), or `None` if `secs` is not finite or does not fit.
    ///
    /// The whole seconds and the fraction are converted apart, so the
    /// result is the nanosecond nearest the `f64` given at any size, not
    /// `secs · 10⁹` rounded once at 119 ns per unit in the last place.
    pub fn from_secs_f64(secs: f64) -> Option<Self> {
        // Past ±2⁶³ ns in seconds nothing fits; the bound also keeps the
        // cast below exact.
        let limit = 9.3e9;
        if !secs.is_finite() || libm::fabs(secs) > limit {
            return None;
        }
        let whole = libm::trunc(secs);
        // Exact: the fractional part of a float is itself a float.
        let fraction = secs - whole;
        #[allow(clippy::cast_possible_truncation)]
        let (whole, nanos) = (whole as i64, libm::round(fraction * 1e9) as i64);
        Self::from_secs_nanos(whole, nanos)
    }

    /// The count of nanoseconds.
    pub const fn as_nanos(self) -> i64 {
        self.nanos
    }

    /// Whole seconds, rounded toward negative infinity, so that
    /// `whole_secs · 10⁹ + subsec_nanos` is the span.
    pub const fn whole_secs(self) -> i64 {
        self.nanos.div_euclid(NANOS_PER_SECOND)
    }

    /// The nanoseconds past [`whole_secs`](Self::whole_secs), in
    /// `0..10⁹`.
    pub const fn subsec_nanos(self) -> i64 {
        self.nanos.rem_euclid(NANOS_PER_SECOND)
    }

    /// The span in seconds, within one unit in the last place.
    ///
    /// Whole seconds and the nanoseconds past them are split toward zero,
    /// so both parts carry the span's sign and their sum loses nothing to
    /// cancellation: one nanosecond before zero is exactly `-1e-9`.
    #[allow(clippy::cast_precision_loss)]
    pub fn as_secs_f64(self) -> f64 {
        let whole = self.nanos / NANOS_PER_SECOND;
        let part = self.nanos % NANOS_PER_SECOND;
        whole as f64 + part as f64 / 1e9
    }

    /// Seconds from `earlier` to `self`, for model code that takes
    /// elapsed time as a float; `None` if the difference does not fit.
    /// The difference is taken in nanoseconds first, so it is exact before
    /// the one conversion.
    pub fn secs_since(self, earlier: Self) -> Option<f64> {
        self.checked_sub(earlier).map(Self::as_secs_f64)
    }

    /// `self + other`, or `None` on overflow.
    pub const fn checked_add(self, other: Self) -> Option<Self> {
        match self.nanos.checked_add(other.nanos) {
            Some(nanos) => Some(Self { nanos }),
            None => None,
        }
    }

    /// `self - other`, or `None` on overflow.
    pub const fn checked_sub(self, other: Self) -> Option<Self> {
        match self.nanos.checked_sub(other.nanos) {
            Some(nanos) => Some(Self { nanos }),
            None => None,
        }
    }

    /// `self · factor`, or `None` on overflow.
    pub const fn checked_mul(self, factor: i64) -> Option<Self> {
        Self::scaled(self.nanos, factor)
    }

    /// The whole number of `step`s in `self`, rounded toward negative
    /// infinity, so `self = count · step + remainder` with the remainder
    /// in `0..step` for a positive step; `None` for a zero step or
    /// overflow (`MIN` over `-1` ns).
    pub const fn checked_div_euclid(self, step: Self) -> Option<i64> {
        self.nanos.checked_div_euclid(step.nanos)
    }

    /// The remainder of [`checked_div_euclid`](Self::checked_div_euclid),
    /// in `0..|step|`; `None` for a zero step or overflow.
    pub const fn checked_rem_euclid(self, step: Self) -> Option<Self> {
        match self.nanos.checked_rem_euclid(step.nanos) {
            Some(nanos) => Some(Self { nanos }),
            None => None,
        }
    }

    const fn scaled(count: i64, unit: i64) -> Option<Self> {
        match count.checked_mul(unit) {
            Some(nanos) => Some(Self { nanos }),
            None => None,
        }
    }
}
