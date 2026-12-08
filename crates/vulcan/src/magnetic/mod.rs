//! The geomagnetic field: a tilted centered dipole, and the WMM2025 and
//! IGRF-14 spherical-harmonic models with their secular variation.
//!
//! The main field is the gradient of a scalar potential, in Schmidt
//! semi-normalized harmonics (Langel, "The main field", in *Geomagnetism*
//! vol. 1, 1987):
//!
//! ```text
//! V = a Σₙ (a/r)ⁿ⁺¹ Σₘ (gₙᵐ cos mλ + hₙᵐ sin mλ) P̃ₙᵐ(sin φ'),   B = −∇V
//! ```
//!
//! in geocentric latitude `φ'` and longitude `λ`, with `a = 6 371 200 m`.
//! Since `P̃ₙᵐ = P̄ₙᵐ / √(2n + 1)` for the fully normalized functions of
//! the gravity models, the field is summed by the same pole-safe Cartesian
//! recursion as [`SphericalHarmonics`]:
//! finite, with finite derivatives, over the poles.
//!
//! | Model | Cost | Use |
//! | --- | --- | --- |
//! | [`Dipole`] | a few flops | attitude control sizing, a first cut; tens of percent off locally |
//! | [`WMM2025`] at degree 12 | ~200 terms | navigation, 2025 to 2030 |
//! | [`IGRF14`] at degree 13 | ~250 terms | any date from 1900 to 2030 |
//!
//! Fields are in tesla, in ECEF or in the local NED frame of a geodetic
//! position. Time enters as a decimal year when the coefficients are
//! taken ([`GeomagneticModel::coefficients_at`]); the field itself is
//! generic in position.
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::earth::WGS84;
//! use vulcan::geodetic::Lla;
//! use vulcan::magnetic::{FieldElements, WMM2025};
//!
//! // WMM2025's own test point: 80° N, 0° E, sea level, at 2025.0.
//! let field = WMM2025.coefficients_at(2025.0).unwrap();
//! let site = Lla { lat_rad: 80.0_f64.to_radians(), lon_rad: 0.0, alt_m: 0.0 };
//! let b_ned_t = field.field_ned_t(&site, &WGS84);
//! assert!((b_ned_t.x * 1e9 - 6_521.6).abs() < 0.1);
//! let elements = FieldElements::from_ned(&b_ned_t);
//! assert!((elements.declination_rad.to_degrees() - 1.28).abs() < 0.01);
//! ```

use atlas::Float;
use atlas::linalg::Vector3;

use crate::earth::EarthModel;
use crate::geodetic::{Lla, ecef_from_lla};
use crate::gravity::SphericalHarmonics;
use crate::local_frames::dcm_ned_from_ecef;

pub mod igrf14;
pub mod wmm2025;

/// Terms in the tables: degree 13, `(13 + 1)(13 + 2) / 2`.
pub const TERMS: usize = 105;
/// The reference radius of WMM and IGRF, the mean Earth radius, in m.
pub const RADIUS_M: f64 = 6_371_200.0;
/// Tesla per nanotesla.
const T_PER_NT: f64 = 1e-9;

/// Why a model has no field for a date.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MagneticError {
    /// The date is before the model's first epoch, after its validity, or
    /// not finite.
    OutsideModel,
}

/// A spherical-harmonic main-field model: Schmidt semi-normalized
/// coefficients at one or more epochs, linear between them, and a secular
/// variation from the last epoch to the end of the model's validity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeomagneticModel {
    degree: usize,
    epochs_year: &'static [f64],
    g: &'static [[f64; TERMS]],
    h: &'static [[f64; TERMS]],
    g_dot: &'static [f64; TERMS],
    h_dot: &'static [f64; TERMS],
    valid_until_year: f64,
}

/// The World Magnetic Model 2025, valid from 2025.0 to 2030.0.
pub const WMM2025: GeomagneticModel = GeomagneticModel {
    degree: wmm2025::DEGREE,
    epochs_year: &[wmm2025::EPOCH_YEAR],
    g: &[wmm2025::G],
    h: &[wmm2025::H],
    g_dot: &wmm2025::G_DOT,
    h_dot: &wmm2025::H_DOT,
    valid_until_year: wmm2025::VALID_UNTIL_YEAR,
};

/// The International Geomagnetic Reference Field, 14th generation, valid
/// from 1900.0 to 2030.0.
pub const IGRF14: GeomagneticModel = GeomagneticModel {
    degree: igrf14::DEGREE,
    epochs_year: &igrf14::EPOCHS_YEAR,
    g: &igrf14::G,
    h: &igrf14::H,
    g_dot: &igrf14::G_DOT,
    h_dot: &igrf14::H_DOT,
    valid_until_year: igrf14::VALID_UNTIL_YEAR,
};

impl GeomagneticModel {
    /// The highest degree with coefficients.
    pub const fn degree(&self) -> usize {
        self.degree
    }

    /// The model's coefficients at decimal year `year`: linear between
    /// epochs, and the secular variation after the last.
    ///
    /// A decimal year counts days, `2025.5` being halfway through 2025;
    /// [`decimal_year`](crate::calendar::Date::decimal_year) gives one
    /// from a date.
    ///
    /// # Errors
    ///
    /// [`MagneticError::OutsideModel`] before the first epoch, after the
    /// model's validity, or for a year that is not finite.
    #[allow(clippy::many_single_char_names)] // g, h, c, s as the models name them.
    pub fn coefficients_at(&self, year: f64) -> Result<FieldCoefficients, MagneticError> {
        let epochs = self.epochs_year;
        let first = epochs.first().copied().unwrap_or(f64::NAN);
        if !(first <= year && year <= self.valid_until_year) {
            return Err(MagneticError::OutsideModel);
        }
        // The last epoch at or before the year.
        let k = epochs.iter().rposition(|&e| e <= year).unwrap_or(0);
        let (Some(&epoch), Some(g), Some(h)) = (epochs.get(k), self.g.get(k), self.h.get(k)) else {
            return Err(MagneticError::OutsideModel);
        };
        // Per-year rates: toward the next epoch, or the secular variation.
        let mut g_rate = *self.g_dot;
        let mut h_rate = *self.h_dot;
        if let (Some(&next), Some(g_next), Some(h_next)) =
            (epochs.get(k + 1), self.g.get(k + 1), self.h.get(k + 1))
        {
            let span = next - epoch;
            for (rate, (a, b)) in g_rate.iter_mut().zip(g.iter().zip(g_next)) {
                *rate = (b - a) / span;
            }
            for (rate, (a, b)) in h_rate.iter_mut().zip(h.iter().zip(h_next)) {
                *rate = (b - a) / span;
            }
        }
        let since = year - epoch;
        let mut c = [0.0; TERMS];
        let mut s = [0.0; TERMS];
        let mut terms = c
            .iter_mut()
            .zip(s.iter_mut())
            .zip(g.iter().zip(h))
            .zip(g_rate.iter().zip(&h_rate));
        for n in 0..=self.degree {
            // P̄ = √(2n + 1) P̃: dividing the Schmidt coefficients by the same.
            #[allow(clippy::cast_precision_loss)]
            let to_full = T_PER_NT / Float::sqrt((2 * n + 1) as f64);
            for _ in 0..=n {
                if let Some((((c, s), (g, h)), (g_rate, h_rate))) = terms.next() {
                    *c = (g + g_rate * since) * to_full;
                    *s = (h + h_rate * since) * to_full;
                }
            }
        }
        Ok(FieldCoefficients {
            degree: self.degree,
            c,
            s,
        })
    }
}

/// A main-field model at one date: fully normalized coefficients, in
/// tesla, ready to sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldCoefficients {
    degree: usize,
    c: [f64; TERMS],
    s: [f64; TERMS],
}

impl FieldCoefficients {
    /// The highest degree summed.
    pub const fn degree(&self) -> usize {
        self.degree
    }

    /// The same field summed to `degree` at most. Degree 1 is the
    /// centered dipole.
    #[must_use]
    pub const fn truncated(self, degree: usize) -> Self {
        Self {
            degree: if degree < self.degree {
                degree
            } else {
                self.degree
            },
            ..self
        }
    }

    /// The field at ECEF position `r_ecef_m`, in ECEF, in T.
    pub fn field_ecef_t<T: Float>(&self, r_ecef_m: &Vector3<T>) -> Vector3<T> {
        // With GM = a², the gravity model's potential is −V and its
        // acceleration ∇V = −B.
        // The tables always reach the degree; NaN spares a panic path.
        SphericalHarmonics::new(RADIUS_M * RADIUS_M, RADIUS_M, self.degree, &self.c, &self.s)
            .map_or_else(
                |_| Vector3::from_element(T::from(f64::NAN)),
                |model| -model.acceleration_mps2(r_ecef_m),
            )
    }

    /// The field at geodetic position `lla` on `earth`, in that point's
    /// NED frame, in T: north `X`, east `Y`, down `Z` as WMM and IGRF
    /// report them.
    pub fn field_ned_t<T: Float>(&self, lla: &Lla<T>, earth: &EarthModel) -> Vector3<T> {
        let r_ecef_m = ecef_from_lla(lla, earth);
        dcm_ned_from_ecef(lla.lat_rad, lla.lon_rad) * self.field_ecef_t(&r_ecef_m)
    }

    /// The centered dipole of the degree-1 terms, whatever degree the
    /// sum is truncated to. Every model's degree-1 terms are nonzero, so
    /// the axis is a unit vector.
    pub fn dipole(&self) -> Dipole {
        // Back to Schmidt: g₁⁰, g₁¹, h₁¹ times √3.
        let scale = Float::sqrt(3.0_f64);
        let (g10, g11, h11) = (self.c[1] * scale, self.c[2] * scale, self.s[2] * scale);
        let b0 = Float::sqrt(g10 * g10 + g11 * g11 + h11 * h11);
        Dipole {
            equatorial_field_t: b0,
            radius_m: RADIUS_M,
            // The dipole moment points along (g₁¹, h₁¹, g₁⁰); the boreal
            // geomagnetic pole is the other way.
            north_pole_ecef: [-g11 / b0, -h11 / b0, -g10 / b0],
        }
    }
}

/// A centered dipole field: `B₀` at the equator of radius `R`, axis
/// through the boreal (north) geomagnetic pole.
///
/// ```text
/// B = B₀ (R/r)³ (m̂ − 3 (m̂ · r̂) r̂),   m̂ the unit north-pole axis
/// ```
///
/// so the field points north at the magnetic equator and down at the
/// north geomagnetic pole, as the Earth's does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dipole {
    equatorial_field_t: f64,
    radius_m: f64,
    // Unit length, which `new` and `FieldCoefficients::dipole` guarantee
    // and `field_ecef_t` relies on; hence private.
    north_pole_ecef: [f64; 3],
}

impl Dipole {
    /// A dipole of `equatorial_field_t` at `radius_m`, with its north pole
    /// at geocentric latitude `pole_lat_rad` and longitude `pole_lon_rad`.
    pub fn new(
        equatorial_field_t: f64,
        radius_m: f64,
        pole_lat_rad: f64,
        pole_lon_rad: f64,
    ) -> Self {
        let (sin_lat, cos_lat) = (Float::sin(pole_lat_rad), Float::cos(pole_lat_rad));
        Self {
            equatorial_field_t,
            radius_m,
            north_pole_ecef: [
                cos_lat * Float::cos(pole_lon_rad),
                cos_lat * Float::sin(pole_lon_rad),
                sin_lat,
            ],
        }
    }

    /// `B₀`, the field at the magnetic equator at [`radius_m`](Self::radius_m), in T.
    pub const fn equatorial_field_t(&self) -> f64 {
        self.equatorial_field_t
    }

    /// The reference radius `R`, in m.
    pub const fn radius_m(&self) -> f64 {
        self.radius_m
    }

    /// Unit vector in ECEF toward the north geomagnetic pole.
    pub const fn north_pole_ecef(&self) -> [f64; 3] {
        self.north_pole_ecef
    }

    /// The field at ECEF position `r_ecef_m`, in ECEF, in T. Not finite
    /// at the center, `r = 0`.
    pub fn field_ecef_t<T: Float>(&self, r_ecef_m: &Vector3<T>) -> Vector3<T> {
        let axis = self.axis();
        let r2 = r_ecef_m.dot(r_ecef_m);
        let r = r2.sqrt();
        let along = axis.dot(r_ecef_m);
        // B₀ R³ (m̂ r² − 3 (m̂ · r) r) / r⁵
        let scale =
            T::from(self.equatorial_field_t * Float::powi(self.radius_m, 3)) / (r2 * r2 * r);
        (axis * r2 - r_ecef_m * (along * 3.0)) * scale
    }

    /// The field at geodetic position `lla` on `earth`, in that point's
    /// NED frame, in T.
    pub fn field_ned_t<T: Float>(&self, lla: &Lla<T>, earth: &EarthModel) -> Vector3<T> {
        let r_ecef_m = ecef_from_lla(lla, earth);
        dcm_ned_from_ecef(lla.lat_rad, lla.lon_rad) * self.field_ecef_t(&r_ecef_m)
    }

    /// `|B|` at ECEF position `r_ecef_m`, in T:
    /// `B₀ (R/r)³ √(1 + 3 sin² φₘ)`.
    pub fn magnitude_t<T: Float>(&self, r_ecef_m: &Vector3<T>) -> T {
        let r = r_ecef_m.dot(r_ecef_m).sqrt();
        let sin_lat = self.magnetic_latitude_rad(r_ecef_m).sin();
        T::from(self.equatorial_field_t)
            * (T::from(self.radius_m) / r).powi(3)
            * (sin_lat * sin_lat * 3.0 + 1.0).sqrt()
    }

    /// The magnetic latitude `φₘ` of ECEF position `r_ecef_m`, the angle
    /// above the magnetic equator, in rad.
    pub fn magnetic_latitude_rad<T: Float>(&self, r_ecef_m: &Vector3<T>) -> T {
        let along = self.axis().dot(r_ecef_m);
        let across = (r_ecef_m.dot(r_ecef_m) - along * along)
            .max(T::zero())
            .sqrt();
        along.atan2(across)
    }

    /// `|B|` on the reference sphere at magnetic latitude
    /// `magnetic_lat_rad`, in T: `B₀ √(1 + 3 sin² φₘ)`.
    pub fn surface_intensity_t<T: Float>(&self, magnetic_lat_rad: T) -> T {
        let sin_lat = magnetic_lat_rad.sin();
        T::from(self.equatorial_field_t) * (sin_lat * sin_lat * 3.0 + 1.0).sqrt()
    }

    /// The dipole's inclination at magnetic latitude `magnetic_lat_rad`,
    /// positive down: `tan I = 2 tan φₘ`, in rad.
    pub fn inclination_rad<T: Float>(&self, magnetic_lat_rad: T) -> T {
        let (sin_lat, cos_lat) = (magnetic_lat_rad.sin(), magnetic_lat_rad.cos());
        (sin_lat * 2.0).atan2(cos_lat)
    }

    fn axis<T: Float>(&self) -> Vector3<T> {
        let [x, y, z] = self.north_pole_ecef;
        Vector3::new(T::from(x), T::from(y), T::from(z))
    }
}

/// The elements of a field given in NED, as magnetic charts list them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldElements<T> {
    /// Horizontal intensity `H = √(X² + Y²)`, in T.
    pub horizontal_t: T,
    /// Total intensity `F = |B|`, in T.
    pub total_t: T,
    /// Inclination (dip) `I = atan2(Z, H)`, positive down, in rad.
    pub inclination_rad: T,
    /// Declination `D = atan2(Y, X)`, positive east of true north, in rad.
    pub declination_rad: T,
}

impl<T: Float> FieldElements<T> {
    /// The elements of `b_ned_t`, a field in a NED frame.
    pub fn from_ned(b_ned_t: &Vector3<T>) -> Self {
        let horizontal = b_ned_t.x.hypot(b_ned_t.y);
        Self {
            horizontal_t: horizontal,
            total_t: horizontal.hypot(b_ned_t.z),
            inclination_rad: b_ned_t.z.atan2(horizontal),
            declination_rad: b_ned_t.y.atan2(b_ned_t.x),
        }
    }
}
