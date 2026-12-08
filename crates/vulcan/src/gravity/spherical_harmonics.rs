//! Spherical-harmonic gravity by the normalized Cunningham recursion.

use atlas::Float;
use atlas::linalg::Vector3;

use super::{egm96, egm2008};

/// Gravity from a fully normalized spherical-harmonic expansion,
/// truncated at [`degree`](Self::degree):
///
/// `U = -GM / R Σₙ Σₘ (C̄ₙₘ V̄ₙₘ + S̄ₙₘ W̄ₙₘ)`,
///
/// with `V̄ₙₘ + i W̄ₙₘ = (R / r)ⁿ⁺¹ P̄ₙₘ(sin φ) e^{imλ}` and `P̄ₙₘ` the
/// fully normalized associated Legendre functions (no Condon-Shortley
/// phase), so `C̄₀₀ = 1` gives `-GM / r`.
///
/// `V̄` and `W̄` come from Cunningham's recursion in Cartesian
/// coordinates, written for normalized terms, and the acceleration from
/// the same terms one degree up (Montenbruck & Gill, *Satellite Orbits*,
/// §3.2.4–3.2.5, with each recursion coefficient scaled by the ratio of
/// normalization factors). Nothing divides by `cos φ`: the model is
/// finite, with finite derivatives, over the poles. Normalized terms stay
/// near 1, so any degree is safe from overflow.
///
/// The tables are `C̄ₙₘ` and `S̄ₙₘ` row by row, `C̄ₙₘ` at
/// `n (n + 1) / 2 + m`, as in [`egm2008`] and [`egm96`];
/// [`new`](Self::new) checks that they reach the degree. The loops run
/// over `degree`, a count rather than a value, so the model traces.
///
/// Like every gravity model here it is singular at the center: `r = 0`
/// gives NaN, not a value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphericalHarmonics<'a> {
    gm_m3ps2: f64,
    radius_m: f64,
    degree: usize,
    c: &'a [f64],
    s: &'a [f64],
}

/// Why [`SphericalHarmonics::new`] refused its tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HarmonicsError {
    /// `c` and `s` have different lengths.
    MismatchedTables {
        /// Length of `c`.
        c: usize,
        /// Length of `s`.
        s: usize,
    },
    /// The tables end before the last term of the degree,
    /// `degree (degree + 3) / 2`.
    TablesTooShort {
        /// Terms the degree needs, `(degree + 1)(degree + 2) / 2`.
        needed: usize,
        /// Terms the tables hold.
        len: usize,
    },
}

impl<'a> SphericalHarmonics<'a> {
    /// The expansion of gravitational parameter `gm_m3ps2` (m³/s²) and
    /// reference radius `radius_m` (m), summed to `degree` and order, from
    /// the row-by-row tables `c` and `s`.
    ///
    /// # Errors
    /// [`HarmonicsError::MismatchedTables`] if `c` and `s` differ in
    /// length; [`HarmonicsError::TablesTooShort`] if they hold fewer than
    /// the `(degree + 1)(degree + 2) / 2` terms the degree needs,
    /// including a degree so large that count overflows.
    pub const fn new(
        gm_m3ps2: f64,
        radius_m: f64,
        degree: usize,
        c: &'a [f64],
        s: &'a [f64],
    ) -> Result<Self, HarmonicsError> {
        if c.len() != s.len() {
            return Err(HarmonicsError::MismatchedTables {
                c: c.len(),
                s: s.len(),
            });
        }
        let needed = match (degree.checked_add(1), degree.checked_add(2)) {
            (Some(rows), Some(next)) => match rows.checked_mul(next) {
                Some(twice) => twice / 2,
                None => usize::MAX,
            },
            _ => usize::MAX,
        };
        if needed > c.len() {
            return Err(HarmonicsError::TablesTooShort {
                needed,
                len: c.len(),
            });
        }
        Ok(Self {
            gm_m3ps2,
            radius_m,
            degree,
            c,
            s,
        })
    }

    /// Gravitational parameter `GM`, in m³/s².
    pub const fn gm_m3ps2(&self) -> f64 {
        self.gm_m3ps2
    }

    /// Reference radius `R` of the coefficients, in m.
    pub const fn radius_m(&self) -> f64 {
        self.radius_m
    }

    /// The highest degree (and order) summed.
    pub const fn degree(&self) -> usize {
        self.degree
    }
}

impl SphericalHarmonics<'static> {
    /// EGM2008 (tide-free) to degree and order 70.
    pub const EGM2008: Self = Self {
        gm_m3ps2: egm2008::GM_M3PS2,
        radius_m: egm2008::RADIUS_M,
        degree: egm2008::DEGREE,
        c: &egm2008::C,
        s: &egm2008::S,
    };

    /// EGM96 (tide-free) to degree and order 70.
    pub const EGM96: Self = Self {
        gm_m3ps2: egm96::GM_M3PS2,
        radius_m: egm96::RADIUS_M,
        degree: egm96::DEGREE,
        c: &egm96::C,
        s: &egm96::S,
    };
}

impl SphericalHarmonics<'_> {
    /// The same model summed to `degree` and order at most (no further
    /// than it already goes). The cost grows as `degree²`.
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

    /// Gravitational acceleration at ECEF position `r_ecef_m`, in m/s².
    ///
    /// Per term, with `f` the ratios of normalization factors below
    /// (Montenbruck & Gill eqs. 3.33 and 3.32, normalized):
    ///
    /// - `ẍ += -f₁ C̄ₙ₀ V̄ₙ₊₁,₁` for `m = 0`, else
    ///   `½ (-f₁ (C̄ V̄ + S̄ W̄)ₙ₊₁,ₘ₊₁ + f₂ (C̄ V̄ + S̄ W̄)ₙ₊₁,ₘ₋₁)`;
    /// - `ÿ += -f₁ C̄ₙ₀ W̄ₙ₊₁,₁` for `m = 0`, else
    ///   `½ (-f₁ (C̄ W̄ - S̄ V̄)ₙ₊₁,ₘ₊₁ - f₂ (C̄ W̄ - S̄ V̄)ₙ₊₁,ₘ₋₁)`;
    /// - `z̈ += -f₃ (C̄ V̄ + S̄ W̄)ₙ₊₁,ₘ`;
    ///
    /// all times `GM / R²`, where
    /// `f₁ = √((2 - δₘ₀) / 2 · (2n + 1) / (2n + 3) · (n + m + 1)(n + m + 2))`,
    /// `f₂ = √((2 - δₘ₀) / (2 - δₘ₁) · (2n + 1) / (2n + 3) · (n - m + 1)(n - m + 2))`,
    /// `f₃ = √((2n + 1) / (2n + 3) · (n + m + 1)(n - m + 1))`.
    pub fn acceleration_mps2<T: Float>(&self, r_ecef_m: &Vector3<T>) -> Vector3<T> {
        let terms = Terms::new(r_ecef_m, self.radius_m);
        let (mut ax, mut ay, mut az) = (T::zero(), T::zero(), T::zero());
        // Columns m - 1, m and m + 1 of V̄ and W̄, from the degree on the
        // diagonal; each is walked up to degree + 1 alongside n.
        let mut sectoral = Sectoral::new(&terms);
        let mut below = sectoral.column(); // m - 1; unused for m = 0
        let mut here = sectoral.column();
        let mut above = sectoral.next().column();
        for m in 0..=self.degree {
            let mf = count(m);
            // Bring each column to degree m + 1 = n + 1 for n = m.
            let mut lower = below;
            if m > 0 {
                lower.advance(&terms);
                lower.advance(&terms);
            }
            let mut same = here;
            same.advance(&terms);
            let mut upper = above;
            for n in m..=self.degree {
                let nf = count(n);
                let (c, s) = self.coefficients(n, m);
                let ratio = (2.0 * nf + 1.0) / (2.0 * nf + 3.0);
                let f3 = (ratio * (nf + mf + 1.0) * (nf - mf + 1.0)).sqrt();
                az -= (same.v * c + same.w * s) * f3;
                if m == 0 {
                    let f1 = (0.5 * ratio * (nf + 1.0) * (nf + 2.0)).sqrt();
                    ax -= upper.v * (c * f1);
                    ay -= upper.w * (c * f1);
                } else {
                    let f1 = (ratio * (nf + mf + 1.0) * (nf + mf + 2.0)).sqrt();
                    let delta = if m == 1 { 2.0 } else { 1.0 };
                    let f2 = (delta * ratio * (nf - mf + 1.0) * (nf - mf + 2.0)).sqrt();
                    ax += ((upper.v * c + upper.w * s) * -f1 + (lower.v * c + lower.w * s) * f2)
                        * 0.5;
                    ay += ((upper.w * c - upper.v * s) * -f1 - (lower.w * c - lower.v * s) * f2)
                        * 0.5;
                }
                lower.advance(&terms);
                same.advance(&terms);
                upper.advance(&terms);
            }
            below = here;
            here = above;
            above = sectoral.next().column();
        }
        let scale = T::from(self.gm_m3ps2 / (self.radius_m * self.radius_m));
        Vector3::new(ax, ay, az) * scale
    }

    /// Gravitational potential at ECEF position `r_ecef_m`, in m²/s².
    pub fn potential_m2ps2<T: Float>(&self, r_ecef_m: &Vector3<T>) -> T {
        let terms = Terms::new(r_ecef_m, self.radius_m);
        let mut sum = T::zero();
        let mut sectoral = Sectoral::new(&terms);
        for m in 0..=self.degree {
            let mut column = sectoral.column();
            for n in m..=self.degree {
                let (c, s) = self.coefficients(n, m);
                sum += column.v * c + column.w * s;
                column.advance(&terms);
            }
            sectoral.next();
        }
        sum * (-self.gm_m3ps2 / self.radius_m)
    }

    /// `(C̄ₙₘ, S̄ₙₘ)`. [`new`](Self::new) keeps the index inside the
    /// tables; the fallback to zero only spares a panic path.
    fn coefficients(&self, n: usize, m: usize) -> (f64, f64) {
        let i = n * (n + 1) / 2 + m;
        (
            self.c.get(i).copied().unwrap_or(0.0),
            self.s.get(i).copied().unwrap_or(0.0),
        )
    }
}

/// A degree or order as a float; degrees are far below 2^52.
#[allow(clippy::cast_precision_loss)]
const fn count(n: usize) -> f64 {
    n as f64
}

/// The scaled position the recursions run on.
struct Terms<T> {
    /// `x R / r²`, `y R / r²`, `z R / r²`.
    x: T,
    y: T,
    z: T,
    /// `R² / r²`.
    rho: T,
    /// `V̄₀₀ = R / r`.
    v00: T,
}

impl<T: Float> Terms<T> {
    fn new(r_m: &Vector3<T>, radius_m: f64) -> Self {
        let r2 = r_m.dot(r_m);
        let k = T::from(radius_m) / r2;
        Self {
            x: r_m.x * k,
            y: r_m.y * k,
            z: r_m.z * k,
            rho: k * k * r2,
            v00: k * r2.sqrt(),
        }
    }
}

/// `V̄ₘₘ` and `W̄ₘₘ` on the diagonal, one order at a time:
/// `V̄ₘₘ = sₘ (x V̄ₘ₋₁ - y W̄ₘ₋₁)`, `W̄ₘₘ = sₘ (x W̄ₘ₋₁ + y V̄ₘ₋₁)`, with
/// `s₁ = √3` and `sₘ = √((2m + 1) / 2m)` after.
struct Sectoral<'t, T> {
    terms: &'t Terms<T>,
    m: usize,
    v: T,
    w: T,
}

impl<'t, T: Float> Sectoral<'t, T> {
    fn new(terms: &'t Terms<T>) -> Self {
        Self {
            terms,
            m: 0,
            v: terms.v00,
            w: T::zero(),
        }
    }

    /// Steps to the next order; returns `self` for chaining.
    fn next(&mut self) -> &mut Self {
        self.m += 1;
        let m = count(self.m);
        let scale = if self.m == 1 {
            3.0_f64.sqrt()
        } else {
            ((2.0 * m + 1.0) / (2.0 * m)).sqrt()
        };
        let t = self.terms;
        let v = (t.x * self.v - t.y * self.w) * scale;
        let w = (t.x * self.w + t.y * self.v) * scale;
        self.v = v;
        self.w = w;
        self
    }

    /// Column `m` of `V̄` and `W̄`, at degree `m`.
    fn column(&self) -> Column<T> {
        Column {
            m: self.m,
            n: self.m,
            v: self.v,
            w: self.w,
            v_prev: T::zero(),
            w_prev: T::zero(),
        }
    }
}

/// One column (order `m`) of `V̄` and `W̄`, at degree `n`, walked up by
/// `V̄ₙₘ = Aₙₘ z V̄ₙ₋₁,ₘ - Bₙₘ ρ V̄ₙ₋₂,ₘ` (and the same for `W̄`), with
/// `Aₙₘ = √((2n - 1)(2n + 1) / ((n - m)(n + m)))` and
/// `Bₙₘ = √((2n + 1)(n + m - 1)(n - m - 1) / ((2n - 3)(n + m)(n - m)))`.
#[derive(Clone, Copy)]
struct Column<T> {
    m: usize,
    n: usize,
    v: T,
    w: T,
    v_prev: T,
    w_prev: T,
}

impl<T: Float> Column<T> {
    fn advance(&mut self, terms: &Terms<T>) {
        self.n += 1;
        let (nf, mf) = (count(self.n), count(self.m));
        let up = ((2.0 * nf - 1.0) * (2.0 * nf + 1.0) / ((nf - mf) * (nf + mf))).sqrt();
        // B is zero one step above the diagonal, where V̄ₙ₋₂,ₘ is not
        // defined; the stored zero is never weighed.
        let back = if self.n == self.m + 1 {
            0.0
        } else {
            ((2.0 * nf + 1.0) * (nf + mf - 1.0) * (nf - mf - 1.0)
                / ((2.0 * nf - 3.0) * (nf + mf) * (nf - mf)))
                .sqrt()
        };
        let v = terms.z * self.v * up - terms.rho * self.v_prev * back;
        let w = terms.z * self.w * up - terms.rho * self.w_prev * back;
        self.v_prev = self.v;
        self.w_prev = self.w;
        self.v = v;
        self.w = w;
    }
}
