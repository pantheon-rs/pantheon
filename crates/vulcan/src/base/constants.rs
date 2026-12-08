//! Physical constants, each in one place with its source.
//!
//! A constant is SI unless its name says otherwise, and carries its unit in
//! its name. The Earth's ellipsoids, with their own `GM` and rotation rate,
//! are [`earth`](crate::earth); the constants here are those that are not
//! a property of one ellipsoid.

/// The Earth's gravity field, from EGM2008.
///
/// Source: Pavlis, Holmes, Kenyon and Factor, "The development and
/// evaluation of the Earth Gravitational Model 2008 (EGM2008)", J. Geophys.
/// Res. 117 (2012), tide-free coefficients `EGM2008_to2190_TideFree`; the
/// IERS Conventions (2010), chapter 6, adopt the model. Spherical-harmonic
/// coefficients are fully normalized and only valid with the model's own
/// `GM` and reference radius below, which differ from WGS 84's.
pub mod earth {
    /// EGM2008 gravitational parameter `GM`, in m³/s².
    pub const EGM2008_GM_M3PS2: f64 = 3.986_004_415e14;
    /// EGM2008 reference radius, in m.
    pub const EGM2008_RADIUS_M: f64 = 6_378_136.3;
    /// EGM2008 fully normalized zonal coefficient `C̄₂₀` (tide-free).
    pub const EGM2008_C20: f64 = -0.484_165_143_790_815e-3;
    /// EGM2008 fully normalized zonal coefficient `C̄₃₀`.
    pub const EGM2008_C30: f64 = 0.957_161_207_093_473e-6;
    /// EGM2008 fully normalized zonal coefficient `C̄₄₀`.
    pub const EGM2008_C40: f64 = 0.539_965_866_638_991e-6;
    /// EGM2008 unnormalized `J₂ = -√5 C̄₂₀`.
    pub const EGM2008_J2: f64 = 1.082_626_173_852_222_7e-3;
    /// EGM2008 unnormalized `J₃ = -√7 C̄₃₀`.
    pub const EGM2008_J3: f64 = -2.532_410_518_567_722_5e-6;
    /// EGM2008 unnormalized `J₄ = -3 C̄₄₀`.
    pub const EGM2008_J4: f64 = -1.619_897_599_916_973_1e-6;
}

/// The Sun.
pub mod sun {
    /// The astronomical unit, in m: exact by IAU 2012 Resolution B2.
    pub const AU_M: f64 = 149_597_870_700.0;
    /// Nominal solar gravitational parameter `GM☉`, in m³/s²: exact by IAU
    /// 2015 Resolution B3.
    pub const GM_M3PS2: f64 = 1.327_124_4e20;
    /// Nominal solar radius, in m: exact by IAU 2015 Resolution B3.
    pub const RADIUS_M: f64 = 6.957e8;
}

/// The Moon.
pub mod moon {
    /// Lunar gravitational parameter, in m³/s², from the JPL planetary
    /// ephemeris DE430 (Folkner et al., IPN Progress Report 42-196, 2014).
    pub const GM_M3PS2: f64 = 4.902_800_066e12;
    /// Mean radius, in m (IAU WGCCRE report 2015, Archinal et al. 2018).
    pub const RADIUS_M: f64 = 1_737_400.0;
    /// Mean Earth-Moon distance, in m: the semi-major axis of the lunar
    /// orbit, a nominal value for scaling and eclipse geometry only.
    pub const MEAN_DISTANCE_M: f64 = 384_400_000.0;
}

/// Fundamental physical constants, CODATA 2018 (Tiesinga et al., Rev. Mod.
/// Phys. 93, 025010, 2021). Those fixed by the 2019 SI are exact.
pub mod physics {
    /// Speed of light in vacuum, in m/s: exact.
    pub const C_MPS: f64 = 299_792_458.0;
    /// Newtonian constant of gravitation, in m³/(kg s²).
    pub const G_M3PKGS2: f64 = 6.674_30e-11;
    /// Boltzmann constant, in J/K: exact.
    pub const BOLTZMANN_JPK: f64 = 1.380_649e-23;
    /// Avogadro constant, in 1/mol: exact.
    pub const AVOGADRO_PMOL: f64 = 6.022_140_76e23;
    /// Molar gas constant `N_A k`, in J/(mol K): exact.
    pub const GAS_CONSTANT_JPMOLK: f64 = 8.314_462_618_153_24;
    /// Stefan-Boltzmann constant, in W/(m² K⁴).
    pub const STEFAN_BOLTZMANN_WPM2K4: f64 = 5.670_374_419e-8;
    /// Standard acceleration of gravity, in m/s²: exact by the 3rd CGPM
    /// (1901).
    pub const G0_MPS2: f64 = 9.806_65;
    /// The von Kármán constant `κ` of the logarithmic wind profile.
    ///
    /// Measured values cluster at 0.40 to 0.41 (Högström, "Review of some basic
    /// characteristics of the atmospheric surface layer", Boundary-Layer
    /// Meteorology 78, 1996); 0.41 is the value of most engineering wind
    /// models.
    pub const VON_KARMAN: f64 = 0.41;
}

/// The U.S. Standard Atmosphere, 1976 (NOAA-S/T 76-1562).
///
/// Its sea-level state and the constants it defines. Its gas constant is
/// the 1976 value `R* = 8.31432 J/(mol K)`, not CODATA's, so its tables
/// reproduce.
pub mod atmosphere {
    /// Sea-level temperature `T₀`, in K.
    pub const T0_K: f64 = 288.15;
    /// Sea-level pressure `P₀`, in Pa.
    pub const P0_PA: f64 = 101_325.0;
    /// Sea-level density `ρ₀`, in kg/m³, as tabulated.
    pub const RHO0_KGPM3: f64 = 1.225;
    /// Temperature lapse rate of the troposphere, in K/m.
    pub const LAPSE_RATE_KPM: f64 = 0.0065;
    /// Geopotential altitude of the tropopause, in m.
    pub const TROPOPAUSE_M: f64 = 11_000.0;
    /// Sea-level molar mass of air `M₀`, in kg/mol.
    pub const MOLAR_MASS_KGPMOL: f64 = 0.028_964_4;
    /// The 1976 gas constant `R*`, in J/(mol K).
    pub const GAS_CONSTANT_JPMOLK: f64 = 8.314_32;
    /// Specific gas constant of air `R* / M₀`, in J/(kg K).
    pub const R_AIR_JPKGK: f64 = GAS_CONSTANT_JPMOLK / MOLAR_MASS_KGPMOL;
    /// Ratio of specific heats of air `γ`.
    pub const GAMMA: f64 = 1.4;
    /// Effective Earth radius `r₀` of the geopotential altitude, in m.
    pub const EARTH_RADIUS_M: f64 = 6_356_766.0;
}

/// Time epochs and scale offsets. Sources: the IAU SOFA library's `sofam.h`
/// and IERS Conventions (2010), chapter 10; the GPS epoch from IS-GPS-200.
pub mod time {
    /// Julian date of J2000.0, 2000-01-01 12:00:00 TT.
    pub const JD_J2000: f64 = 2_451_545.0;
    /// Julian date of the modified Julian date's zero: `JD = MJD + 2400000.5`.
    pub const JD_MJD_ZERO: f64 = 2_400_000.5;
    /// Modified Julian date of J2000.0.
    pub const MJD_J2000: f64 = 51_544.5;
    /// Julian date of the GPS epoch, 1980-01-06 00:00:00 UTC.
    pub const JD_GPS_EPOCH: f64 = 2_444_244.5;
    /// Julian date of the Unix epoch, 1970-01-01 00:00:00 UTC.
    pub const JD_UNIX_EPOCH: f64 = 2_440_587.5;
    /// `TT - TAI`, in s: exact.
    pub const TT_MINUS_TAI_S: f64 = 32.184;
    /// `TAI - GPS`, in s: exact.
    pub const TAI_MINUS_GPS_S: f64 = 19.0;
    /// Seconds per day.
    pub const SECONDS_PER_DAY: f64 = 86_400.0;
    /// Days per Julian year.
    pub const DAYS_PER_JULIAN_YEAR: f64 = 365.25;
    /// Days per Julian century.
    pub const DAYS_PER_JULIAN_CENTURY: f64 = 36_525.0;
    /// Seconds per Julian century.
    pub const SECONDS_PER_JULIAN_CENTURY: f64 = SECONDS_PER_DAY * DAYS_PER_JULIAN_CENTURY;
    /// Seconds per GPS week.
    pub const SECONDS_PER_WEEK: f64 = 604_800.0;
}
