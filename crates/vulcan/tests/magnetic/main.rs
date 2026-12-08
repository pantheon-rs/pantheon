//! The geomagnetic field: WMM2025 against NOAA's published test values,
//! IGRF-14 against ppigrf, the dipole against its closed forms and the
//! C++ Vulcan's cases, and all of it traced through Mercury.

mod dipole;
mod models;
mod ppigrf_reference;
mod traced;
mod wmm_test_values;
