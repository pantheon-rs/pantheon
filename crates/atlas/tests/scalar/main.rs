//! Integration tests: the `Float` contract on `f64`, the branch-free
//! logic written over it, and integer-nanosecond `Time`. Mercury's tests check that the traced lane agrees.
//!
//! One test binary per source category, as in Mercury: every file here is a
//! module of this `main.rs`.

mod float;
mod logic;
mod time;
