//! Its own test binary: it sets `CC`, which would race with other tests that
//! compile concurrently.
#![allow(unsafe_code)]

use mercury::{Error, Function};

#[test]
fn compile_reports_a_missing_compiler() {
    let f = Function::trace("f", &[("x", 1)], &["y"], |x| vec![vec![x[0][0]]]).unwrap();
    // SAFETY: the only test in this process, so nothing reads the
    // environment concurrently.
    unsafe { std::env::set_var("CC", "/nonexistent/cc") };
    let err = f.compile().unwrap_err();
    assert!(
        matches!(&err, Error::Compile(m) if m.contains("/nonexistent/cc")),
        "{err}"
    );
}
