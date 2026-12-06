//! Every page under `docs/` with a runnable Rust block, and the README, runs
//! as a doctest through the `guides` module in `lib.rs`.

use std::path::Path;

#[path = "../../../testing/guides.rs"]
mod guides;

const LIB_RS: &str = include_str!("../src/lib.rs");

#[test]
fn every_runnable_page_is_doctested() {
    let unlisted = guides::unlisted(Path::new(env!("CARGO_MANIFEST_DIR")), LIB_RS);
    assert!(
        unlisted.is_empty(),
        "{unlisted:?} have runnable Rust blocks but no guide!(..) line in src/lib.rs"
    );
}

#[test]
fn every_listed_page_exists() {
    let missing = guides::missing(Path::new(env!("CARGO_MANIFEST_DIR")), LIB_RS);
    assert!(missing.is_empty(), "guide!(..) names missing {missing:?}");
}
