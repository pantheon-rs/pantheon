//! Every file in a `tests/<category>/` folder is declared as a module in that
//! folder's `main.rs`. Cargo only builds `main.rs` there, so an undeclared
//! test file would compile nowhere and silently never run.

use std::path::Path;

#[path = "../../../testing/layout.rs"]
mod layout;

#[test]
fn every_category_test_file_is_declared_in_its_main() {
    let missing = layout::undeclared(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests"));
    assert!(
        missing.is_empty(),
        "test files not declared in their main.rs: {missing:?}"
    );
}
