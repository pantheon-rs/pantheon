//! Every file in a `tests/<category>/` folder is declared as a module in that
//! folder's `main.rs`. Cargo only builds `main.rs` there, so an undeclared
//! test file would compile nowhere and silently never run.

use std::fs;
use std::path::Path;

#[test]
fn every_category_test_file_is_declared_in_its_main() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut missing = Vec::new();
    for category in fs::read_dir(&tests).unwrap() {
        let dir = category.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        let main = fs::read_to_string(dir.join("main.rs")).unwrap_or_default();
        for file in fs::read_dir(&dir).unwrap() {
            let path = file.unwrap().path();
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let is_rs = path.extension().is_some_and(|e| e == "rs");
            if is_rs && stem != "main" && !main.contains(&format!("mod {stem};")) {
                missing.push(path.strip_prefix(&tests).unwrap().display().to_string());
            }
        }
    }
    assert!(
        missing.is_empty(),
        "test files not declared in their main.rs: {missing:?}"
    );
}
