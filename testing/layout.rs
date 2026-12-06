//! Checks that every file in a crate's `tests/<category>/` folder is
//! declared as a module in that folder's `main.rs`. Cargo only builds
//! `main.rs` there, so an undeclared test file would compile nowhere and
//! silently never run.
//!
//! Each crate's `tests/layout.rs` includes this file with `#[path]`, so the
//! parser and its tests live in one place.

use std::fs;
use std::path::Path;

/// Test files under `tests` that their category's `main.rs` does not
/// declare, relative to `tests`.
pub fn undeclared(tests: &Path) -> Vec<String> {
    let mut missing = Vec::new();
    for category in fs::read_dir(tests).expect("readable tests directory") {
        let dir = category.expect("readable entry").path();
        if !dir.is_dir() {
            continue;
        }
        let main = fs::read_to_string(dir.join("main.rs")).unwrap_or_default();
        for file in fs::read_dir(&dir).expect("readable category directory") {
            let path = file.expect("readable entry").path();
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let is_rs = path.extension().is_some_and(|e| e == "rs");
            if is_rs && stem != "main" && !declares_module(&main, stem) {
                let rel = path.strip_prefix(tests).expect("under tests");
                missing.push(rel.display().to_string());
            }
        }
    }
    missing
}

/// Whether `source` declares `mod name;` outside a comment, with any
/// visibility and spacing.
pub fn declares_module(source: &str, name: &str) -> bool {
    let code = strip_comments(source).replace(';', " ; ");
    let tokens: Vec<&str> = code.split_whitespace().collect();
    tokens.windows(3).any(|w| w == ["mod", name, ";"])
}

/// Source text with `//` and `/* */` comments removed.
pub fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if let Some(after) = rest.strip_prefix("//") {
            rest = after.find('\n').map_or("", |i| &after[i..]);
        } else if let Some(after) = rest.strip_prefix("/*") {
            rest = after.find("*/").map_or("", |i| &after[i + 2..]);
            out.push(' ');
        } else {
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

#[test]
fn module_declarations() {
    for declared in [
        "mod quaternion;",
        "pub mod quaternion;",
        "pub(crate) mod quaternion ;",
        "mod rotation;\nmod quaternion; // the Hamilton product",
    ] {
        assert!(declares_module(declared, "quaternion"), "{declared}");
    }
    for undeclared in [
        "",
        "// mod quaternion;",
        "/* mod quaternion; */",
        "/*\nmod quaternion;\n*/",
        "mod quaternions;",
        "mod quaternion { }",
    ] {
        assert!(!declares_module(undeclared, "quaternion"), "{undeclared}");
    }
}
