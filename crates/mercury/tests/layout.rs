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

/// The workspace denies `unsafe_code`; only the module that calls CasADi's
/// generated-code ABI may allow it, so every other `unsafe` is a lint error.
/// Every cargo target is scanned. Outside the library, a test that sets `CC`
/// and a bench with a counting global allocator need it too; this file is
/// listed because its own test cases spell the allowance.
#[test]
fn only_the_compiled_abi_allows_unsafe_code() {
    const ALLOWED: &[&str] = &[
        "src/symbolic/compiled.rs",
        "tests/compile_failure.rs",
        "benches/linalg_f64.rs",
        "tests/layout.rs",
    ];
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut stack: Vec<_> = ["src", "tests", "benches", "examples"]
        .iter()
        .map(|dir| root.join(dir))
        .filter(|dir| dir.is_dir())
        .collect();
    let mut offenders = Vec::new();
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let relative = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let text =
                fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {relative}: {e}"));
            if allows_unsafe_code(&text) && !ALLOWED.contains(&relative.as_str()) {
                offenders.push(relative);
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "{offenders:?} allow unsafe_code; keep unsafe in src/symbolic/compiled.rs behind a safe API"
    );
}

/// Whether source text has an `allow` or `expect` lint attribute naming
/// `unsafe_code`, in any spelling: listed with other lints, spaced, or
/// inside `cfg_attr`.
fn allows_unsafe_code(text: &str) -> bool {
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    compact.match_indices("unsafe_code").any(|(at, _)| {
        let before = &compact[..at];
        before.rfind('(').is_some_and(|open| {
            let head = &before[..open];
            let lint = &head[head
                .rfind(|c: char| !c.is_alphanumeric() && c != '_')
                .map_or(0, |i| i + 1)..];
            let list = &before[open + 1..];
            matches!(lint, "allow" | "expect") && !list.contains(')')
        })
    })
}

#[test]
fn unsafe_code_allowances_are_recognized_in_every_spelling() {
    for allowed in [
        "#![allow(unsafe_code)]",
        "#![allow(dead_code, unsafe_code)]",
        "#[allow( unsafe_code )]",
        "#![expect(unsafe_code)]",
        "#![cfg_attr(test, allow(unsafe_code))]",
    ] {
        assert!(allows_unsafe_code(allowed), "{allowed}");
    }
    for denied in [
        "#![deny(unsafe_code)]",
        "#![forbid(unsafe_code)]",
        "#![allow(dead_code)] fn f() { deny(unsafe_code) }",
    ] {
        assert!(!allows_unsafe_code(denied), "{denied}");
    }
}
