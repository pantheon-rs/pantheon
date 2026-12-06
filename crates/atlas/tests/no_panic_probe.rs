//! The `no-panic` check links nix/no-panic/src/main.rs, and covers only
//! what that probe calls. Every public function of atlas must appear in it
//! as a call, so a new entry point cannot skip the check.

use std::fs;
use std::path::Path;

/// Names of `pub fn` and `pub const fn` items in the `.rs` files under `dir`.
fn public_functions(dir: &Path, names: &mut Vec<String>) {
    for entry in fs::read_dir(dir).expect("readable source directory") {
        let path = entry.expect("readable entry").path();
        if path.is_dir() {
            public_functions(&path, names);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let source = fs::read_to_string(&path).expect("readable source file");
            for line in source.lines() {
                let line = line.trim_start();
                let rest = line
                    .strip_prefix("pub const fn ")
                    .or_else(|| line.strip_prefix("pub fn "));
                if let Some(rest) = rest {
                    let name: String = rest
                        .chars()
                        .take_while(|c| c.is_alphanumeric() || *c == '_')
                        .collect();
                    names.push(name);
                }
            }
        }
    }
}

#[test]
fn every_public_function_is_called_by_the_no_panic_probe() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let probe = fs::read_to_string(root.join("../../nix/no-panic/src/main.rs"))
        .expect("the no-panic probe");
    let mut names = Vec::new();
    public_functions(&root.join("src"), &mut names);
    assert!(names.len() > 40, "found only {names:?}");
    let missing: Vec<_> = names
        .iter()
        .filter(|name| !probe.contains(&format!("{name}(")))
        .collect();
    assert!(
        missing.is_empty(),
        "add calls to nix/no-panic/src/main.rs for {missing:?}"
    );
}
