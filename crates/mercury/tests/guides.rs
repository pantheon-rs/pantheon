//! Every page under `docs/` with a runnable Rust block, and the README, runs
//! as a doctest through the `guides` module in `lib.rs`, which lists the
//! pages by hand in `guide!(Name, "../path.md")` lines.

use std::collections::BTreeSet;
use std::path::Path;

/// Paths named by `guide!(..)` lines in `lib.rs`, relative to the crate root.
fn listed() -> BTreeSet<String> {
    include_str!("../src/lib.rs")
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("guide!("))
        .filter_map(|line| line.split('"').nth(1))
        .map(|path| path.trim_start_matches("../").to_owned())
        .collect()
}

/// Whether a page has a Rust code block that rustdoc would run.
fn has_runnable_rust(text: &str) -> bool {
    text.lines().map(str::trim_start).any(|line| {
        line.strip_prefix("```rust")
            .is_some_and(|attrs| !attrs.split(',').any(|a| a.trim() == "ignore"))
    })
}

fn markdown_pages(dir: &Path, root: &Path, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).expect("readable docs directory") {
        let path = entry.expect("readable entry").path();
        if path.is_dir() {
            markdown_pages(&path, root, out);
        } else if path.extension().is_some_and(|ext| ext == "md") {
            let text = std::fs::read_to_string(&path).expect("readable page");
            if has_runnable_rust(&text) {
                let rel = path.strip_prefix(root).expect("under the crate root");
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
}

#[test]
fn every_runnable_page_is_doctested() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut pages = vec!["README.md".to_owned()];
    markdown_pages(&root.join("docs"), root, &mut pages);
    let listed = listed();
    for page in pages {
        assert!(
            listed.contains(&page),
            "{page} has runnable Rust blocks but no guide!(..) line in src/lib.rs"
        );
    }
}

#[test]
fn every_listed_page_exists() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for page in listed() {
        assert!(root.join(&page).is_file(), "guide!(..) names missing {page}");
    }
}
