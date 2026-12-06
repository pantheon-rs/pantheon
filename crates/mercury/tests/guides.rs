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

/// Whether rustdoc would compile and run a fenced block with this info
/// string: no tokens, or only Rust attributes and no `ignore`.
fn runs_as_rust(info: &str) -> bool {
    let mut tokens = info
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty());
    tokens.all(|t| {
        matches!(
            t,
            "rust" | "no_run" | "should_panic" | "compile_fail" | "test_harness"
        ) || t.starts_with("edition")
    })
}

/// Whether a page has a code block that rustdoc would run.
fn has_runnable_rust(text: &str) -> bool {
    let mut in_block = false;
    for line in text.lines().map(str::trim_start) {
        if let Some(info) = line.strip_prefix("```") {
            if in_block {
                in_block = false;
            } else if runs_as_rust(info) {
                return true;
            } else {
                in_block = true;
            }
        }
    }
    false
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
        assert!(
            root.join(&page).is_file(),
            "guide!(..) names missing {page}"
        );
    }
}

#[test]
fn runnable_fences() {
    for info in ["", "rust", "rust,no_run", "should_panic", "edition2021"] {
        assert!(runs_as_rust(info), "{info:?} runs");
    }
    for info in ["rust,ignore", "ignore", "text", "bash", "rustc", "toml"] {
        assert!(!runs_as_rust(info), "{info:?} does not run");
    }
    assert!(!has_runnable_rust("```text\n```\n```bash\n```\n"));
    assert!(has_runnable_rust("```text\n```\n```\nlet x = 1;\n```\n"));
}
