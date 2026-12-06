//! Checks that every page under a crate's `docs/` with a runnable Rust
//! block, and its README, runs as a doctest through the `guides` module in
//! its `lib.rs`, which lists the pages by hand in
//! `guide!(Name, "../path.md")` lines.
//!
//! Each crate's `tests/guides.rs` includes this file with `#[path]`, so the
//! fence parser and its tests live in one place.

use std::collections::BTreeSet;
use std::path::Path;

/// Paths named by `guide!(..)` lines in `lib_rs`, relative to the crate root.
pub fn listed(lib_rs: &str) -> BTreeSet<String> {
    lib_rs
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("guide!("))
        .filter_map(|line| line.split('"').nth(1))
        .map(|path| path.trim_start_matches("../").to_owned())
        .collect()
}

/// The README and `docs/` pages under `root` that have a runnable Rust block
/// but no `guide!(..)` line in `lib_rs`.
pub fn unlisted(root: &Path, lib_rs: &str) -> Vec<String> {
    let mut pages = vec!["README.md".to_owned()];
    markdown_pages(&root.join("docs"), root, &mut pages);
    let listed = listed(lib_rs);
    pages.retain(|page| !listed.contains(page));
    pages
}

/// Pages named by `guide!(..)` lines in `lib_rs` that do not exist under
/// `root`.
pub fn missing(root: &Path, lib_rs: &str) -> Vec<String> {
    listed(lib_rs)
        .into_iter()
        .filter(|page| !root.join(page).is_file())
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

/// A code fence line: its character, its length and its info string.
fn fence(line: &str) -> Option<(char, usize, &str)> {
    let line = line.trim_start();
    let mark = line.chars().next().filter(|c| matches!(c, '`' | '~'))?;
    let len = line.chars().take_while(|&c| c == mark).count();
    // The mark is ASCII, so `len` characters are `len` bytes.
    (len >= 3).then(|| (mark, len, line[len..].trim()))
}

/// Whether a page has a code block that rustdoc would run. A block closes
/// only on a bare fence of its own character at least as long as the one
/// that opened it, as Markdown specifies.
fn has_runnable_rust(text: &str) -> bool {
    let mut open: Option<(char, usize)> = None;
    for (mark, len, info) in text.lines().filter_map(fence) {
        match open {
            Some((open_mark, open_len)) => {
                if mark == open_mark && len >= open_len && info.is_empty() {
                    open = None;
                }
            }
            None if runs_as_rust(info) => return true,
            None => open = Some((mark, len)),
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
fn runnable_fences() {
    for info in ["", "rust", "rust,no_run", "should_panic", "edition2021"] {
        assert!(runs_as_rust(info), "{info:?} runs");
    }
    for info in ["rust,ignore", "ignore", "text", "bash", "rustc", "toml"] {
        assert!(!runs_as_rust(info), "{info:?} does not run");
    }
    assert!(!has_runnable_rust("```text\n```\n```bash\n```\n"));
    assert!(has_runnable_rust("```text\n```\n```\nlet x = 1;\n```\n"));
    // Longer fences and tildes open blocks rustdoc runs too.
    assert!(has_runnable_rust("````rust\nlet x = 1;\n````\n"));
    assert!(has_runnable_rust("~~~\nlet x = 1;\n~~~\n"));
    // A shorter or different fence inside a block does not close it, so the
    // untagged fence quoted in this text block is not a runnable block.
    assert!(!has_runnable_rust("````text\n```\nlet x = 1;\n```\n````\n"));
    assert!(!has_runnable_rust("~~~text\n```\nlet x = 1;\n```\n~~~\n"));
    // A fence with an info string never closes a block.
    assert!(!has_runnable_rust("```text\n```rust\n```\n"));
}

#[test]
fn guide_lines() {
    let lib_rs = "mod guides {\n    guide!(Readme, \"../README.md\");\n    guide!(Scalar, \"../docs/guide/scalar.md\");\n}\n";
    assert_eq!(
        listed(lib_rs).into_iter().collect::<Vec<_>>(),
        ["README.md", "docs/guide/scalar.md"]
    );
}
