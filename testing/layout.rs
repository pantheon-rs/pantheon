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

/// Whether `source` declares `mod name;` in code, not in a comment or a
/// string, with any visibility and spacing.
pub fn declares_module(source: &str, name: &str) -> bool {
    let code = code_only(source).replace(';', " ; ");
    let tokens: Vec<&str> = code.split_whitespace().collect();
    tokens.windows(3).any(|w| w == ["mod", name, ";"])
}

/// Source text with comments and the contents of string and character
/// literals replaced by spaces, so only code is left. Block comments nest,
/// as in Rust; raw strings may use any number of `#`.
pub fn code_only(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let skipped = if rest.starts_with("//") {
            rest.find('\n').unwrap_or(rest.len())
        } else if rest.starts_with("/*") {
            block_comment_len(rest)
        } else if let Some(len) = raw_string_len(rest) {
            len
        } else if c == '"' {
            quoted_len(rest, '"')
        } else if c == '\'' {
            char_literal_len(rest).unwrap_or(0)
        } else {
            0
        };
        if skipped == 0 {
            out.push(c);
            rest = &rest[c.len_utf8()..];
        } else {
            out.push(' ');
            rest = &rest[skipped..];
        }
    }
    out
}

/// Bytes in the block comment at the start of `text`, nested ones
/// included; the rest of the text if it never closes.
fn block_comment_len(text: &str) -> usize {
    let mut depth = 0_usize;
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        match bytes.get(i..i + 2) {
            Some(b"/*") => {
                depth += 1;
                i += 2;
            }
            Some(b"*/") => {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    return i;
                }
            }
            _ => i += 1,
        }
    }
    text.len()
}

/// Bytes in the raw string literal (`r"…"`, `r#"…"#`, `br"…"`) at the start
/// of `text`, if one starts there.
fn raw_string_len(text: &str) -> Option<usize> {
    let body = text.strip_prefix("br").or_else(|| text.strip_prefix('r'))?;
    let hashes = body.bytes().take_while(|&b| b == b'#').count();
    let after = body[hashes..].strip_prefix('"')?;
    let close = format!("\"{}", "#".repeat(hashes));
    let end = after.find(&close).map_or(after.len(), |i| i + close.len());
    Some(text.len() - after.len() + end)
}

/// Bytes in the `quote`-delimited literal at the start of `text`, escapes
/// included; the rest of the text if it never closes.
fn quoted_len(text: &str, quote: char) -> usize {
    let mut chars = text.char_indices().skip(1);
    while let Some((i, c)) = chars.next() {
        if c == '\\' {
            chars.next();
        } else if c == quote {
            return i + c.len_utf8();
        }
    }
    text.len()
}

/// Bytes in the character literal at the start of `text`, or `None` for a
/// lifetime or label such as `'a`.
fn char_literal_len(text: &str) -> Option<usize> {
    let mut chars = text.chars().skip(1);
    let first = chars.next()?;
    if first == '\\' {
        return Some(quoted_len(text, '\''));
    }
    (chars.next() == Some('\'')).then(|| 2 + first.len_utf8())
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
        "/* outer /* inner */\nmod quaternion;\n*/",
        "const EXAMPLE: &str = \" mod quaternion; \";",
        "const EXAMPLE: &str = \"\\\" mod quaternion; \";",
        "const EXAMPLE: &str = r#\"\" mod quaternion; \"#;",
        "const QUOTE: char = '\"'; const EXAMPLE: &str = \" mod quaternion; \";",
    ] {
        assert!(!declares_module(undeclared, "quaternion"), "{undeclared}");
    }
}

#[test]
fn code_only_keeps_code_and_lifetimes() {
    assert_eq!(
        code_only("fn f<'a>(x: &'a str) -> char { 'x' } // c"),
        "fn f<'a>(x: &'a str) -> char {   }  "
    );
    assert_eq!(code_only("a /* b /* c */ d */ e"), "a   e");
    assert_eq!(code_only("x = \"a\\\"b\"; y"), "x =  ; y");
    assert_eq!(code_only("r#\"a \" b\"# + br\"c\""), "  +  ");
}
