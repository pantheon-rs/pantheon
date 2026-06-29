# 0002: Use Nix And Cargo Together

Status: proposed  
Date: 2026-06-29

## Decision

Use Cargo as the Rust build system and Nix as the reproducible development,
CI, and native-dependency layer.

## Rationale

Existing C++ repositories already use Nix flakes, project-local scripts, and
repeatable CI entry points. Rust should keep that operational discipline while
letting Cargo handle normal Rust workflows.

Nix should own:

- pinned Rust toolchain
- native dependencies such as IPOPT, HDF5, Graphviz, LLVM, and Enzyme tooling
- development shell
- CI environment
- documentation and coverage tools

Cargo should own:

- Rust dependencies
- workspace builds
- unit and integration tests
- feature flags
- crate-level benches and examples

## Expected Tools

- `cargo fmt`
- `cargo clippy --all-targets --all-features`
- `cargo nextest`
- `cargo llvm-cov`
- `cargo deny`
- `criterion`
- `proptest`

## Open Questions

- Use `crane`, `naersk`, or plain `buildRustPackage` for Nix builds?
- Use `rust-overlay`, `fenix`, or nixpkgs Rust?
- How soon should CI enforce MSRV?
- Should Enzyme-related paths live in default Nix shell or a separate feature shell?
