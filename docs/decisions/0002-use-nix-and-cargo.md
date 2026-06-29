# 0002: Use Nix And Cargo Together

Status: accepted  
Date: 2026-06-29

## Decision

Pantheon Rust repositories use normal Cargo projects wrapped by reproducible Nix
flakes.

Cargo remains the Rust-native interface for source layout, dependency metadata,
builds, tests, examples, benches, feature flags, and documentation. Nix owns the
reproducible development environment, native dependencies, CI envelope,
formatting entry point, package checks, and optional heavyweight tooling such as
profilers and Enzyme-enabled toolchains.

The intended developer experience is:

```text
nix develop
./scripts/build.sh
./scripts/test.sh
./scripts/ci.sh
cargo test
cargo doc --no-deps --all-features
```

Local development and CI should run the same top-level commands. CI is not a
second build system.

## Context

Existing C++ repositories already use Nix flakes, project-local scripts, and thin
GitHub workflows. The Rust stack should preserve that operational discipline
while using the Rust ecosystem directly.

The repo standard is also informed by
`docs/repo-standards/rust-template-guide.md`:

- keep the crate simple
- make local and CI commands match
- commit `Cargo.lock` and `flake.lock`
- use explicit source definitions for Nix packages
- keep generic template structure separate from organization policy
- avoid workspaces, benches, examples, and heavy dependencies until needed

## Responsibilities

### Cargo Owns

- `Cargo.toml` package metadata
- `Cargo.lock`
- Rust dependency graph
- crate features
- unit tests, integration tests, doc tests
- examples
- benchmarks
- Rust documentation through `cargo doc`
- Rust compiler and rustdoc behavior that is meaningful outside Nix

### Nix Owns

- pinned toolchain and reproducible shells
- native dependencies such as IPOPT, HDF5, Graphviz, LLVM, and profiling tools
- CI environment
- package/check orchestration
- formatter wrapper through `treefmt-nix`
- optional heavyweight shells, such as `perf` or `enzyme`
- cross-repo integration checks when repos depend on sibling repos

## Nix Implementation

Each repo should provide a `flake.nix` and keep substantial Nix logic in `nix/`.

Recommended files:

```text
flake.nix
flake.lock
nix/
  packages.nix
  checks.nix
  dev-shells.nix
  formatter-module.nix
  formatter.nix
  overlays.nix
```

For Rust package/check construction, prefer a trusted Rust/Nix helper such as
`crane` once a repo has more than the simplest build. `rustPlatform.buildRustPackage`
is acceptable for a small bootstrap crate, but each repo should pick one pattern
and keep it consistent.

Nix packages should:

- use the committed `Cargo.lock`
- use explicit source filtering so generated files and build outputs are excluded
- set `strictDeps = true` where practical
- run tests in package checks unless a repo deliberately separates tests
- expose formatter, clippy, test, docs, coverage, and audit checks as appropriate

## Development Shells

Every Rust repo should have at least two shells:

- `default`: day-to-day development
- `bootstrap`: minimal fallback shell with Rust, Nix helpers, and small debug tools

Repos with scientific or native-heavy work may add:

- `perf`: criterion, cargo-flamegraph, linux perf, heap profiling tools
- `native`: HDF5/IPOPT/BLAS/Graphviz/etc.
- `enzyme`: experimental Enzyme or nightly autodiff toolchains

Heavy or unstable tools should not slow down the default shell.

## Script Contract

Scripts are the stable human and CI interface. They may enter `nix develop` if
not already inside the shell.

Required baseline:

```text
scripts/dev.sh
scripts/build.sh
scripts/test.sh
scripts/ci.sh
scripts/format.sh
scripts/docs.sh
scripts/coverage.sh
scripts/bench.sh
scripts/clean.sh
```

Scripts should be small, deterministic, and boring. They should log enough
context to debug CI failures, but they should not hide important Cargo commands.

## CI Policy

CI should be a thin wrapper around Nix/scripts.

Required gates for most repos:

- format check
- clippy with warnings denied
- tests through `cargo nextest`
- doc tests
- dependency and license audit
- docs build
- coverage generation and Codecov upload

Recommended command shape:

```text
nix flake check
./scripts/ci.sh
```

Larger repos may split CI into workflows:

- `ci`: build, lint, tests
- `format`: treefmt check
- `coverage`: `cargo llvm-cov` and Codecov upload
- `docs`: `cargo doc` and optional GitHub Pages publish
- `bench`: non-gating benchmark smoke checks
- `security`: `cargo deny`, advisories, license policy

## Coverage

Use `cargo llvm-cov` for Rust coverage. It should produce:

- terminal summary for local development
- HTML report for local inspection
- `lcov.info` for Codecov

Coverage should be useful, not performative. For math and aerospace libraries,
coverage gates should emphasize:

- logical branches
- error paths
- edge cases
- dimension/shape checks
- derivative consistency checks
- deterministic replay behavior

Do not require high line coverage before the API stabilizes, but do wire the
tooling in from the start.

## Documentation

Rust documentation should be native Rust documentation first:

```text
cargo doc --no-deps --all-features
cargo test --doc --all-features
```

Repo docs should use `README.md` and `docs/` for architecture, decisions, and
usage guides. Generated Rust API docs should be publishable later through GitHub
Pages or docs.rs-style workflows.

Documentation should not depend on notebooks or examples that CI does not run.

## Benchmarking And Profiling

Performance-sensitive repos should use a tiered profiling story.

Benchmarking:

- `criterion` for local statistical microbenchmarks
- benchmark smoke checks in CI only when cheap and stable
- full benchmark history outside normal PR CI unless a repo needs performance gates

CPU profiling:

- `cargo flamegraph` in a `perf` shell
- Linux `perf` where available
- dedicated examples or benchmark harnesses that exercise realistic kernels

Memory profiling:

- `dhat` behind an explicit feature or profiling target
- optional external profilers through Nix, such as heaptrack or valgrind, when useful
- allocation tests for hot-loop code where allocation-free behavior is a contract

The profiling path matters for `mercury` and later plant/simulation crates. AD,
symbolic tracing, linalg, and sparse derivative code can regress badly without
benchmarks.

## Aerospace-Specific Additions

For repos that affect simulation correctness or hot-loop execution, add checks
when they become relevant:

- property tests with `proptest`
- finite-difference derivative checks
- deterministic seed/replay tests
- no-allocation hot-loop tests where practical
- Miri for unsafe or aliasing-sensitive code
- sanitizer jobs for native/FFI-heavy code
- semver checks before publishing stable libraries

These are not day-one requirements for every repo, but the tooling standard
should leave obvious places for them.

## Consequences

- Repos remain understandable as normal Rust crates.
- Native dependencies and toolchain quirks are contained by Nix.
- CI and local workflows stay aligned.
- The organization can add Enzyme, IPOPT, HDF5, profiling, and docs tooling
  without contaminating every Cargo manifest.
- The default repo template stays small, while aerospace-critical repos can
  opt into stricter checks as they mature.

## Open Questions

- Should Pantheon standardize on `crane` immediately, or allow
  `buildRustPackage` for the first simple repos?
- Which Rust toolchain source should be standard: nixpkgs Rust, `rust-overlay`,
  or `fenix`?
- What is the first MSRV policy?
- Should Codecov thresholds be organization-wide or repo-local?
- Which repo should host cross-repo integration checks once `mercury`, `vulcan`,
  and `icarus` are all active?
