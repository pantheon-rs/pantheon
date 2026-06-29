# Common Tooling

Every Pantheon repo should feel like the same engineering system even when the
repo scopes differ. The default should be a plain Cargo crate with a reproducible
Nix shell and a small script layer.

## Baseline Repo Shape

Start simple. Do not create a workspace, examples, benches, or integration-test
maze until the repo actually needs them.

Recommended initial layout:

```text
repo/
  Cargo.toml
  Cargo.lock
  README.md
  LICENSE
  flake.nix
  flake.lock
  .cargo/
    config.toml
  src/
    lib.rs
  tests/
  benches/
  examples/
  docs/
    architecture.md
    decisions/
  nix/
    packages.nix
    checks.nix
    dev-shells.nix
    formatter-module.nix
    formatter.nix
    overlays.nix
  scripts/
  .github/
    workflows/
```

`tests/`, `benches/`, and `examples/` should appear when they are maintained by
CI or intentionally local-only. Empty ceremony is not useful.

## Required Files

- `Cargo.toml`
- `Cargo.lock`, committed for every repo
- `flake.nix`
- `flake.lock`
- `README.md`
- `LICENSE`
- `.gitignore`
- `scripts/ci.sh`
- `scripts/dev.sh`

Recommended once code exists:

- `rustfmt.toml`
- `deny.toml`
- `codecov.yml`
- `.cargo/config.toml`
- `docs/architecture.md`
- `docs/decisions/`

## Script Contract

Scripts are the stable command surface for developers and CI.

Required scripts:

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

Optional scripts:

```text
scripts/profile.sh
scripts/memcheck.sh
scripts/audit.sh
scripts/release-check.sh
```

Rules:

- Scripts should re-enter `nix develop` when needed.
- Scripts should work from the repo root.
- Scripts should use `set -euo pipefail` unless there is a reason not to.
- Scripts should log important output to `logs/` for expensive commands.
- Scripts should not invent a parallel build system.

## Nix Standard

Each repo should expose:

- `packages.default`
- `devShells.default`
- `devShells.bootstrap`
- `formatter`
- `checks`

Typical checks:

- package build
- format check
- clippy
- tests
- doc tests
- docs build
- deny/audit
- coverage smoke, if cheap

Keep substantial Nix logic in `nix/`, not in a giant `flake.nix`.

Default shell contents:

- stable Rust toolchain
- rustfmt
- clippy
- rust-analyzer
- cargo-nextest
- cargo-llvm-cov
- cargo-deny
- cargo-semver-checks, when API stability matters
- treefmt wrapper
- repo-native dependencies

Bootstrap shell contents:

- Rust toolchain
- Git
- Nix helper tools
- enough to run `scripts/dev.sh`, `cargo test`, and `nix flake check`

Perf shell contents, when relevant:

- criterion dependencies
- cargo-flamegraph
- linux perf tooling
- heaptrack or valgrind, if useful
- dhat-compatible build profile

## Cargo Standard

Cargo remains the Rust-native truth for package metadata.

Recommended commands:

```text
cargo build --all-targets --all-features
cargo nextest run --all-features
cargo test --doc --all-features
cargo clippy --all-targets --all-features -- -D warnings
cargo fmt --check
cargo doc --no-deps --all-features
cargo deny check
```

Use feature flags deliberately. Avoid feature combinations that nobody tests.

Recommended feature categories:

- `default`: conservative, stable, useful for most users
- `std`: explicit when `no_std` is plausible later
- `serde`: serialization support
- `rayon`: parallelism
- `native`: native-library integrations
- `profile`: profiling hooks
- `enzyme`: experimental Enzyme/autodiff path

## Formatting

Use `treefmt-nix` as the repo-level formatter.

Expected formatters:

- `rustfmt`
- `nixfmt`
- Markdown formatter if the repo has substantial docs
- TOML/YAML formatter if configuration grows

Developer command:

```text
./scripts/format.sh
```

CI command:

```text
nix flake check
treefmt --fail-on-change
```

Repos may expose the treefmt wrapper through Nix and run the formatter check as
part of `nix flake check`.

## Linting

Default clippy policy:

```text
cargo clippy --all-targets --all-features -- -D warnings
```

Avoid large organization-wide clippy allow lists. Repo-local exceptions should
explain the tradeoff.

For aerospace-critical or math-heavy crates, consider denying:

- accidental panics in hot paths
- lossy casts without review
- unchecked indexing in hot-loop APIs unless justified
- undocumented unsafe blocks

Use local policy carefully; excessive lint cleverness becomes noise.

## Testing

Default test runner: `cargo nextest`.

Test categories:

- unit tests for local behavior
- integration tests for public API behavior
- doc tests for examples in API docs
- property tests for math invariants
- derivative checks against finite differences
- deterministic replay tests where runtime is involved
- regression tests for bugs and numerical edge cases

For math and simulation crates, tests should include tolerances explicitly and
name the numerical contract being checked.

## Coverage

Default tool: `cargo llvm-cov`.

Expected outputs:

- terminal report
- HTML report under a deterministic output directory
- `lcov.info` for Codecov

Recommended script behavior:

```text
./scripts/coverage.sh
```

should produce:

```text
build/coverage/html/index.html
build/coverage/lcov.info
```

Use Codecov for PR visibility, but keep local HTML reports easy to open.

Coverage gates should be repo-local. Early crates should wire coverage in before
enforcing strict thresholds.

## Documentation

Use native Rust docs for API documentation:

```text
cargo doc --no-deps --all-features
cargo test --doc --all-features
```

Repo docs belong in `docs/`:

- `docs/architecture.md`
- `docs/decisions/`
- `docs/usage.md`, when needed
- `docs/performance.md`, when benchmarks become meaningful

Generated docs can be published later through GitHub Pages. Docs should build in
CI before publication.

## Benchmarks

Default benchmark framework: `criterion`.

Use benchmarks for:

- scalar AD kernels
- matrix-heavy kernels
- sparse derivative assembly
- symbolic tracing and CSE
- hot-loop stepping
- serialization/logging paths

Rules:

- Benchmarks must be deterministic.
- Benchmarks should use realistic problem sizes as soon as possible.
- PR CI should run benchmark smoke tests, not full statistical suites, unless the
  repo explicitly needs performance gating.
- Full benchmark runs should produce local reports and optionally historical
  artifacts.

Script:

```text
./scripts/bench.sh
```

## CPU Profiling

Preferred first-line profiler: flamegraphs.

Recommended tooling:

- `cargo flamegraph`
- Linux `perf`, through a `perf` Nix shell
- benchmark or example harnesses that isolate the kernel being profiled

Script:

```text
./scripts/profile.sh <bench-or-example>
```

Profile builds should use explicit profiles in `Cargo.toml`, such as
`profile.release` or `profile.profiling`, instead of ad hoc flags.

## Memory Profiling

Memory profiling matters for deterministic simulation and AD tape/symbolic graph
work.

Recommended options:

- `dhat` behind a `profile` or `dhat` feature
- heaptrack or valgrind from a `perf` shell for native-heavy cases
- allocation-count tests for hot-loop contracts where practical

Script:

```text
./scripts/memcheck.sh
```

Hot-loop code should make allocation behavior explicit. If a function is part of
the deterministic step path, tests or reviews should be able to answer whether it
allocates.

## Dependency, License, And Supply Chain Checks

Use `cargo deny`.

Policy should cover:

- RustSec advisories
- duplicate dependency versions where harmful
- license allow/deny lists
- banned crates
- source allow lists if needed

Use Dependabot, Renovate, or an equivalent dependency update tool once repos are
public and active.

## CI Workflow Shape

GitHub Actions should be thin wrappers over scripts and Nix commands.

Recommended workflows:

```text
.github/workflows/ci.yml
.github/workflows/format.yml
.github/workflows/coverage.yml
.github/workflows/docs.yml
.github/workflows/security.yml
```

Minimum CI:

```text
nix flake check
./scripts/ci.sh
```

Coverage workflow:

```text
./scripts/coverage.sh
# upload build/coverage/lcov.info to Codecov
```

Docs workflow:

```text
./scripts/docs.sh
```

Use Nix cache support when available so CI does not become slow enough that
developers avoid it.

## Aerospace-Critical Checks

Repos on the plant model or orchestration path should add these as they mature:

- deterministic replay tests
- no-allocation hot-loop checks
- fixed-seed Monte Carlo reproducibility tests
- finite-difference derivative cross-checks
- property tests for frame, unit, and linalg invariants
- Miri for unsafe or aliasing-sensitive code
- sanitizer jobs for FFI/native integrations
- benchmark baselines for core kernels

These checks are not all day-one gates. The repo template should make them easy
to add when the code reaches that risk level.

## Release And Publishing

Do not publish crates accidentally.

Before publishing:

- run full CI locally
- run `cargo package`
- run `cargo semver-checks` for public API crates
- verify docs build
- verify license and metadata
- decide whether the crate is intended for crates.io or internal use only

`publish = false` is appropriate until a crate has a real external release plan.

## What Not To Add Too Early

- a workspace when one crate is enough
- multiple crates before boundaries are real
- examples that CI never builds
- benchmarks without stable harnesses
- native dependencies before a repo actually needs them
- custom release automation before crates are publishable
- broad lint policy that overwhelms useful errors

The first repo should be boring. The correctness and performance work will be
hard enough without a clever template.
