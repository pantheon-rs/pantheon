# Rust Repository Template Guide

This guide describes the default template for a new Pantheon Rust repository.
It is the practical companion to:

- [Use Nix And Cargo Together](../decisions/0002-use-nix-and-cargo.md)
- [Common Tooling](common-tooling.md)

The template should create a normal Cargo crate wrapped in a reproducible Nix
workflow. The crate stays simple. The development environment, CI, formatting,
coverage, docs, and profiling hooks are standardized around it.

## Goals

- Start every repo with a boring, readable Cargo crate.
- Make local development and CI use the same commands.
- Commit all reproducibility inputs from day one.
- Keep generic template mechanics separate from repo-specific policy.
- Provide obvious paths for coverage, docs, benchmarks, profiling, and release.
- Avoid adding workspaces, multiple crates, native dependencies, or heavyweight
  tooling before a repo actually needs them.

## Non-Goals

- Do not create a monorepo template.
- Do not force every repo to be a workspace.
- Do not put organization-private runner names, tokens, or release services in
  the generic template.
- Do not make benchmark/profiling tooling part of the default build path.
- Do not require every repo to adopt aerospace-critical checks before code
  maturity justifies them.

## Principles

### Keep The Crate Simple

Start with one library crate unless there is a concrete reason not to.

Default:

- one `Cargo.toml`
- one `src/lib.rs`
- minimal dependencies
- unit tests near code
- integration tests only when they exercise public API behavior
- no workspace until crate boundaries are real

The template should make the first useful crate easy to understand.

### Local And CI Commands Must Match

Developers should run the same commands CI runs:

```text
nix develop
./scripts/build.sh
./scripts/test.sh
./scripts/ci.sh
nix flake check
cargo test
```

CI should call Nix and scripts. It should not duplicate repo logic in YAML.

### Reproducibility Is A Design Constraint

Every repo commits:

- `Cargo.lock`
- `flake.lock`
- explicit source filtering in Nix packaging
- narrowly scoped build/check inputs

If the development environment changes, checks should notice. A small `build.rs`
that watches `flake.nix`, `flake.lock`, and relevant `nix/` files is acceptable
when it solves a real rebuild problem.

### Quality Gates Live At The Boundary

Formatting and linting are not optional.

Baseline gates:

- `rustfmt`
- `clippy -- -D warnings`
- repo-level formatting through `treefmt-nix`
- tests and doc tests
- dependency/license audit

This keeps CI from becoming a second source of truth and keeps diffs small.

### Heavy Tools Are Opt-In

Coverage, benchmark, profiling, and native dependency tooling should exist in the
repo pattern, but should not slow down the default edit-compile-test loop.

Examples:

- `cargo llvm-cov` in `scripts/coverage.sh`
- `criterion` in `benches/` when benchmarks exist
- `cargo flamegraph` in a `perf` shell
- `dhat` behind an explicit profiling feature
- Enzyme/nightly autodiff in a separate shell or feature

## Recommended Repository Shape

```text
repo/
  Cargo.toml
  Cargo.lock
  README.md
  LICENSE
  flake.nix
  flake.lock
  .gitignore
  .cargo/
    config.toml
  src/
    lib.rs
  tests/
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
    dev.sh
    build.sh
    test.sh
    ci.sh
    format.sh
    docs.sh
    coverage.sh
    bench.sh
    clean.sh
  .github/
    workflows/
      ci.yml
      format.yml
      coverage.yml
      docs.yml
```

Add these only when needed:

```text
benches/
examples/
deny.toml
codecov.yml
rustfmt.toml
build.rs
scripts/profile.sh
scripts/memcheck.sh
scripts/release-check.sh
```

## File Responsibilities

### `Cargo.toml`

Defines the Rust package. Keep it readable.

Guidelines:

- Use minimal dependencies.
- Avoid feature explosion.
- Set `publish = false` until there is a real release plan.
- Add workspace machinery only when multiple crates are justified.
- Keep optimization/profile tweaks explicit and documented.

### `Cargo.lock`

Commit it for every Pantheon repo, including libraries. Reproducible CI and Nix
builds matter more than generic library convention here.

### `src/`

Library or application code only. Avoid test fixtures, generated artifacts, and
benchmark data in `src/`.

### `tests/`

Integration tests that exercise public behavior. Unit tests may live near the
code they test.

For math and simulation repos, tests should name the contract:

- derivative agrees with finite difference
- frame transform round trips
- deterministic seed reproduces output
- shape errors are reported
- hot-loop path does not allocate, when that is a contract

### `docs/`

Repo-local architecture and decisions.

Minimum once design starts:

```text
docs/
  architecture.md
  decisions/
```

Organization-wide decisions belong in the `pantheon` meta repo, not in every
implementation repo.

### `.cargo/config.toml`

Keep it small. Use it only for repo-wide Cargo behavior that must be consistent.

Good uses:

- target-specific linker settings
- aliases that mirror scripts, if helpful
- rustdoc or rustflags that are truly repo-wide

Avoid hiding surprising behavior here.

### `build.rs`

Do not add a build script by default.

Acceptable uses:

- watch `flake.nix`, `flake.lock`, or `nix/` files when environment changes must
  invalidate Cargo builds
- generate small static build metadata
- integrate native libraries when there is no simpler option

Build scripts should be deterministic and documented.

### `nix/`

The Nix control plane. Keep the top-level `flake.nix` small and move most logic
here.

Suggested modules:

- `packages.nix` - package definitions
- `checks.nix` - Nix flake checks
- `dev-shells.nix` - default/bootstrap/perf/native shells
- `formatter-module.nix` - `treefmt-nix` configuration
- `formatter.nix` - formatter export
- `overlays.nix` - overlays if the repo needs them

For simple repos, this may start smaller. Do not create files with no content.

### `scripts/`

Human and CI entry points.

Rules:

- scripts run from repo root
- scripts re-enter `nix develop` when needed
- scripts are deterministic and small
- scripts do not duplicate a full build system
- expensive scripts write logs to `logs/`

### `.github/workflows/`

Thin wrappers around Nix and scripts.

GitHub YAML should orchestrate, not encode repo policy.

## Nix Template

### Flake Inputs

Typical inputs:

- `nixpkgs`
- `flake-utils` or equivalent system helper
- `treefmt-nix`
- `crane` for Rust builds once the repo grows beyond bootstrap complexity

Optional inputs:

- Rust toolchain overlay or `fenix`
- Nix cache/action helpers
- native dependency overlays

### Packages

The default package should build the crate with committed dependencies and a
filtered source tree.

Package expectations:

- read package metadata from Cargo where practical
- use `Cargo.lock`
- exclude `target/`, logs, generated reports, and editor files
- enable `strictDeps = true` where practical
- run tests unless intentionally separated
- avoid requiring profiler/native-heavy tooling in the normal package build

### Dev Shells

Required shells:

- `default`
- `bootstrap`

Recommended optional shells:

- `perf`
- `native`
- `enzyme`

Default shell should include:

- Rust toolchain
- `rustfmt`
- `clippy`
- `rust-analyzer`
- `cargo-nextest`
- `cargo-llvm-cov`
- `cargo-deny`
- `treefmt`
- repo-native dependencies

Bootstrap shell should include only enough to recover and run basic checks.

Perf shell may include:

- `cargo-flamegraph`
- Linux `perf`
- heaptrack or valgrind
- criterion support

### Formatter

Use `treefmt-nix` to expose one formatter for the whole repo.

Baseline:

- Rust: `rustfmt`
- Nix: `nixfmt`

Add Markdown, TOML, YAML, or shell formatting when the repo has enough of those
files to justify it.

### Checks

Recommended `nix flake check` coverage:

- package build
- format check
- clippy
- tests
- doc tests
- docs build
- dependency/license audit
- coverage smoke, if cheap

Do not make every expensive check mandatory before the repo needs it. Keep the
default fast enough that developers actually run it.

## Script Template

### `scripts/dev.sh`

Behavior:

- no args: enter `nix develop`
- args: run command inside `nix develop`

Example behavior:

```text
./scripts/dev.sh
./scripts/dev.sh cargo test
```

### `scripts/build.sh`

Behavior:

- enter Nix if needed
- run `cargo build --all-targets --all-features`
- optionally support `--release`

### `scripts/test.sh`

Behavior:

- enter Nix if needed
- run `cargo nextest run --all-features`
- run `cargo test --doc --all-features`

### `scripts/ci.sh`

Behavior:

- enter Nix if needed
- run format check
- run clippy
- run tests
- run docs build
- run dependency/license audit
- write logs to `logs/`

### `scripts/coverage.sh`

Behavior:

- enter Nix if needed
- run `cargo llvm-cov`
- produce terminal output
- produce HTML report
- produce `lcov.info` for Codecov

Recommended output:

```text
build/coverage/html/index.html
build/coverage/lcov.info
```

### `scripts/docs.sh`

Behavior:

- enter Nix if needed
- run `cargo doc --no-deps --all-features`
- run `cargo test --doc --all-features`

### `scripts/bench.sh`

Behavior:

- enter Nix if needed
- run criterion benchmarks when `benches/` exists
- provide a cheap smoke mode for CI

### `scripts/profile.sh`

Optional. Use once there is a real profiling target.

Behavior:

- run under `nix develop .#perf`
- call `cargo flamegraph` or `perf`
- profile a named benchmark/example

### `scripts/memcheck.sh`

Optional. Use once allocation behavior matters.

Behavior:

- run `dhat` target or external heap profiler
- keep profiling hooks behind an explicit feature

## CI Template

Minimum:

```text
.github/workflows/ci.yml
.github/workflows/format.yml
```

Recommended once code exists:

```text
.github/workflows/coverage.yml
.github/workflows/docs.yml
.github/workflows/security.yml
```

Workflow rules:

- install Nix
- use Nix cache support when available
- call `nix flake check` or project scripts
- do not duplicate command policy in YAML

Coverage workflow:

- run `./scripts/coverage.sh`
- upload `build/coverage/lcov.info` to Codecov

Docs workflow:

- run `./scripts/docs.sh`
- optionally publish generated Rust docs through GitHub Pages later

## Profiling Template

Performance-sensitive repos should have a profiling path before optimization
work begins.

Benchmarking:

- `criterion` for statistical benchmarks
- realistic kernel sizes as soon as possible
- deterministic inputs
- PR smoke mode only unless the repo needs performance gates

CPU profiling:

- `cargo flamegraph`
- Linux `perf`
- benchmark/example harnesses that isolate the kernel

Memory profiling:

- `dhat` for Rust allocation profiling
- heaptrack or valgrind for native-heavy cases
- explicit no-allocation checks for hot-loop contracts

## Aerospace-Critical Extensions

Add these when a repo touches simulation correctness, deterministic execution, or
math contracts:

- property tests with `proptest`
- finite-difference derivative checks
- deterministic replay tests
- fixed-seed Monte Carlo reproducibility tests
- no-allocation hot-loop tests
- Miri for unsafe or aliasing-sensitive code
- sanitizer jobs for native/FFI integrations
- benchmark baselines for core kernels

These should be staged in as the code matures. A new repo should not start by
pretending it is already safety-critical.

## Release Template

Before public release:

- run `./scripts/ci.sh`
- run `./scripts/docs.sh`
- run `./scripts/coverage.sh`
- run `cargo package`
- run `cargo semver-checks` for public API crates
- verify license metadata
- verify `README.md` and docs examples
- decide whether `publish = false` should be removed

Publishing should be explicit. The default should prevent accidental publication.

## What Not To Add Too Early

- workspaces
- multiple crates
- native dependencies
- examples that CI never builds
- benchmarks without a stable harness
- elaborate release automation
- broad organization-wide lint policy
- private infrastructure hooks in the generic template

Build the simple thing first. Make the template strict about reproducibility and
quality, not about ceremony.
