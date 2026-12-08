# One entry point for humans, agents and CI. `just` lists the recipes.
#
# Outside the dev shell every recipe re-enters it through `nix develop`, so
# `just test mercury` works from a plain terminal with only Nix and just
# installed. CI runs `nix develop --command just <recipe>`.

set shell := ["bash", "-euo", "pipefail", "-c"]

# Prefix that runs a command inside the dev shell when we are not in it yet.
nix := if env("IN_NIX_SHELL", "") == "" { "nix develop --command" } else { "" }

# List the recipes.
default:
    @just --list --unsorted

# Format every file (Rust, Nix, TOML).
[group('everyday')]
fmt:
    nix fmt

# All tests of one crate (or the workspace); a filter narrows them, e.g. `just test mercury interp`.
[group('everyday')]
test crate="" *filter="":
    {{ nix }} cargo test --locked {{ if crate == "" { "--workspace" } else { "-p " + crate } }} {{ filter }}

# Run one example (release); without a name, list the crate's examples.
[group('everyday')]
example crate name="" *args="":
    {{ if name == "" { "ls crates/" + crate + "/examples | sed 's/[.]rs$//'" } else { nix + " cargo run --locked --release -p " + crate + " --example " + name + " " + args } }}

# Clippy with pedantic lints as errors, all targets of one crate or all.
[group('everyday')]
lint crate="":
    {{ nix }} cargo clippy --locked --all-targets {{ if crate == "" { "--workspace" } else { "-p " + crate } }} -- -D warnings

# API docs with warnings as errors; `just docs mercury --open` to view.
[group('everyday')]
docs crate="" *args="":
    RUSTDOCFLAGS="-D warnings" {{ nix }} cargo doc --locked --no-deps --all-features {{ if crate == "" { "--workspace" } else { "-p " + crate } }} {{ args }}

# Unit tests: the `#[cfg(test)]` modules inside the crate's sources.
[group('per-crate')]
test-unit crate:
    {{ if path_exists("crates/" + crate + "/src/lib.rs") == "true" { nix + " cargo test --locked -p " + crate + " --lib" } else { "echo '" + crate + " has no library: no unit tests'" } }}

# Integration tests: every file in `crates/<crate>/tests/`.
[group('per-crate')]
test-integration crate:
    {{ if path_exists("crates/" + crate + "/tests") == "true" { nix + " cargo test --locked -p " + crate + " --test '*'" } else { "echo '" + crate + " has no tests/: no integration tests'" } }}

# Doc tests: the examples in the crate's rustdoc.
[group('per-crate')]
test-doc crate:
    {{ if path_exists("crates/" + crate + "/src/lib.rs") == "true" { nix + " cargo test --locked -p " + crate + " --doc" } else { "echo '" + crate + " has no library: no doc tests'" } }}

# Build every example of a crate in release mode, then run each one.
[group('per-crate')]
examples crate:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ ! -d crates/{{ crate }}/examples ]; then
        echo "{{ crate }} has no examples/"
        exit 0
    fi
    [ -n "${IN_NIX_SHELL:-}" ] || exec nix develop --command just examples {{ crate }}
    cargo build --locked --release -p {{ crate }} --examples
    for example in crates/{{ crate }}/examples/*.rs; do
        name="$(basename "$example" .rs)"
        echo "--- example $name"
        cargo run --locked --release -q -p {{ crate }} --example "$name"
    done

# Line coverage of a crate's unit tests, integration tests and examples
# (cargo-llvm-cov). Writes target/coverage/<crate>.lcov, which CI uploads to
# Codecov, and an HTML report at target/coverage/<crate>/html/index.html.
# Doc tests are not measured: that needs a nightly toolchain.
[group('per-crate')]
coverage crate:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -n "${IN_NIX_SHELL:-}" ] || exec nix develop --command just coverage {{ crate }}
    cargo llvm-cov clean --workspace
    cargo llvm-cov --locked --no-report -p {{ crate }} --lib --tests
    shopt -s nullglob
    for example in crates/{{ crate }}/examples/*.rs; do
        name="$(basename "$example" .rs)"
        echo "--- example $name"
        cargo llvm-cov run --locked --no-report -q -p {{ crate }} --example "$name"
    done
    mkdir -p target/coverage
    cargo llvm-cov report -p {{ crate }} --lcov --output-path target/coverage/{{ crate }}.lcov
    cargo llvm-cov report -p {{ crate }} --html --output-dir target/coverage/{{ crate }}
    cargo llvm-cov report -p {{ crate }} --summary-only

# Run a crate's benchmarks (release).
[group('per-crate')]
bench crate *args="":
    {{ nix }} cargo bench --locked -p {{ crate }} {{ args }}

# Fail if any file is not formatted.
[group('workspace')]
fmt-check: (flake-check "formatting")

# Fail if a crate depends on one it does not build on, or a flight crate reaches CasADi (nix/crate-layers.nix).
[group('workspace')]
layers: (flake-check "crate-layers")

# Fail if a crate misses its workspace lints, CI workflow or Codecov flag,
# its README outgrows a splash page, or a PR workflow skips the merge queue.
[group('workspace')]
wiring: (flake-check "crate-wiring")

# Build every flight crate for bare-metal thumbv7em-none-eabihf (nix/flight-build.nix).
[group('workspace')]
flight: (flake-check "flight-build")

# Link a bare-metal probe of every flight entry point whose panic handler
# is an undefined symbol, so any surviving panic path fails (nix/no-panic.nix).
[group('workspace')]
no-panic: (flake-check "no-panic")

# Run atlas's golden bit patterns on a Cortex-M4F under QEMU (nix/arm-golden.nix).
[group('workspace')]
arm-golden: (flake-check "arm-golden")

# Dependency bans, licenses and sources (deny.toml).
[group('workspace')]
deny:
    {{ nix }} cargo deny check bans licenses sources

# RustSec advisories; needs the network, so CI runs it weekly.
[group('workspace')]
advisories:
    {{ nix }} cargo deny check advisories

# Fail once vulcan's leap-second table is past the IERS file's expiry; it
# reads the clock, so CI runs it weekly rather than on pull requests.
[group('workspace')]
leap-seconds:
    expires=$(sed -n 's/^pub const EXPIRES_MJD: i64 = \([0-9_]*\);$/\1/p' crates/vulcan/src/time/leap_seconds.rs | tr -d _); \
    today=$(( $(date -u +%s) / 86400 + 40587 )); \
    if [ -z "$expires" ] || [ "$today" -ge "$expires" ]; then \
      echo "the leap-second table expired on MJD ${expires:-?}: fetch Leap_Second.dat, append any step to TABLE and move EXPIRES_MJD" >&2; exit 1; \
    fi; \
    echo "leap-second table good until MJD $expires ($(( expires - today )) days)"

# Fail on dependencies a crate declares but never uses.
[group('workspace')]
machete:
    {{ nix }} cargo machete

# The docs site (book + rustdoc, links checked) into ./result; `just book` previews the book live.
[group('workspace')]
site:
    nix build --print-build-logs .#site

# Serve the book live on localhost:3000, after writing the Mermaid scripts it loads.
[group('workspace')]
book:
    {{ nix }} mdbook-mermaid install docs
    {{ nix }} mdbook serve docs

# Every check in the flake, hermetically: the same as CI, from scratch.
[group('workspace')]
check:
    nix flake check --print-build-logs

# The flake checks no other CI job runs: evaluate every check, then build
# all but clippy, docs, examples, deny, formatting, crate-layers and
# crate-wiring, whose cargo or `just` twins run as their own jobs. CI runs
# this, not `check`.
[group('workspace')]
hermetic:
    #!/usr/bin/env bash
    set -euo pipefail
    system="$(nix eval --raw --impure --expr builtins.currentSystem)"
    nix flake check --no-build
    covered='[ "clippy" "docs" "examples" "deny" "formatting" "crate-layers" "crate-wiring" ]'
    mapfile -t checks < <(nix eval --raw ".#checks.$system" --apply \
        "checks: builtins.concatStringsSep \"\n\" (builtins.attrNames (removeAttrs checks $covered))")
    [ "${#checks[@]}" -gt 0 ] || { echo "no flake checks to build" >&2; exit 1; }
    echo "building: ${checks[*]}"
    nix build --no-link --print-build-logs "${checks[@]/#/.#checks.$system.}"

# Build one flake check, e.g. `just flake-check clippy`.
[group('workspace')]
flake-check name:
    nix build --no-link --print-build-logs ".#checks.$(nix eval --raw --impure --expr builtins.currentSystem).{{ name }}"

# Everything CI runs for every crate, the fast way (incremental cargo).
[group('workspace')]
ci:
    #!/usr/bin/env bash
    set -euo pipefail
    [ -n "${IN_NIX_SHELL:-}" ] || exec nix develop --command just ci
    just fmt-check layers wiring deny machete
    for crate in $(ls crates); do
        for recipe in lint docs test-unit test-integration test-doc examples; do
            just "$recipe" "$crate"
        done
        just bench "$crate" --no-run
    done
