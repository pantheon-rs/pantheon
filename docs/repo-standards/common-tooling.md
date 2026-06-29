# Common Tooling

Every repo should expose the same basic workflow where practical.

## Scripts

Recommended scripts:

```text
scripts/dev.sh
scripts/build.sh
scripts/test.sh
scripts/ci.sh
scripts/coverage.sh
scripts/bench.sh
scripts/docs.sh
scripts/format.sh
scripts/clean.sh
```

Scripts may delegate to Nix when not already inside the dev shell.

## Rust Checks

Default CI should run:

```text
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo nextest run --all-features
cargo test --doc --all-features
cargo deny check
```

Coverage and benchmarks can run on separate workflows when they become expensive.

## Nix

Each repo should provide:

- `flake.nix`
- default package or check
- default dev shell
- formatter
- CI-compatible command path

The dev shell should include Rust tools and native dependencies required by that
repo. Heavy or experimental dependencies, such as Enzyme-enabled toolchains, can
live behind separate shells.

## Documentation

Each repo should have:

- `README.md`
- `docs/architecture.md` for repo-local architecture
- `docs/decisions/` for repo-local ADRs
- examples or notebooks only when they are maintained by CI

Org-wide decisions belong in the `pantheon` meta repo. Repo-local decisions stay
with the implementation repo they affect.
