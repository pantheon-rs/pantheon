# pantheon

Rust-only monorepo for pantheon-rs: one Cargo workspace, one flake, one task
runner. Code, types and checks carry the architecture; this file holds only
what they can't yet. A crate's own `AGENTS.md` adds rules for that crate.

## Commands

Every command humans, agents and CI run is a recipe in the root `justfile`;
`just` lists them. Recipes enter the Nix dev shell themselves when needed.
Each CI job runs exactly one recipe, so `just <recipe> <crate>` reproduces it.

| Task | Command |
| --- | --- |
| List every recipe | `just` |
| Test one crate | `just test mercury` |
| One CI job, e.g. clippy | `just lint mercury` |
| Everything CI runs, incrementally | `just ci` |
| Everything, hermetically from scratch | `just check` (`nix flake check`) |
| Coverage report (lcov + HTML) | `just coverage mercury` |
| Format | `just fmt` |
| Develop | `nix develop`, then `cargo` as usual |

CI has a workflow per crate (`.github/workflows/<crate>.yml`, one job per
kind of check via `crate.yml`) and `workspace.yml` for workspace-wide checks.
Branch protection requires only `ci-pass` (`ci-pass.yml`), which waits for
every other Actions check on the commit and fails if any failed, so a new
crate adds a `<crate>.yml` like `mercury.yml` and no ruleset change, plus
its flag and component in `codecov.yml` so Codecov reports it separately.
Every workflow ci-pass waits on triggers on `merge_group` too, so the merge
queue tests each pull request merged onto main before it lands.

Builds and tests need the CasADi libraries, which are pinned for
x86_64-linux only. On other systems `nix flake check` runs the formatting and
crate-layer checks and skips the rest; CI covers x86_64-linux.

## Layout

Each crate lives at `crates/<name>` and inherits `[workspace.package]` and
`[workspace.lints]` from the root `Cargo.toml`.

Crates depend only on crates earlier in the `layers` list in
`nix/crate-layers.nix` (`mercury` <- `vulcan` <- `icarus`). The `crate-layers`
check fails on any other workspace dependency or on a crate missing from the
list. Add a crate to the list, and its CI workflow, in the same PR that creates it.

## Rules

- Add a crate only with real code and a consumer. No empty crates, stub
  modules or design docs ahead of the code.
- When a rule here gains a check, delete the prose and name the check.
- Rationale goes in the commit message and PR. Plans go in GitHub issues.
  API docs are rustdoc, built with `-D warnings` in CI.
- Do not update dependencies, the CasADi pin or the toolchain as incidental
  setup.
