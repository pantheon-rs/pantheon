# pantheon

Rust-only monorepo for pantheon-rs: one Cargo workspace, one flake, one CI
command. Code, types and checks carry the architecture; this file holds only
what they can't yet. A crate's own `AGENTS.md` adds rules for that crate.

## Commands

| Task | Command |
| --- | --- |
| All checks (CI runs exactly this) | `nix flake check` |
| Format | `nix fmt` |
| Develop | `nix develop`, then `cargo` as usual |

Builds and tests need the CasADi libraries, which are pinned for
x86_64-linux only. On other systems `nix flake check` runs the formatting and
crate-layer checks and skips the rest; CI covers x86_64-linux.

## Layout

Each crate lives at `crates/<name>` and inherits `[workspace.package]` and
`[workspace.lints]` from the root `Cargo.toml`.

Crates depend only on crates earlier in the `layers` list in
`nix/crate-layers.nix` (`mercury` <- `vulcan` <- `icarus`). The `crate-layers`
check fails on any other workspace dependency or on a crate missing from the
list. Add a crate to the list in the same PR that creates it.

## Rules

- Add a crate only with real code and a consumer. No empty crates, stub
  modules or design docs ahead of the code.
- When a rule here gains a check, delete the prose and name the check.
- Rationale goes in the commit message and PR. Plans go in GitHub issues.
  API docs are rustdoc, built with `-D warnings` in CI.
- Do not update dependencies, the CasADi pin or the toolchain as incidental
  setup.
