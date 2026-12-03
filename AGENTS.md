# pantheon

Rust-only monorepo for pantheon-rs. One Cargo workspace, one flake, one CI
command. Code, types and checks carry the architecture; this file holds only
what they can't yet.

## Commands

| Task | Command |
| --- | --- |
| All checks (CI runs exactly this) | `nix flake check` |
| Format | `nix fmt` |

## Layout

Each crate lives at `crates/<name>`. Dependencies point down this list only:

```text
icarus    plant simulation module (component lifecycle, stepping)
vulcan    stateless aerospace physics over mercury scalars
mercury   differentiable math; knows nothing about aerospace
```

Orchestration and tooling crates (`atlas`, `medusa`, `daedalus`) and flight
code get crates when there is code for them, not before.

## Rules

- Add a crate only with real code and a consumer. No empty crates, stub
  modules or design docs ahead of the code.
- Architecture belongs in types, crate boundaries and checks. When a rule here
  gains a check, delete the prose and name the check instead.
- Rationale goes in the commit message and PR. Plans go in GitHub issues.
  Crate-level docs are rustdoc, built in CI.
