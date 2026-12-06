# pantheon

[![CI](https://github.com/pantheon-rs/pantheon/actions/workflows/ci.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/ci.yml)
[![Docs](https://github.com/pantheon-rs/pantheon/actions/workflows/docs.yml/badge.svg)](https://pantheon-rs.github.io/pantheon/)

Rust monorepo for pantheon-rs: differentiable math, aerospace plant models and
deterministic simulation, written once and run numerically, with derivatives,
or as a symbolic trace.

```text
nix develop
nix flake check   # everything CI runs
```

Documentation: <https://pantheon-rs.github.io/pantheon/>, with a guide and
API reference per crate ([Mercury](https://pantheon-rs.github.io/pantheon/mercury/)).
Build it locally with `nix build .#site`.

Agents and contributors start at [AGENTS.md](AGENTS.md). Plans and open work
are GitHub issues; rationale for a change is in its commit and PR.
