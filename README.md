# pantheon

Rust monorepo for pantheon-rs: differentiable math, aerospace plant models and
deterministic simulation, written once and run numerically, with derivatives,
or as a symbolic trace.

[![workspace](https://github.com/pantheon-rs/pantheon/actions/workflows/workspace.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/workspace.yml)
[![atlas](https://github.com/pantheon-rs/pantheon/actions/workflows/atlas.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/atlas.yml)
[![mercury](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml)
[![Docs](https://github.com/pantheon-rs/pantheon/actions/workflows/docs.yml/badge.svg)](https://pantheon-rs.github.io/pantheon/)
[![codecov](https://codecov.io/gh/pantheon-rs/pantheon/branch/main/graph/badge.svg)](https://app.codecov.io/gh/pantheon-rs/pantheon)

```text
just                  # list every command
just test mercury     # one crate's tests
just ci               # everything CI runs
```

Commands need [Nix](https://nixos.org) and [just](https://just.systems);
`nix develop` provides just and the rest of the toolchain.

Documentation: <https://pantheon-rs.github.io/pantheon/>, with a guide and
API reference per crate ([Atlas](https://pantheon-rs.github.io/pantheon/atlas/),
[Mercury](https://pantheon-rs.github.io/pantheon/mercury/),
[Vulcan](https://pantheon-rs.github.io/pantheon/vulcan/)).
Build it locally with `just site`.

Agents and contributors start at [AGENTS.md](AGENTS.md). Plans and open work
are GitHub issues; rationale for a change is in its commit and PR.
