# pantheon

[![codecov](https://codecov.io/gh/pantheon-rs/pantheon/branch/main/graph/badge.svg)](https://app.codecov.io/gh/pantheon-rs/pantheon)

Rust monorepo for pantheon-rs: differentiable math, aerospace plant models and
deterministic simulation, written once and run numerically, with derivatives,
or as a symbolic trace.

[![workspace](https://github.com/pantheon-rs/pantheon/actions/workflows/workspace.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/workspace.yml)
[![mercury](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml)

```text
just                  # list every command
just test mercury     # one crate's tests
just ci               # everything CI runs
```

Commands need [Nix](https://nixos.org) and [just](https://just.systems);
`nix develop` provides just and the rest of the toolchain.

Agents and contributors start at [AGENTS.md](AGENTS.md). Plans and open work
are GitHub issues; rationale for a change is in its commit and PR.
