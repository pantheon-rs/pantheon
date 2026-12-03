# pantheon-rs workspace

This repo is the hub for the `pantheon-rs` organization: cross-repo
architecture, boundaries, shared tooling standards and the workspace checkout.
Implementation lives in sibling repos (`mercury`, later `vulcan`, `icarus`,
`atlas`, `medusa`, `daedalus`). Each sibling owns its own internals, toolchain
and backend choices; its `AGENTS.md` and `docs/architecture.md` win over this
repo for anything inside that repo.

## Commands

| Task | Command |
| --- | --- |
| All checks (CI runs exactly this) | `nix flake check` |
| Format | `nix fmt` |
| Check out every org repo as a sibling | `./scripts/setup.sh` |
| Work in a sibling | `cd ../<repo> && nix develop` (that repo's flake) |

## Layout

```text
~/sources/pantheon-rs/
  pantheon/   this repo: docs/architecture, docs/decisions, docs/repo-standards
  mercury/    math substrate (own flake, CI, AGENTS.md)
  <repo>/     every other non-archived org repo, cloned by scripts/setup.sh
```

The org's repo list on GitHub is the manifest. Do not add submodules or a
second registry of repos or revisions.

## Cross-repo rules

- Dependency direction and boundaries: [repo map](docs/architecture/repo-map.md).
  `mercury` knows no aerospace; `vulcan` never depends on `icarus`; plant code
  and flight code stay in separate repos.
- Cross-repo dependencies are git dependencies pinned by `rev` in `Cargo.toml`.
  Never commit `path = "../<repo>"` dependencies; use a local, uncommitted
  `[patch]` in `.cargo/config.toml` to develop against a sibling checkout.
- Change a boundary on purpose: update the repo map in the same PR and say who
  consumes it. Routine implementation choices stay in the implementing repo.
- Docs here describe current intent across repos. When a sibling changes
  direction, update or delete the stale page here; don't duplicate the
  sibling's design.

## Git

- One task branch per repo; PRs into `main`. Publish a dependency's commit
  before a consumer pins it.
- Other agents may be working in sibling checkouts: check `git status` before
  touching one, and leave branches you didn't create alone.
