# pantheon

Rust-only monorepo for pantheon-rs: one Cargo workspace, one flake, one task
runner. Code, types and checks carry the architecture; this file holds only
what they can't yet. A crate's own `AGENTS.md` adds rules for that crate.

## Commands

Every command humans, agents and CI run is a recipe in the root `justfile`;
`just` lists them. Each CI job runs one recipe, so `just <recipe> <crate>`
reproduces it: `just test mercury` while working, `just ci` before a pull
request, `just check` for everything hermetically. Recipes enter the Nix dev
shell themselves; `nix develop` gives a shell for plain `cargo`.

Builds and tests need the CasADi libraries, pinned for x86_64-linux only.
Elsewhere `nix flake check` runs only the checks that build nothing.

## Rules

- Which crate builds on which, and the flight/host line, is the graph in
  `nix/crate-layers.nix` (`crate-layers`). It lists the planned crates of
  #106 too, deliberately, so each lands already checked; a crate that needs
  other edges changes the graph in its own PR. `crate-wiring` lists what
  else a new crate needs.
- Add a crate only with real code and a consumer. No empty crates or stub
  modules.
- The target architecture and the order of work are
  `docs/src/architecture.md` and nowhere else: no other design docs ahead
  of the code, no decision records. Work on the current roadmap stage
  unless an issue says otherwise. Edit the page only when the architecture
  or the stages change; when a point there gains a check or lands in a
  crate's docs, delete it there.
- When a rule here gains a check, delete the prose and name the check.
- Rationale goes in the commit message and PR. Plans go in GitHub issues.
  API docs are rustdoc.
- Do not update dependencies, the CasADi pin or the toolchain as incidental
  setup.
