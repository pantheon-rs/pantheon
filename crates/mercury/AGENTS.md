# Working on Mercury

- Inspect the implementation and relevant [docs](docs/) before proposing changes.
  Treat requests as authorization for routine, reversible work; ask only when
  missing information changes the result or an action exceeds that scope.
- Prefer the shortest clear implementation: ordinary functions, explicit inputs
  and results, and composition. Avoid speculative abstractions and unrelated
  rewrites; preserve existing staged and unstaged work.
- Follow the [architecture](docs/architecture.md): model code is generic over
  `Scalar` and written once; every primitive has one generic implementation
  tested native-vs-traced. Keep boundary validation explicit. Never expose
  partial outputs or stale caches as success after a numerical failure.
- Use the pinned Nix environment (stable Rust, C compiler,
  CasADi via `CASADI_RUST_GEN`). Do not update dependencies, the CasADi pin or
  toolchain as incidental setup. Respect existing numeric lint rules.
- Validate changed behavior at its integration boundary. For numerical changes,
  use independent analytic answers, directional finite differences, adjoint
  identities, or perturb-and-resolve checks as appropriate. Exercise relevant
  failure recovery and workspace reuse. Avoid tests that mirror implementation.
- Run focused checks, then `just ci` (or `just check`, hermetic) for code changes. For documentation
  changes, check links and affected examples; avoid unrelated test runs. Report
  what actually ran and any limitations. Performance and allocation claims need
  measurements of the affected path.
- Keep [README.md](README.md) a short splash page: purpose, one quick example,
  badges, source/doc links, and essential developer commands. Aim for roughly
  70 lines or fewer. Put design, contracts and rules in `docs/architecture.md`;
  keep rationale and evidence for a change in its commit message and PR, not
  in repo docs. Update the relevant section instead of appending feature
  inventories, roadmaps, or session narratives.
- Communicate outcomes concisely: what changed, why, what was tested, and material
  limitations. Keep logs quiet and secrets out of files and output. Do not stage
  broadly, reset others' work, publish, or message others without authorization.
