# pantheon-rs Docs

This directory captures organization-wide design thinking for the Rust stack.
Repo-specific docs should live inside their own repositories once implementation
starts, but shared principles and cross-repo decisions belong here.

## Sections

- `architecture/` - stack shape, contracts, execution modes, repo boundaries
- `decisions/` - architecture decision records
- `brainstorming/` - lower-commitment design notes and open questions
- `repo-standards/` - common tooling, CI, docs, testing, release expectations
- `roadmap.md` - staged path from math substrate to useful differentiable sim

## Documentation Rules

- Decisions should be dated and explicit about status.
- Brainstorming may be rough, but should capture assumptions and tradeoffs.
- Architecture docs describe current intent, not every rejected idea.
- Repo standards should be boring, repeatable, and scriptable.
