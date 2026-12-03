# Livo Intelligence Service

Python microservice for asynchronous hotel review ingestion, multilingual (English + Hinglish) topic discovery, sentiment aggregation, and read-only insights API.

## Development workflow

- **Design & decisions**: Use `/grill-with-docs` (or `/grill-me`) and `/domain-modeling` to settle design questions, record `docs/adr/` decisions, and keep `GLOSSARY.md` sharp before coding.
- **Planning & execution**: Turn agreed designs into specs with `/to-spec`, break work into tracer-bullet GitHub issues with `/to-tickets`, build test-first with `/implement` + `/tdd`, and verify diffs with `/code-review`.
- **Module & LLD standards**: Design deep modules with narrow, swappable interfaces (per `/codebase-design`), strict Pydantic v2 boundary validation, explicit error handling, and unit + integration tests before marking any ticket done.
- **Checkpoints & Git history**: Commit and push to `origin` (`main` or feature branch + `/pr`) at every completed ticket or verified milestone with conventional commit messages.

## Agent skills

### Issue tracker

GitHub Issues on `pratham-developer/Livo-Intelligence-Microservice` via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at repo root). See `docs/agents/domain.md`.
