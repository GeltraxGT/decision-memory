# Decision Memory — build contract (binding)

Crazy Concepts series. RAG over project decisions from **GeltraxGT repos only**.
Ask "why did we…?" → extractive, cited answer + decision timeline. Honest
"no record" path. No LLM required; optional BYO-key hook off by default,
labelled, no network call in this version.

## Data model

Corpus document (ingest output, `data/corpus.json`):
```json
{"id": "ci-healer:pr:4", "repo": "ci-healer", "type": "pr|issue|comment|review|commit|readme",
 "title": "...", "body": "...", "url": "https://github.com/GeltraxGT/...",
 "date": "2026-12-12T...", "author": "GeltraxGT"}
```

Decision record (extraction output, in `data/index.json`):
```json
{"id": "d0001", "repo": "ci-healer", "date": "2026-12-12",
 "title": "short decision headline",
 "decision": "what was decided (extractive, from evidence)",
 "alternatives": ["..."], "rationale": "...",
 "evidence": [{"quote": "exact substring of source body", "url": "...", "type": "pr"}],
 "source_url": "...", "tags": ["..."]}
```

`data/index.json`: `{"generated_at", "owner": "GeltraxGT", "repos": [...],
"stats": {"documents", "decisions", "by_repo", "by_type"}, "decisions": [...]}`

Rules: evidence quotes MUST be exact substrings of the source document body
(citation integrity test). Secret-scan every document before extraction;
drop/redact credential-looking content, never index it. GeltraxGT owner only —
ingest refuses other owners.

## Retrieval (shared semantics, Python + JS)

Hybrid BM25 + TF-IDF cosine over decision title/decision/rationale/evidence,
normalised and summed. Tokeniser: lowercase alphanumeric, stopword removal,
light suffix stemming. Answer = top decisions above a relevance floor, each
with evidence quotes + source links; below floor → honest no-record answer
naming closest topics. Timeline = decisions sorted by date, filterable by repo.

## CLI

`python3 -m decisions ask "<question>" [--index data/index.json] [--top N]`
`python3 -m decisions timeline [--repo NAME]`
`python3 -m decisions ingest --owner GeltraxGT --repos a,b,c --out data/corpus.json`
`python3 -m decisions build --corpus data/corpus.json --out data/index.json`
Exit codes: 0 ok (including honest no-record), 2 usage/input error, 1 failure.
`bin/decisions` executable wrapper.

## Web UI (`web/`, Pages root redirects there)

Vanilla HTML/CSS/JS, no external resources. Immediate loading state (never
blank), designed empty/error states, ask box with example questions, cited
answer cards with evidence quotes + links, decision timeline, repo filter,
corpus stats, honest label (extractive, no LLM). Fetches `../data/index.json`.

## Slices

- A: `decisions/ingest.py`, `decisions/extract.py`, `decisions/secrets.py`, tests.
- B: `decisions/retrieval.py`, `decisions/answer.py`, `decisions/cli.py`,
  `decisions/__main__.py`, `bin/decisions`, tests.
- C: `web/index.html`, `web/style.css`, `web/app.js`, UI contract tests.
- Coordinator: repo, PRs/merges, corpus+index build, screenshots, README, Pages, verification.

## Verification bar

unittest suite green locally + CI (Python 3.10 + 3.12); fresh-clone tests;
citation spot-check (quotes exact substrings); secret scan clean; web UI
error-free in headless Chromium; live Pages 200.
