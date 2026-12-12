# Decision Memory

**Ask "why did we…?" — get the recorded decision, quoted and cited.**

RAG over project decisions from **GeltraxGT repositories only**: issues, pull
requests, comments, reviews, commit messages and README/CONTRACT decision
sections are ingested, decision records are extracted with exact-substring
evidence quotes, and questions are answered extractively with hybrid
BM25 + TF-IDF retrieval. No LLM required, nothing generated — and when the
history doesn't cover a question, it says so instead of inventing an answer.

**Live:** https://geltraxgt.github.io/decision-memory/

![Decision Memory answering with cited evidence](docs/screenshots/answer.png)

## Corpus (shipped index)

- **298 documents** from **14 GeltraxGT repos** — 247 commits, 17 PRs,
  14 issues, 17 README/CONTRACT files, 3 comments
- **58 decision records** extracted, each with evidence quotes verified as
  exact substrings of their source (60/60 checked)
- Secret scan clean; 0 documents skipped as credential-bearing
- Repos: ci-healer, ci-healer-sandbox, paper-to-playable,
  agent-swarm-theatre, School-Everything, uniminute_New, App_UI, 3jsFun2,
  skills-test, Forge-A-Self-Evolving-Software-Engineering-System,
  UiSkill-ParellyTest, Gmail-Dectection, School_App_UI, decision-memory

## Example questions (real answers from the shipped index)

- **"Why does CI Healer never auto-merge?"** → *"CI Healer never
  auto-merges: this PR stays open until a human reviews the change and merges
  it (or closes it) themselves."* — quoted from
  [ci-healer-sandbox PR #1](https://github.com/GeltraxGT/ci-healer-sandbox/pull/1)
- **"What happens when an algorithm is unknown?"** → *"…honestly refuses
  papers whose algorithm it doesn't know."* — quoted from the
  [paper-to-playable README](https://github.com/GeltraxGT/paper-to-playable/blob/main/README.md)
- **"Why were games deferred?"** → honest **no record**: that decision lives
  outside the GeltraxGT corpus, so Decision Memory names its closest topics
  instead of fabricating an answer.

![Decision timeline](docs/screenshots/timeline.png)

## Quickstart

```bash
git clone https://github.com/GeltraxGT/decision-memory.git
cd decision-memory
./bin/decisions ask "Why does CI Healer never auto-merge?"
./bin/decisions timeline --repo ci-healer
python3 -m unittest discover -s tests   # 88 tests
```

Rebuild the index from live GitHub data (GeltraxGT only — other owners are
refused):

```bash
export GITHUB_TOKEN=...   # optional, raises rate limits
./bin/decisions ingest --owner GeltraxGT --repos ci-healer,paper-to-playable --out data/corpus.json
./bin/decisions build --corpus data/corpus.json --out data/index.json
```

Exit codes: `0` ok (including honest no-record), `2` usage/input error,
`1` failure.

## How it works

1. **Ingest** (`decisions/ingest.py`) — GitHub API: issues, PRs, comments,
   reviews, commits, READMEs. Owner is hard-restricted to GeltraxGT.
2. **Secret scan** (`decisions/secrets.py`) — credential-looking documents
   are skipped before extraction; findings report kind only, never values.
3. **Extract** (`decisions/extract.py`) — weighted decision-cue scoring
   (decided / instead of / parked / rejected / off by default / never …)
   into records with decision, alternatives, rationale, tags and
   exact-substring evidence quotes.
4. **Retrieve** (`decisions/retrieval.py`, mirrored in `web/app.js`) —
   hybrid BM25 + TF-IDF cosine, field-weighted, with a relevance floor
   below which the answer is an honest no-record.
5. **Answer** (`decisions/answer.py`) — extractive cited cards + a
   chronological decision timeline. The web UI is vanilla HTML/CSS/JS with
   a loading skeleton, example questions, repo filter and no external
   resources.

## Honest limits

- Extraction is heuristic cue-matching, not semantic understanding: a
  decision phrased without cue words can be missed, and a cue sentence can
  be a weak "decision". Evidence quotes are always exact, so you can judge.
- Corpus is capped (100 documents per type per repo) and GeltraxGT-only by
  design; decisions recorded elsewhere honestly return no-record.
- Commit messages dominate the corpus (247/298), so PR/issue rationale is
  thinner than the timeline suggests.
- Optional bring-your-own-key LLM synthesis is allowed by the contract but
  **not included** in this version; answers are extractive only.

## What it could become

- A decision-diff view: how a stance changed across months, with the
  superseding record linked.
- Ingest of ADRs and design docs from every GT repo as they appear.
- A weekly "decisions made" digest issue, generated from new records.
- Cross-links into Commit Archaeologist-style excavation per decision.

## Crazy Concepts series

Sibling of Ask My Repos, Commit Archaeologist, CI Healer, Paper-to-Playable
and Agent Swarm Theatre — real working demos, honest limits, verified
claims. MIT licensed.
