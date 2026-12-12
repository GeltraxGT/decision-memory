import unittest

from decisions.retrieval import Retriever, stem, tokenize


def fixture_decisions():
    return [
        {
            "id": "d0001",
            "repo": "ci-healer",
            "date": "2026-11-03",
            "title": "Use SQLite for local decision storage",
            "decision": "We chose SQLite to store decisions locally in a "
                        "single portable file.",
            "alternatives": ["PostgreSQL server database", "Plain JSON files"],
            "rationale": "SQLite needs no server, keeps storage portable, "
                         "and queries stay fast for a small corpus.",
            "evidence": [{
                "quote": "SQLite keeps this portable with zero server setup",
                "url": "https://github.com/GeltraxGT/ci-healer/pull/4",
                "type": "pr",
            }],
            "source_url": "https://github.com/GeltraxGT/ci-healer/pull/4",
            "tags": ["storage", "sqlite"],
        },
        {
            "id": "d0002",
            "repo": "ci-healer",
            "date": "2026-12-12",
            "title": "Never auto-merge fix pull requests",
            "decision": "Fix pull requests stay open for human review and "
                        "are never auto-merged.",
            "alternatives": ["Auto-merge when checks pass"],
            "rationale": "A human must review generated fixes before they "
                         "land on main.",
            "evidence": [{
                "quote": "never auto-merges; fix PRs are left open for review",
                "url": "https://github.com/GeltraxGT/ci-healer/pull/7",
                "type": "pr",
            }],
            "source_url": "https://github.com/GeltraxGT/ci-healer/pull/7",
            "tags": ["review", "safety"],
        },
        {
            "id": "d0003",
            "repo": "decision-memory",
            "date": "2026-12-01",
            "title": "Extractive answers without an LLM",
            "decision": "Answers quote recorded decisions with citations "
                        "instead of generating text with a language model.",
            "alternatives": ["Hosted LLM summarisation"],
            "rationale": "Extractive citations cannot invent a rationale "
                         "that was never recorded.",
            "evidence": [{
                "quote": "extractive, cited answer; honest no-record path",
                "url": "https://github.com/GeltraxGT/decision-memory/issues/1",
                "type": "issue",
            }],
            "source_url": "https://github.com/GeltraxGT/decision-memory/issues/1",
            "tags": ["retrieval", "citations"],
        },
        {
            "id": "d0004",
            "repo": "paper-to-playable",
            "date": "2026-10-15",
            "title": "Render the BOIDS demo on canvas",
            "decision": "The BOIDS flocking demo renders on a 2D canvas "
                        "rather than WebGL.",
            "alternatives": ["WebGL renderer"],
            "rationale": "Canvas is simpler and fast enough for a few "
                         "hundred boids.",
            "evidence": [{
                "quote": "canvas keeps the demo dependency-free",
                "url": "https://github.com/GeltraxGT/paper-to-playable/pull/2",
                "type": "pr",
            }],
            "source_url": "https://github.com/GeltraxGT/paper-to-playable/pull/2",
            "tags": ["rendering", "demo"],
        },
        {
            "id": "d0005",
            "repo": "decision-memory",
            "date": "2026-12-10",
            "title": "Cache GitHub API responses during ingest",
            "decision": "Ingest caches GitHub API responses on disk so "
                        "rebuilds do not refetch every repo.",
            "alternatives": ["Refetch everything on each build"],
            "rationale": "Caching keeps rebuilds fast and avoids rate limits.",
            "evidence": [{
                "quote": "cache responses so a rebuild is cheap",
                "url": "https://github.com/GeltraxGT/decision-memory/pull/3",
                "type": "pr",
            }],
            "source_url": "https://github.com/GeltraxGT/decision-memory/pull/3",
            "tags": ["ingest", "caching"],
        },
    ]


class TokenizeTests(unittest.TestCase):
    def test_lowercase_alphanumeric_and_stopwords(self):
        self.assertEqual(
            tokenize("Why did we choose the Database?"),
            ["choose", "database"],
        )
        self.assertEqual(tokenize("CI-Healer, v2!"), ["ci", "healer", "v2"])

    def test_negation_is_not_a_stopword(self):
        self.assertIn("not", tokenize("why not Postgres"))
        self.assertIn("never", tokenize("never auto-merge"))

    def test_stemming_suffixes(self):
        self.assertEqual(stem("running"), "run")
        self.assertEqual(stem("stopped"), "stop")
        self.assertEqual(stem("merged"), stem("merging"))
        self.assertEqual(stem("classes"), "class")
        self.assertEqual(stem("choices"), "choice")
        self.assertEqual(stem("decisions"), "decision")
        self.assertEqual(stem("uses"), "use")

    def test_empty_and_non_string_input(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize(None), [])
        self.assertEqual(tokenize("the and of"), [])


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.retriever = Retriever(fixture_decisions())

    def test_ranking_sanity(self):
        results = self.retriever.search(
            "Why did we choose SQLite for storage?"
        )
        self.assertTrue(results)
        self.assertEqual(results[0][0]["id"], "d0001")

        results = self.retriever.search("why not auto-merge pull requests")
        self.assertEqual(results[0][0]["id"], "d0002")

        results = self.retriever.search("canvas rendering for boids")
        self.assertEqual(results[0][0]["id"], "d0004")

    def test_scores_bounded_and_descending(self):
        results = self.retriever.search("decision storage review canvas")
        scores = [score for _, score in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for score in scores:
            self.assertGreater(score, 0)
            self.assertLessEqual(score, 1.0)

    def test_no_overlap_returns_nothing(self):
        self.assertEqual(
            self.retriever.search("quantum blockchain marketing"), []
        )
        self.assertFalse(
            self.retriever.has_overlap("quantum blockchain marketing")
        )
        self.assertTrue(self.retriever.has_overlap("sqlite storage"))

    def test_empty_query_and_top(self):
        self.assertEqual(self.retriever.search(""), [])
        self.assertEqual(self.retriever.search("the and of"), [])
        self.assertEqual(self.retriever.search("storage", top=0), [])
        self.assertLessEqual(
            len(self.retriever.search("decision", top=2)), 2
        )

    def test_empty_corpus(self):
        self.assertEqual(Retriever([]).search("sqlite"), [])
        self.assertEqual(Retriever(None).search("sqlite"), [])

    def test_title_match_outweighs_rationale_mention(self):
        decisions = [
            {
                "id": "d0001", "repo": "a", "date": "2026-01-01",
                "title": "Adopt websocket transport",
                "decision": "Use the new transport everywhere.",
                "rationale": "It fits the realtime needs of the product.",
                "alternatives": [], "evidence": [],
            },
            {
                "id": "d0002", "repo": "a", "date": "2026-01-02",
                "title": "Keep polling transport",
                "decision": "Keep the existing transport everywhere.",
                "rationale": "A websocket was considered for the realtime "
                             "needs of the product.",
                "alternatives": [], "evidence": [],
            },
        ]
        results = Retriever(decisions).search("websocket")
        self.assertEqual([d["id"] for d, _ in results], ["d0001", "d0002"])

    def test_deterministic_tie_break_by_date_then_id(self):
        base = {
            "repo": "a",
            "title": "Use SQLite storage",
            "decision": "SQLite stores the decisions.",
            "rationale": "Portable file storage.",
            "alternatives": [],
            "evidence": [],
        }
        decisions = [
            dict(base, id="d0002", date="2026-02-01"),
            dict(base, id="d0001", date="2026-02-01"),
            dict(base, id="d0003", date="2026-01-01"),
        ]
        results = Retriever(decisions).search("sqlite storage")
        self.assertEqual(
            [d["id"] for d, _ in results], ["d0003", "d0001", "d0002"]
        )


if __name__ == "__main__":
    unittest.main()
