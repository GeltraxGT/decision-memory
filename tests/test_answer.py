import unittest

from decisions.answer import (
    RELEVANCE_FLOOR,
    answer_question,
    format_answer,
    format_timeline,
)
try:
    from test_retrieval import fixture_decisions
except ImportError:  # run as tests.test_answer from the repo root
    from tests.test_retrieval import fixture_decisions


def fixture_index():
    decisions = fixture_decisions()
    return {
        "generated_at": "2026-12-12T00:00:00Z",
        "owner": "GeltraxGT",
        "repos": ["ci-healer", "decision-memory", "paper-to-playable"],
        "stats": {"documents": 5, "decisions": len(decisions),
                  "by_repo": {}, "by_type": {}},
        "decisions": decisions,
    }


class AnswerQuestionTests(unittest.TestCase):
    def setUp(self):
        self.index = fixture_index()

    def test_found_answer_with_cited_result(self):
        result = answer_question(
            self.index, "Why did we choose SQLite for storage?"
        )
        self.assertTrue(result["found"])
        self.assertEqual(result["question"],
                         "Why did we choose SQLite for storage?")
        self.assertTrue(result["results"])
        top = result["results"][0]
        self.assertEqual(top["id"], "d0001")
        self.assertGreaterEqual(top["score"], RELEVANCE_FLOOR)
        self.assertEqual(
            top["evidence"][0]["url"],
            "https://github.com/GeltraxGT/ci-healer/pull/4",
        )
        self.assertIn("Found", result["message"])

    def test_top_limits_results(self):
        result = answer_question(
            self.index, "decision storage review canvas ingest", top=2
        )
        self.assertLessEqual(len(result["results"]), 2)

    def test_no_record_when_no_term_overlaps(self):
        result = answer_question(
            self.index, "What did we decide about quantum blockchain?"
        )
        self.assertFalse(result["found"])
        self.assertEqual(result["results"], [])
        self.assertIn("No record found", result["message"])
        # Closest topics are named: a top tag and a repo from the index.
        self.assertIn("ci-healer", result["message"])
        self.assertTrue(
            any(tag in result["message"]
                for tag in ("storage", "sqlite", "review", "citations"))
        )

    def test_no_record_when_match_is_below_relevance_floor(self):
        # "portable" occurs once in d0001; the rest of the question is
        # about things the index knows nothing about.
        result = answer_question(
            self.index,
            "portable kubernetes billing invoices payroll marketing "
            "analytics",
        )
        self.assertFalse(result["found"])
        self.assertEqual(result["results"], [])
        self.assertIn("No record found", result["message"])

    def test_no_record_on_empty_index(self):
        result = answer_question({"decisions": []}, "why sqlite?")
        self.assertFalse(result["found"])
        self.assertIn("empty", result["message"])

    def test_blank_question_and_bad_top_raise(self):
        with self.assertRaises(ValueError):
            answer_question(self.index, "   ")
        with self.assertRaises(ValueError):
            answer_question(self.index, "why sqlite?", top=0)

    def test_bare_decision_list_accepted_as_index(self):
        result = answer_question(
            fixture_decisions(), "why did we choose SQLite for storage?"
        )
        self.assertTrue(result["found"])


class FormatAnswerTests(unittest.TestCase):
    def setUp(self):
        self.index = fixture_index()

    def test_citation_formatting_contains_quote_and_urls(self):
        text = format_answer(answer_question(
            self.index, "Why did we choose SQLite for storage?"
        ))
        self.assertIn("Use SQLite for local decision storage", text)
        self.assertIn(
            '"SQLite keeps this portable with zero server setup"', text
        )
        self.assertIn(
            "https://github.com/GeltraxGT/ci-healer/pull/4", text
        )
        self.assertIn("PostgreSQL server database", text)
        self.assertIn("ci-healer", text)
        self.assertIn("2026-11-03", text)

    def test_no_record_formatting_is_honest(self):
        text = format_answer(answer_question(
            self.index, "quantum blockchain marketing strategy"
        ))
        self.assertIn("No record found", text)
        self.assertNotIn("Evidence:", text)


class FormatTimelineTests(unittest.TestCase):
    def setUp(self):
        self.index = fixture_index()

    def test_chronological_order_grouped_by_month(self):
        text = format_timeline(self.index)
        positions = [
            text.index(month)
            for month in ("2026-10", "2026-11", "2026-12")
        ]
        self.assertEqual(positions, sorted(positions))
        # Within December, 12-01 < 12-10 < 12-12.
        december = [
            text.index(day)
            for day in ("2026-12-01", "2026-12-10", "2026-12-12")
        ]
        self.assertEqual(december, sorted(december))
        self.assertIn("5 decisions", text)

    def test_repo_filter(self):
        text = format_timeline(self.index, repo="ci-healer")
        self.assertIn("Use SQLite for local decision storage", text)
        self.assertIn("Never auto-merge fix pull requests", text)
        self.assertNotIn("Extractive answers without an LLM", text)
        self.assertIn("2 decisions", text)

    def test_unknown_repo_names_available_repos(self):
        text = format_timeline(self.index, repo="no-such-repo")
        self.assertIn("No decisions recorded for repo 'no-such-repo'", text)
        self.assertIn("ci-healer", text)

    def test_empty_index_timeline(self):
        text = format_timeline({"decisions": []})
        self.assertIn("No decisions recorded yet", text)


if __name__ == "__main__":
    unittest.main()
