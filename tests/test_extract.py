import unittest

from decisions.extract import build_index, extract_decisions


def doc(doc_id, body, repo="ci-healer", doc_type="pr", title="A change",
        date="2026-12-12T10:00:00Z", url=None):
    return {
        "id": doc_id,
        "repo": repo,
        "type": doc_type,
        "title": title,
        "body": body,
        "url": url or "https://github.com/GeltraxGT/%s/pull/1" % repo,
        "date": date,
        "author": "GeltraxGT",
    }


class ExtractTest(unittest.TestCase):
    def test_evidence_quotes_are_exact_substrings(self):
        docs = [
            doc("a", "We decided to use SQLite instead of Postgres "
                     "because local runs must stay simple. "
                     "This keeps setup simple because there is no "
                     "server to run."),
            doc("b", "- The dashboard stays read-only and never "
                     "auto-merges a fix PR.",
                repo="paper-to-playable", doc_type="issue",
                url="https://github.com/GeltraxGT/paper-to-playable/issues/2"),
        ]
        records = extract_decisions(docs)
        self.assertTrue(records)
        bodies = {d["url"]: d["body"] for d in docs}
        for record in records:
            for evidence in record["evidence"]:
                self.assertIn(evidence["quote"], bodies[evidence["url"]])
            self.assertIn(record["decision"],
                          bodies[record["source_url"]])

    def test_alternatives_and_rationale(self):
        docs = [doc(
            "a",
            "We decided to use SQLite instead of Postgres for storage. "
            "This keeps setup simple because there is no server to run.",
        )]
        records = extract_decisions(docs)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["alternatives"][0].startswith("Postgres"))
        self.assertIn("because there is no server", records[0]["rationale"])
        self.assertIn("decision", records[0]["tags"])
        self.assertIn("alternative", records[0]["tags"])

    def test_over_alternative_and_because_clause(self):
        docs = [doc(
            "a",
            "We chose extractive answers over an LLM because citations "
            "must stay exact and verifiable.",
            doc_type="comment", title="Comment on #3",
        )]
        records = extract_decisions(docs)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["alternatives"], ["LLM"])
        self.assertIn("citations must stay exact",
                      records[0]["rationale"].lower())

    def test_rationale_sentence_is_not_a_separate_decision(self):
        docs = [doc(
            "a",
            "The healer now refuses to edit tests instead of patching "
            "them to pass. This keeps the signal honest because a green "
            "build must mean the code works.",
            title="Refuse failing-test fixes",
        )]
        records = extract_decisions(docs)
        self.assertEqual(len(records), 1)
        self.assertIn("refuses to edit tests", records[0]["decision"])
        self.assertIn("keeps the signal honest", records[0]["rationale"])

    def test_no_decision_cues_no_records(self):
        docs = [doc("a", "Fixed a typo in the header. "
                         "Updated the screenshot in the README.")]
        self.assertEqual(extract_decisions(docs), [])

    def test_at_most_three_per_document(self):
        body = " ".join([
            "We decided to keep the CLI dependency-free forever.",
            "The web UI was switched to vanilla JavaScript instead.",
            "Auto-merge is rejected and will never be enabled here.",
            "The optional LLM hook is parked and off by default now.",
            "We removed the old polling loop from the dashboard code.",
        ])
        records = extract_decisions([doc("a", body)])
        self.assertLessEqual(len(records), 3)
        self.assertTrue(records)

    def test_dedupe_merges_evidence(self):
        sentence = ("We decided that the sandbox fix PRs stay open for "
                    "human review and never auto-merge.")
        docs = [
            doc("a", sentence, date="2026-12-10T10:00:00Z",
                url="https://github.com/GeltraxGT/ci-healer/pull/1"),
            doc("b", sentence, doc_type="issue",
                date="2026-12-11T10:00:00Z",
                url="https://github.com/GeltraxGT/ci-healer/issues/9"),
        ]
        records = extract_decisions(docs)
        self.assertEqual(len(records), 1)
        self.assertEqual(len(records[0]["evidence"]), 2)
        self.assertEqual(records[0]["date"], "2026-12-10")

    def test_secret_document_is_skipped(self):
        fake = "ghp_" + "A" * 36
        docs = [
            doc("a", "We decided to rotate the token %s immediately "
                     "after it leaked into a log." % fake),
            doc("b", "We decided to keep answers extractive and cited.",
                url="https://github.com/GeltraxGT/ci-healer/pull/2"),
        ]
        records = extract_decisions(docs)
        self.assertEqual(len(records), 1)
        self.assertNotIn(fake, repr(records))
        index = build_index(docs, "GeltraxGT", ["ci-healer"])
        self.assertEqual(index["stats"]["skipped_secret_documents"], 1)

    def test_ids_sorted_by_date(self):
        docs = [
            doc("late", "We decided to add a timeline view for browsing.",
                date="2026-12-12T10:00:00Z",
                url="https://github.com/GeltraxGT/ci-healer/pull/5"),
            doc("early", "We rejected hosted search and kept it local.",
                date="2026-12-01T10:00:00Z",
                url="https://github.com/GeltraxGT/ci-healer/pull/1"),
        ]
        records = extract_decisions(docs)
        self.assertEqual([r["id"] for r in records], ["d0001", "d0002"])
        self.assertEqual(records[0]["date"], "2026-12-01")
        self.assertEqual(records[1]["date"], "2026-12-12")

    def test_code_fence_content_ignored(self):
        body = ("Example output below.\n```\n"
                "We decided this inside a code block example.\n```\n"
                "Nothing else to report in this update today.")
        self.assertEqual(extract_decisions([doc("a", body)]), [])

    def test_record_shape(self):
        records = extract_decisions([doc(
            "a", "We decided to park the hosted version for now.")])
        self.assertEqual(len(records), 1)
        self.assertEqual(
            set(records[0]),
            {"id", "repo", "date", "title", "decision", "alternatives",
             "rationale", "evidence", "source_url", "tags"},
        )
        self.assertEqual(set(records[0]["evidence"][0]),
                         {"quote", "url", "type"})


class BuildIndexTest(unittest.TestCase):
    def test_index_shape_and_stats(self):
        docs = [
            doc("a", "We decided to keep the index as plain JSON files."),
            doc("b", "Fixed a typo in the header text today.",
                doc_type="commit", title="Fix typo",
                url="https://github.com/GeltraxGT/ci-healer/commit/abc"),
        ]
        index = build_index(docs, "GeltraxGT", ["ci-healer"])
        self.assertEqual(index["owner"], "GeltraxGT")
        self.assertEqual(index["repos"], ["ci-healer"])
        self.assertIn("generated_at", index)
        self.assertEqual(index["stats"]["documents"], 2)
        self.assertEqual(index["stats"]["decisions"], 1)
        self.assertEqual(index["stats"]["by_repo"], {"ci-healer": 2})
        self.assertEqual(index["stats"]["by_type"],
                         {"commit": 1, "pr": 1})
        self.assertEqual(len(index["decisions"]), 1)

    def test_build_index_refuses_other_owner(self):
        with self.assertRaises(ValueError):
            build_index([], "someone-else", ["ci-healer"])


if __name__ == "__main__":
    unittest.main()
