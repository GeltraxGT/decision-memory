import base64
import os
import tempfile
import unittest
import urllib.error
from unittest import mock

from decisions import ingest

FAKE_TOKEN = "fake" + "-token"


def _item(number, title, body, is_pr=False):
    item = {
        "number": number,
        "title": title,
        "body": body,
        "html_url": "https://github.com/GeltraxGT/ci-healer/%s/%d" % (
            "pull" if is_pr else "issues", number),
        "created_at": "2026-12-12T10:00:00Z",
        "user": {"login": "GeltraxGT"},
    }
    if is_pr:
        item["pull_request"] = {"url": "https://api.github.com/pr"}
    return item


def fake_get_json(url, token=None):
    if "/issues/comments" in url:
        return [{
            "id": 101, "body": "We decided to keep this read-only.",
            "html_url": "https://github.com/GeltraxGT/ci-healer/issues/3#c1",
            "issue_url": "https://api.github.com/repos/GeltraxGT/ci-healer/issues/3",
            "created_at": "2026-12-12T11:00:00Z",
            "user": {"login": "GeltraxGT"},
        }]
    if "/pulls/comments" in url:
        return [{
            "id": 201, "body": "This stays extractive, never generative.",
            "path": "decisions/extract.py",
            "html_url": "https://github.com/GeltraxGT/ci-healer/pull/4#r1",
            "created_at": "2026-12-12T12:00:00Z",
            "user": {"login": "GeltraxGT"},
        }]
    if "/pulls/4/reviews" in url:
        return [{
            "id": 301, "body": "Approved; the honest no-record path stays.",
            "html_url": "https://github.com/GeltraxGT/ci-healer/pull/4#review",
            "submitted_at": "2026-12-12T13:00:00Z",
            "user": {"login": "GeltraxGT"},
        }, {
            "id": 302, "body": "",
            "html_url": "https://github.com/GeltraxGT/ci-healer/pull/4#r2",
            "submitted_at": "2026-12-12T13:05:00Z",
            "user": {"login": "GeltraxGT"},
        }]
    if "/issues?" in url:
        return [
            _item(3, "Should answers be extractive?",
                  "We decided answers stay extractive."),
            _item(4, "Add timeline", "Timeline decided for v1.", is_pr=True),
        ]
    if "/commits" in url:
        return [{
            "sha": "abc123def4567890",
            "html_url": "https://github.com/GeltraxGT/ci-healer/commit/abc123",
            "author": {"login": "GeltraxGT"},
            "commit": {
                "message": "Keep index as JSON\n\nDecided against a database.",
                "author": {"name": "GeltraxGT",
                           "date": "2026-12-12T09:00:00Z"},
            },
        }]
    if url.endswith("/readme"):
        return {
            "name": "README.md",
            "html_url": "https://github.com/GeltraxGT/ci-healer/blob/main/README.md",
            "content": base64.b64encode(
                b"# CI Healer\n\nWe decided to never auto-merge fixes.\n"
            ).decode("ascii"),
        }
    raise AssertionError("unexpected url: " + url)


class FetchCorpusTest(unittest.TestCase):
    def test_refuses_other_owner_without_network(self):
        with mock.patch.object(ingest, "_get_json") as get_json:
            with self.assertRaises(ValueError):
                ingest.fetch_corpus("someone-else", ["ci-healer"])
            get_json.assert_not_called()

    def test_parses_all_document_types(self):
        with mock.patch.object(ingest, "_get_json", side_effect=fake_get_json):
            docs = ingest.fetch_corpus("GeltraxGT", ["ci-healer"],
                                       token=FAKE_TOKEN)
        by_type = {}
        for doc in docs:
            by_type.setdefault(doc["type"], []).append(doc)
            self.assertEqual(
                set(doc),
                {"id", "repo", "type", "title", "body", "url", "date",
                 "author"},
            )
            self.assertEqual(doc["repo"], "ci-healer")
        self.assertEqual(sorted(by_type),
                         ["comment", "commit", "issue", "pr", "readme",
                          "review"])
        # PR separated from issues via the pull_request key.
        self.assertEqual(by_type["issue"][0]["id"], "ci-healer:issue:3")
        self.assertEqual(by_type["pr"][0]["id"], "ci-healer:pr:4")
        # Issue comment + review comment + non-empty review only.
        self.assertEqual(len(by_type["comment"]), 1)
        self.assertEqual(len(by_type["review"]), 2)
        # Commit message is the body; first line is the title.
        self.assertEqual(by_type["commit"][0]["title"],
                         "Keep index as JSON")
        self.assertIn("Decided against a database.",
                      by_type["commit"][0]["body"])
        # README decoded from base64 contents API payload.
        self.assertIn("never auto-merge", by_type["readme"][0]["body"])
        self.assertEqual(by_type["readme"][0]["id"], "ci-healer:readme")

    def test_pagination_and_max_per_type(self):
        pages = {
            1: [_item(1, "One", "body one"), _item(2, "Two", "body two")],
            2: [_item(3, "Three", "body three")],
        }

        def paged(url, token=None):
            if "/issues?" in url:
                page = int(url.rsplit("page=", 1)[1])
                return pages.get(page, [])
            if url.endswith("/readme"):
                raise urllib.error.HTTPError(url, 404, "Not Found",
                                             None, None)
            return []

        with mock.patch.object(ingest, "_get_json", side_effect=paged):
            docs = ingest.fetch_corpus("GeltraxGT", ["ci-healer"],
                                       token=FAKE_TOKEN, max_per_type=2)
        issues = [d for d in docs if d["type"] == "issue"]
        # per_page=2, page 1 full so page 2 is fetched, cap keeps 2.
        self.assertEqual([d["id"] for d in issues],
                         ["ci-healer:issue:1", "ci-healer:issue:2"])

    def test_missing_readme_is_tolerated(self):
        def no_readme(url, token=None):
            if url.endswith("/readme"):
                raise urllib.error.HTTPError(url, 404, "Not Found",
                                             None, None)
            return []

        with mock.patch.object(ingest, "_get_json", side_effect=no_readme):
            docs = ingest.fetch_corpus("GeltraxGT", ["empty-repo"],
                                       token=FAKE_TOKEN)
        self.assertEqual(docs, [])


class CorpusFileTest(unittest.TestCase):
    def test_save_load_roundtrip(self):
        docs = [{"id": "x:pr:1", "repo": "x", "type": "pr", "title": "t",
                 "body": "b", "url": "u", "date": "2026-12-12",
                 "author": "GeltraxGT"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nested", "corpus.json")
            ingest.save_corpus(docs, path)
            self.assertEqual(ingest.load_corpus(path), docs)


if __name__ == "__main__":
    unittest.main()
