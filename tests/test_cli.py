import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from decisions.cli import main

try:
    from test_retrieval import fixture_decisions
except ImportError:  # run as tests.test_cli from the repo root
    from tests.test_retrieval import fixture_decisions


def run_cli(argv):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), \
            contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.index_path = os.path.join(self.tmp.name, "index.json")
        index = {
            "generated_at": "2026-12-12T00:00:00Z",
            "owner": "GeltraxGT",
            "repos": ["ci-healer", "decision-memory"],
            "stats": {"documents": 5, "decisions": 5,
                      "by_repo": {}, "by_type": {}},
            "decisions": fixture_decisions(),
        }
        with open(self.index_path, "w", encoding="utf-8") as handle:
            json.dump(index, handle)

    def test_ask_found_exit_0_with_citations(self):
        code, out, _ = run_cli([
            "ask", "Why did we choose SQLite for storage?",
            "--index", self.index_path,
        ])
        self.assertEqual(code, 0)
        self.assertIn("Use SQLite for local decision storage", out)
        self.assertIn(
            "https://github.com/GeltraxGT/ci-healer/pull/4", out
        )

    def test_ask_no_record_still_exit_0(self):
        code, out, _ = run_cli([
            "ask", "quantum blockchain marketing strategy",
            "--index", self.index_path,
        ])
        self.assertEqual(code, 0)
        self.assertIn("No record found", out)

    def test_ask_unquoted_question_words_are_joined(self):
        code, out, _ = run_cli([
            "ask", "why", "sqlite", "storage",
            "--index", self.index_path,
        ])
        self.assertEqual(code, 0)
        self.assertIn("SQLite", out)

    def test_timeline_exit_0_and_repo_filter(self):
        code, out, _ = run_cli(["timeline", "--index", self.index_path])
        self.assertEqual(code, 0)
        self.assertIn("2026-10", out)
        self.assertIn("2026-12", out)

        code, out, _ = run_cli([
            "timeline", "--repo", "ci-healer",
            "--index", self.index_path,
        ])
        self.assertEqual(code, 0)
        self.assertIn("Never auto-merge", out)
        self.assertNotIn("Extractive answers", out)

    def test_missing_index_is_usage_error_2(self):
        missing = os.path.join(self.tmp.name, "nope.json")
        code, _, err = run_cli(["ask", "why sqlite?", "--index", missing])
        self.assertEqual(code, 2)
        self.assertIn("index not found", err)
        code, _, _ = run_cli(["timeline", "--index", missing])
        self.assertEqual(code, 2)

    def test_malformed_index_is_usage_error_2(self):
        bad = os.path.join(self.tmp.name, "bad.json")
        with open(bad, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        code, _, err = run_cli(["ask", "why?", "--index", bad])
        self.assertEqual(code, 2)
        self.assertIn("not valid JSON", err)

        shapeless = os.path.join(self.tmp.name, "shapeless.json")
        with open(shapeless, "w", encoding="utf-8") as handle:
            json.dump({"nope": True}, handle)
        code, _, _ = run_cli(["timeline", "--index", shapeless])
        self.assertEqual(code, 2)

    def test_bad_arguments_are_usage_error_2(self):
        for argv in ([], ["bogus"], ["ask"], ["ask", "why?", "--top", "0"],
                     ["ask", "why?", "--top", "banana"],
                     ["ingest"], ["ingest", "--repos", " , "]):
            code, _, _ = run_cli(argv)
            self.assertEqual(code, 2, argv)

    def test_help_exit_0(self):
        code, out, _ = run_cli(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("ask", out)

    def test_ingest_refuses_other_owner(self):
        code, _, err = run_cli([
            "ingest", "--owner", "someone-else", "--repos", "ci-healer",
        ])
        self.assertEqual(code, 2)
        self.assertIn("GeltraxGT", err)

    def test_build_missing_corpus_is_usage_error_2(self):
        code, _, err = run_cli([
            "build", "--corpus", os.path.join(self.tmp.name, "nope.json"),
        ])
        self.assertEqual(code, 2)
        self.assertIn("corpus not found", err)

    def test_ingest_lazy_dispatch(self):
        calls = {}

        def fake_ingest(owner, repos, out):
            calls.update(owner=owner, repos=repos, out=out)

        module = types.ModuleType("decisions.ingest")
        module.ingest = fake_ingest
        out_path = os.path.join(self.tmp.name, "corpus.json")
        with mock.patch.dict(sys.modules, {"decisions.ingest": module}):
            code, _, _ = run_cli([
                "ingest", "--owner", "GeltraxGT",
                "--repos", "ci-healer, decision-memory",
                "--out", out_path,
            ])
        self.assertEqual(code, 0)
        self.assertEqual(calls["owner"], "GeltraxGT")
        self.assertEqual(calls["repos"], ["ci-healer", "decision-memory"])
        self.assertEqual(calls["out"], out_path)

    def test_build_lazy_dispatch_writes_returned_index(self):
        corpus_path = os.path.join(self.tmp.name, "corpus.json")
        with open(corpus_path, "w", encoding="utf-8") as handle:
            json.dump([], handle)
        out_path = os.path.join(self.tmp.name, "built-index.json")

        def fake_build_index(corpus):
            # Does not accept `out`: the CLI must write the returned data.
            return {"decisions": [], "built_from": corpus}

        module = types.ModuleType("decisions.extract")
        module.build_index = fake_build_index
        with mock.patch.dict(sys.modules, {"decisions.extract": module}):
            code, _, _ = run_cli([
                "build", "--corpus", corpus_path, "--out", out_path,
            ])
        self.assertEqual(code, 0)
        with open(out_path, "r", encoding="utf-8") as handle:
            written = json.load(handle)
        self.assertEqual(written["built_from"], corpus_path)

    def test_ingest_failure_is_exit_1(self):
        module = types.ModuleType("decisions.ingest")

        def boom(owner, repos, out):
            raise RuntimeError("network exploded")

        module.ingest = boom
        with mock.patch.dict(sys.modules, {"decisions.ingest": module}):
            code, _, err = run_cli([
                "ingest", "--repos", "ci-healer",
                "--out", os.path.join(self.tmp.name, "corpus.json"),
            ])
        self.assertEqual(code, 1)
        self.assertIn("network exploded", err)


if __name__ == "__main__":
    unittest.main()
