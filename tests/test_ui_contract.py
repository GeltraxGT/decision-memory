"""UI contract tests for Decision Memory (Worker C slice).

Asserts the binding contract for web/: vanilla files exist, no external
resources, immediate loading skeleton, required element ids, index fetch
paths, honest labelling, and the no-record state. Standard library only.
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
INDEX_HTML = WEB / "index.html"
STYLE_CSS = WEB / "style.css"
APP_JS = WEB / "app.js"


def read(path):
    return path.read_text(encoding="utf-8")


class TestFilesExist(unittest.TestCase):
    def test_web_files_exist_and_are_nonempty(self):
        for path in (INDEX_HTML, STYLE_CSS, APP_JS):
            with self.subTest(path=str(path)):
                self.assertTrue(path.is_file(), f"missing {path}")
                self.assertGreater(path.stat().st_size, 0, f"empty {path}")

    def test_html_references_local_css_and_js_only(self):
        html = read(INDEX_HTML)
        self.assertIn('href="style.css"', html)
        self.assertIn('src="app.js"', html)


class TestNoExternalResources(unittest.TestCase):
    def test_no_external_urls_except_github_citations_in_js(self):
        for path in (INDEX_HTML, STYLE_CSS, APP_JS):
            text = read(path)
            for url in re.findall(r"https?://[^\s\"'<>)]+", text):
                with self.subTest(path=path.name, url=url):
                    # The only permitted absolute URL anywhere is the
                    # github.com prefix app.js uses to validate citation
                    # links before rendering them.
                    self.assertEqual(path, APP_JS)
                    self.assertTrue(
                        url.startswith("https://github.com/"),
                        f"external URL {url} in {path.name}",
                    )

    def test_no_cdn_font_or_image_references(self):
        html = read(INDEX_HTML).lower()
        css = read(STYLE_CSS).lower()
        js = read(APP_JS).lower()
        for marker in ("cdn", "googleapis", "gstatic", "unpkg", "jsdelivr"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, html)
                self.assertNotIn(marker, css)
                self.assertNotIn(marker, js)
        self.assertNotIn("@import", css)
        self.assertNotIn("url(", css)
        self.assertNotIn("<img", html)
        # No protocol-relative or absolute src/href in the HTML.
        for attr in re.findall(r'(?:src|href)="([^"]+)"', read(INDEX_HTML)):
            with self.subTest(attr=attr):
                self.assertFalse(attr.startswith(("http://", "https://", "//")))


class TestLoadingAndStates(unittest.TestCase):
    def test_immediate_loading_skeleton_in_html(self):
        html = read(INDEX_HTML)
        self.assertIn('id="loading-state"', html)
        self.assertIn("Loading decision index", html)
        self.assertIn("skeleton", html)
        # Skeleton is visible by default (not hidden) so the page is never
        # blank before app.js runs.
        loading_tag = re.search(r'<section[^>]*id="loading-state"[^>]*>', html)
        self.assertIsNotNone(loading_tag)
        self.assertNotIn("hidden", loading_tag.group(0))

    def test_error_and_empty_states_present(self):
        html = read(INDEX_HTML)
        self.assertIn('id="error-state"', html)
        self.assertIn("Could not load the decision index", html)
        self.assertIn('id="retry-button"', html)
        self.assertIn('id="empty-state"', html)
        self.assertIn("No decisions recorded yet", html)

    def test_no_record_text_present(self):
        js = read(APP_JS)
        self.assertIn("No record found", js)
        self.assertIn("will not guess", js)
        self.assertIn('id="no-record"', read(INDEX_HTML))

    def test_honest_label_present(self):
        html = read(INDEX_HTML)
        self.assertIn(
            "Extractive RAG over GeltraxGT project decisions — cited answers, no LLM",
            html,
        )


class TestRequiredElements(unittest.TestCase):
    REQUIRED_IDS = (
        "loading-state",
        "error-state",
        "error-message",
        "error-detail",
        "retry-button",
        "empty-state",
        "app",
        "corpus-stats",
        "stat-documents",
        "stat-decisions",
        "stat-repos",
        "stat-generated",
        "ask-form",
        "ask-input",
        "ask-button",
        "example-chips",
        "answers-heading",
        "answer-status",
        "answers",
        "no-record",
        "timeline-heading",
        "repo-filter",
        "timeline-status",
        "timeline",
        "timeline-empty",
    )

    def test_required_element_ids(self):
        html = read(INDEX_HTML)
        for element_id in self.REQUIRED_IDS:
            with self.subTest(element_id=element_id):
                self.assertIn(f'id="{element_id}"', html)

    def test_example_question_chips(self):
        html = read(INDEX_HTML)
        for question in (
            "Why does CI Healer never auto-merge?",
            "What happens when an algorithm is unknown?",
            "Why extractive answers instead of generated?",
        ):
            with self.subTest(question=question):
                self.assertIn(question, html)

    def test_accessibility_hooks(self):
        html = read(INDEX_HTML)
        css = read(STYLE_CSS)
        self.assertIn('<label for="ask-input">', html)
        self.assertIn('<label for="repo-filter">', html)
        self.assertIn('aria-live="polite"', html)
        self.assertIn('role="status"', html)
        self.assertIn(":focus-visible", css)
        self.assertIn("prefers-reduced-motion", css)


class TestRetrievalContract(unittest.TestCase):
    def test_fetch_paths_both_tried(self):
        js = read(APP_JS)
        self.assertIn('"../data/index.json"', js)
        self.assertIn('"./data/index.json"', js)
        self.assertIn("fetch(", js)

    def test_hybrid_retrieval_semantics_present(self):
        js = read(APP_JS)
        self.assertIn("BM25", js)
        self.assertIn("cosine", js)
        self.assertIn("STOPWORDS", js)
        self.assertIn("function tokenise", js)
        self.assertIn("function stem", js)
        # Field weights: title x3, decision x2.
        self.assertRegex(js, r"title:\s*3")
        self.assertRegex(js, r"decision:\s*2")
        # Relevance floor drives the honest no-record path.
        self.assertIn("RELEVANCE_FLOOR", js)

    def test_no_unescaped_injection(self):
        js = read(APP_JS)
        self.assertNotRegex(js, r"\.innerHTML\b")
        self.assertNotRegex(js, r"\.outerHTML\b")
        self.assertNotIn("insertAdjacentHTML", js)
        self.assertNotIn("document.write", js)
        self.assertIn("textContent", js)

    def test_evidence_and_timeline_rendering(self):
        js = read(APP_JS)
        self.assertIn("blockquote", js)
        self.assertIn("View in timeline", js)
        self.assertIn("aria-expanded", js)
        self.assertIn("is-highlighted", js)


if __name__ == "__main__":
    unittest.main()
