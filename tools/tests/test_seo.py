from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from html import escape
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_seo
import build_search_pages
from seo_metadata import page_title
from build_knowledge_map import frontmatter


class SeoTests(unittest.TestCase):
    def test_all_three_regressions_fail_in_rendered_html(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "_data").mkdir()
            site = root / "_site"
            site.mkdir()
            rows = {
                "short-title": ("x" * 49, "a" * 155),
                "short-description": ("x" * 50, "b" * 149),
                "duplicate-one": ("x" * 50, "Topic-specific guide " + "c" * 135),
                "duplicate-two": ("x" * 50, "topic-specific guide  " + "c" * 135),
                "valid": ("x" * 50, "d" * 155),
            }
            metadata = {}
            for name, (title, description) in rows.items():
                metadata[name + ".md"] = {"title": title, "description": description}
                (site / (name + ".html")).write_text(f'<title>{title}</title><meta name="description" content="{description}">')
            (root / "_data/page_meta.json").write_text(json.dumps(metadata))
            _, failures = check_seo.check(root)
            self.assertTrue(any("duplicate description" in error for error in failures))
            pages = {row["route"]: row for row in check_seo.audit_published(root, site_dir=site)["pages"]}
            self.assertTrue(any("title too short" in error for error in pages["short-title.html"]["errors"]))
            self.assertTrue(any("description length" in error for error in pages["short-description.html"]["errors"]))
            for name in ("duplicate-one", "duplicate-two"):
                self.assertTrue(any("duplicate description" in error for error in pages[name + ".html"]["errors"]))
            self.assertEqual([], pages["valid.html"]["errors"])

    def test_short_titles_keep_subject_and_add_reading_context(self):
        for title in ("第 3 章评价体系阅读地图｜推荐系统工业架构与核心算法", "Feature Freshness Guide", "x" * 49):
            with self.subTest(title=title):
                result = page_title(title)
                self.assertTrue(result.startswith(title))
                self.assertTrue(50 <= len(result) <= 60, result)
                self.assertEqual(result, page_title(result))
        long_title = "A topic-specific title with detailed source and chapter context " * 2
        self.assertEqual(long_title.strip(), page_title(long_title))

    def test_title_length_gate_rejects_previous_minimum(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "_data").mkdir()
            for length in (30, 49, 50, 60):
                with self.subTest(length=length):
                    row = {"title": "x" * length, "description": "y" * 155}
                    (root / "_data/page_meta.json").write_text(json.dumps({"guide.md": row}))
                    _, failures = check_seo.check(root)
                    self.assertEqual(length < 50, any("title too short" in error for error in failures))

    def test_workspace_build_is_not_discovered_as_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "_data").mkdir()
            title = "Recommendation system engineering and learning guide with PDF sources"
            description = "A topic-specific recommendation guide to feature consistency and serving validation with PDF evidence. Check inputs, prerequisites and outputs in the source."
            (root / "_data/page_meta.json").write_text(json.dumps({"guide.md": {"title": title, "description": description}}))
            html = f'<title>{title}</title><meta name="description" content="{description}">'
            (root / "index.html").write_text(html.replace(description, description.replace("topic-specific", "entry-specific")))
            site = root / "github/runner_temp/recsys-site"
            site.mkdir(parents=True)
            (site / "guide.html").write_text(html)
            (site / "index.html").write_text((root / "index.html").read_text())
            report = check_seo.audit_published(root, site_dir=site)
            self.assertEqual(2, report["page_count"])
            self.assertEqual(0, report["failed_pages"])
            self.assertEqual({"", "guide.html"}, {page["route"] for page in report["pages"]})

    def test_missing_build_directory_fails_before_page_discovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(check_seo, "published_targets") as discover:
                with self.assertRaisesRegex(ValueError, "build directory does not exist"):
                    check_seo.audit_published(ROOT, site_dir=Path(temporary) / "missing")
                discover.assert_not_called()

    def test_quoted_yaml_title_is_decoded_for_navigation(self):
        title = "Cascade Retrieval: Tower Reuse and Version Constraints"
        source = (ROOT / "locales/en/knowledge/concepts/cascade-recall-serving.md").read_text(encoding="utf-8")
        self.assertEqual(title, frontmatter(source)["title"])
        self.assertEqual("It's a guide", frontmatter("---\ntitle: 'It''s a guide'\n---\n")["title"])

    def test_frontmatter_readmes_keep_directory_routes(self):
        self.assertNotIn("with_frontmatter: true", (ROOT / "_config.yml").read_text(encoding="utf-8"))
        targets = check_seo.published_targets(ROOT)
        for route in ("locales/en/templates/", "locales/en/templates/serving-reliability/"):
            self.assertIn(route, targets)
            source = (ROOT / route / "README.md").read_text(encoding="utf-8")
            self.assertEqual("/" + route, frontmatter(source)["permalink"])

    def test_snippets_preserve_sentences_and_english_words(self):
        sentence = "Two-tower retrieval encodes users and items separately, matches shared representations, and links training choices to the cited chapter PDF and teaching source."
        self.assertEqual(sentence, build_search_pages.description_snippet(sentence + " " + "Additional context " * 8))
        self.assertEqual(sentence, build_search_pages.description_snippet(sentence[:-1] + "; " + "Additional context " * 8))
        phrase = "Model version consistency and feature freshness " * 5
        snippet = build_search_pages.description_snippet(phrase)
        self.assertLessEqual(len(snippet), 160)
        self.assertIn(snippet.rstrip("…").split()[-1], {"Model", "version", "consistency", "and", "feature", "freshness"})

    def test_short_descriptions_are_extended_and_old_range_is_rejected(self):
        for text in ("双塔召回：阅读章节地图与教学源码。", "Two-tower retrieval: read the source and cited PDF."):
            snippet = build_search_pages.description_snippet(text)
            self.assertTrue(150 <= len(snippet) <= 160, snippet)
            self.assertTrue(snippet.startswith(text))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "_data").mkdir()
            for length in (149, 150, 160, 161):
                with self.subTest(length=length):
                    row = {"title": "Recommendation model and engineering guide with PDF sources", "description": "x" * length}
                    (root / "_data/page_meta.json").write_text(json.dumps({"guide.md": row}))
                    _, failures = check_seo.check(root)
                    self.assertEqual(length in (149, 161), any("outside 150–160" in error for error in failures))

    def test_english_metadata_uses_visible_topic_specific_prose(self):
        metadata = build_search_pages.document_metadata()
        self.assertIn("Encode users and items separately", metadata["locales/en/knowledge/concepts/two-tower.md"]["description"])
        self.assertIn("Offline metrics", metadata["locales/en/knowledge/chapters/ch03.md"]["description"])
        self.assertIn("Agent 工作规范", metadata["AGENTS.md"]["description"])

    def test_rendered_audit_detects_template_fallback_and_missing_pages(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "_data").mkdir()
            title = "Recommendation system engineering and learning guide with PDF sources"
            description = "A topic-specific guide to recommendation models and serving validation with PDF evidence. Run python3 <file>.py; check inputs and outputs."
            metadata = {path: {"title": title + " " + path, "description": description + " " + path}
                        for path in ("first.md", "second.md", "missing.md", "guide/README.md")}
            (root / "_data/page_meta.json").write_text(json.dumps(metadata), encoding="utf-8")
            site = root / "_site"
            site.mkdir()
            for path in ("first.html", "second.html"):
                (site / path).write_text(f'<title>{title}</title><meta name="description" content="{description}">', encoding="utf-8")
            (site / "guide").mkdir()
            row = metadata["guide/README.md"]
            (site / "guide/index.html").write_text(f'<title>{row["title"]}</title><meta name="description" content="{escape(row["description"], quote=True)}">', encoding="utf-8")
            report = check_seo.audit_published(root, site_dir=site)
            self.assertEqual(4, report["page_count"])
            self.assertEqual(3, report["failed_pages"])
            pages = {page["route"]: page for page in report["pages"]}
            self.assertTrue(any("template or deployment mismatch" in error for error in pages["first.html"]["errors"]))
            self.assertTrue(any("duplicate description" in error for error in pages["second.html"]["errors"]))
            self.assertTrue(any("HTML unavailable" in error for error in pages["missing.html"]["errors"]))
            self.assertEqual([], pages["guide/"]["errors"])
            self.assertIn("<file>.py", pages["guide/"]["description"])

    def test_url_selection_rejects_outside_project(self):
        with self.assertRaisesRegex(ValueError, "canonical project page"):
            check_seo.audit_published(ROOT, site_dir=ROOT, urls=["https://example.com/page.html"])

    def test_failed_live_fetch_is_reported_as_failed_page(self):
        with patch.object(check_seo, "urlopen", side_effect=OSError("connection unavailable")):
            report = check_seo.audit_published(ROOT, live=True, urls=[check_seo.BASE + "AGENTS.html"])
        self.assertEqual(1, report["page_count"])
        self.assertEqual(1, report["failed_pages"])
        self.assertIn("HTML unavailable", report["pages"][0]["errors"][0])

    def test_empty_url_selection_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, "no public HTML pages"):
            check_seo.audit_published(ROOT, live=True, urls=[])

    def test_public_pages_have_complete_distinct_metadata(self):
        count, failures = check_seo.check(ROOT)
        self.assertGreater(count, 500)
        self.assertEqual([], failures)

    def test_short_duplicate_and_missing_metadata_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "_data").mkdir()
            (root / "_data/page_meta.json").write_text(json.dumps({
                "first.md": {"title": "Short", "description": "Repeated"},
                "second.md": {"title": "Short", "description": "Repeated"},
            }), encoding="utf-8")
            (root / "missing.md").write_text("# Public document", encoding="utf-8")
            (root / "bad-title.md").write_text("---\ntitle: Models: Serving\n---\n", encoding="utf-8")
            (root / "index.html").write_text("<title>Missing description</title>", encoding="utf-8")
            _, failures = check_seo.check(root)
            self.assertTrue(any("title too short" in error for error in failures))
            self.assertTrue(any("duplicate description" in error for error in failures))
            self.assertTrue(any("missing.md" in error for error in failures))
            self.assertTrue(any("exactly one" in error for error in failures))
            self.assertTrue(any("YAML title" in error for error in failures))

    def test_head_metadata_decodes_entities_and_counts_duplicate_tags(self):
        parsed = check_seo.HeadMetadata()
        parsed.feed('<title>Features &amp; ranking</title><meta name="description" content="Models &amp; serving"><meta name="description" content="Duplicate">')
        self.assertEqual(["Features & ranking"], parsed.titles)
        self.assertEqual(["Models & serving", "Duplicate"], parsed.descriptions)


if __name__ == "__main__":
    unittest.main()
