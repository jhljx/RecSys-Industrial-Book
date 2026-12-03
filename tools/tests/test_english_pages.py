"""English edition availability, source drift, and navigation regressions."""
import copy
import json
import re
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import build_english_pages as english
from test_site_routes import destination, parsed


class EnglishPagesTest(unittest.TestCase):
    def test_static_catalog_has_same_chapters_concepts_and_language_pair(self):
        import build_english_map
        import build_english_catalog
        import build_language_routes
        data = build_english_map.dataset()
        page = ROOT / 'knowledge-map/en/catalog.html'
        text = page.read_text()
        self.assertEqual(text, build_english_catalog.render(data, ROOT))
        self.assertEqual(set(re.findall(r'data-concept="([^"]+)"', text)),
                         {row['id'] for row in data['concepts']})
        self.assertEqual(len(re.findall(r'data-concept=', text)), len(data['concepts']))
        self.assertTrue({f'ch{row["number"]}' for row in data['chapters']} <= parsed(page).ids)
        self.assertEqual(build_language_routes.routes()['knowledge-map/catalog.html']['en'],
                         'knowledge-map/en/catalog.html')
        self.assertIn('Chinese source PDF · page', text)
        self.assertIn('./code/', text)

    def test_reader_reuses_chinese_layout_and_controls(self):
        chinese = ROOT / 'knowledge-map/reader.html'
        page = ROOT / 'knowledge-map/en/reader.html'
        for name in ('reader', 'chapters-heading', 'chapter-count', 'chapter-list', 'chapter-title',
                     'previous', 'next', 'page-form', 'page-number', 'page-help', 'pdf-frame',
                     'direct-pdf', 'chapter-map'):
            self.assertIn(name, parsed(chinese).ids)
            self.assertIn(name, parsed(page).ids)
        self.assertIn('href="../reader.css?v=fit-1"', page.read_text())
        self.assertNotIn('edition-reader-layout', page.read_text())

    def test_english_navigation_keeps_code_and_agent_destinations(self):
        for name in ('index.html', 'map.html'):
            page = ROOT / 'knowledge-map/en' / name
            self.assertIn('./code.html', parsed(page).targets)
            self.assertIn('./agent.html', parsed(page).targets)
            self.assertIn('>Code</a>', page.read_text())
            self.assertIn('>Local Agent</a>', page.read_text())
            self.assertNotIn('(Chinese)</a>', page.read_text())
        chinese = (ROOT / 'knowledge-map/index.html').read_text().split('<nav aria-label="页面导航">', 1)[1].split('</nav>', 1)[0]
        english_map = (ROOT / 'knowledge-map/en/map.html').read_text().split('<nav aria-label="Navigation">', 1)[1].split('</nav>', 1)[0]
        self.assertEqual(chinese.count('<a '), english_map.count('<a '))

    def test_generated_pages_and_bilingual_routes(self):
        for name, render in (("index.html", english.render), ("preface.html", english.render_preface), ("reader.html", english.render_reader)):
            page = ROOT / "knowledge-map/en" / name
            self.assertEqual(render(), page.read_text(encoding="utf-8"))
            self.assertIn('<html lang="en">', page.read_text(encoding="utf-8"))
            for href in parsed(page).targets:
                if href.startswith(("#", "https://")):
                    continue
                for local in (True, False):
                    self.assertTrue(destination(page, href, local).is_file(), (href, local))

    def test_untranslated_chapters_have_no_invented_english_pdf(self):
        rows = english.load_editions()
        self.assertTrue(rows)
        self.assertTrue(all((row["pdf"] is None) == (row["status"] == "not_started") for row in rows))
        self.assertTrue(all(row["status"] in english.STATUSES for row in rows))
        self.assertIn("review status", english.render())

    def test_invalid_status_and_changed_source_fail_before_generation(self):
        manifest = json.loads((ROOT / "editions/manifest.json").read_text(encoding="utf-8"))
        for field, value, message in (("status", "unrecognized", "invalid translation status"),
                                      ("source_sha256", "0" * 64, "source changed"),
                                      ("pdf", "../private.pdf", "invalid or missing")):
            modified = copy.deepcopy(manifest)
            modified["chapters"][1][field] = value
            with patch.object(english.json, "loads", return_value=modified), \
                 patch.object(english, "build", return_value={"chapters": [
                     {"number": row["number"], "pdf": "../" + row["source_pdf"]}
                     for row in manifest["chapters"]]}), \
                 self.assertRaisesRegex(ValueError, message):
                english.load_editions()


if __name__ == "__main__":
    unittest.main()
