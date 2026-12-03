"""English edition availability, source drift, and navigation regressions."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import build_english_pages as english
from test_site_routes import destination, parsed


class EnglishPagesTest(unittest.TestCase):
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
