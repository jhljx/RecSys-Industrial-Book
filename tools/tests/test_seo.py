from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_seo


class SeoTests(unittest.TestCase):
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
            (root / "index.html").write_text("<title>Missing description</title>", encoding="utf-8")
            _, failures = check_seo.check(root)
            self.assertTrue(any("title too short" in error for error in failures))
            self.assertTrue(any("duplicate description" in error for error in failures))
            self.assertTrue(any("missing.md" in error for error in failures))
            self.assertTrue(any("exactly one" in error for error in failures))

    def test_head_metadata_decodes_entities_and_counts_duplicate_tags(self):
        parsed = check_seo.HeadMetadata()
        parsed.feed('<title>Features &amp; ranking</title><meta name="description" content="Models &amp; serving"><meta name="description" content="Duplicate">')
        self.assertEqual(["Features & ranking"], parsed.titles)
        self.assertEqual(["Models & serving", "Duplicate"], parsed.descriptions)


if __name__ == "__main__":
    unittest.main()
