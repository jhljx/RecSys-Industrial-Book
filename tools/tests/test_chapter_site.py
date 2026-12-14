"""Release regressions: stale generated data and missing chapter navigation fail closed."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_chapter_site as audit


class ChapterSiteTests(unittest.TestCase):
    def setUp(self):
        self.original_read = Path.read_text

    def modified(self, name, transform):
        original = self.original_read
        target = ROOT / name
        def read(path, *args, **kwargs):
            text = original(path, *args, **kwargs)
            return transform(text) if path == target else text
        return patch.object(Path, "read_text", read)

    def test_current_chapter_release(self):
        result = audit.check(ROOT, 21)
        # Five chapter-level overviews supplement the 32 method/decision cards.
        self.assertEqual(37, result["concepts"])
        self.assertEqual(29, result["papers"])
        self.assertEqual(36, result["code_sources"])

    def test_english_course_cannot_borrow_chinese_coverage(self):
        def omit(text):
            data = json.loads(text)
            for row in data["updates"]:
                row["unit"]["concepts"] = [x for x in row["unit"]["concepts"] if x != "ch21-snr-routing"]
            return json.dumps(data)
        with self.modified("locales/en/course-updates.json", omit):
            with self.assertRaisesRegex(ValueError, "English .* course does not cover"):
                audit.check(ROOT, 21)

    def test_catalog_jsonld_does_not_hide_a_missing_visible_link(self):
        with self.modified("knowledge-map/catalog.html", lambda text: text.replace(
            'href="../knowledge/concepts/ch21-snr-routing.html"', 'href="#missing"')):
            with self.assertRaisesRegex(ValueError, "crawlable chapter catalog omits concept"):
                audit.check(ROOT, 21)

    def test_missing_chapter_route_from_sitemap(self):
        with patch.object(audit.ET, "parse") as parse:
                tree = audit.ET.ElementTree(audit.ET.fromstring(self.original_read(ROOT / "sitemap.xml")))
                ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
                for url in list(tree.getroot()):
                    loc = url.find("sm:loc", ns)
                    if loc is not None and loc.text.endswith("/knowledge/chapters/ch21.html"):
                        tree.getroot().remove(url)
                parse.return_value = tree
                with self.assertRaisesRegex(ValueError, "generated sitemap.xml omits"):
                    audit.check(ROOT, 21)

    def test_missing_source_line_is_detected(self):
        rows = audit.read_assignment(ROOT / "knowledge-map/code-data.js", "CHAPTER_CODE")
        row = next(row for row in rows if row["chapter"] == 21)
        target = "knowledge-map/" + row["page"].removeprefix("./")
        with self.modified(target, lambda text: text.replace('id="source-code"', 'id="missing-code"')):
            with self.assertRaisesRegex(ValueError, "code page source is stale"):
                audit.check(ROOT, 21)

    def test_all_released_discovers_new_numbers_without_hardcoding(self):
        metadata = {"chapters": [{"number": 1}, {"number": 39}]}
        with patch.object(audit, "build", return_value=metadata), patch.object(audit, "english_dataset", return_value={}), patch.object(audit, "_check_chapter", return_value={}) as run:
            audit.check_all_released(ROOT)
        self.assertEqual([1, 39], [call.args[1] for call in run.call_args_list])


if __name__ == "__main__":
    unittest.main()
