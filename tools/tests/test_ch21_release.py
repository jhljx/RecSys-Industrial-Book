"""Keep the chapter-21 bilingual release complete across reader entry points."""
import hashlib
import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import build_knowledge_map
from recsys_code import catalog


class Chapter21ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_knowledge_map.build(ROOT)
        cls.cards = {row["id"] for row in cls.data["concepts"] if row["chapter"] == 21}

    def test_bilingual_pdfs_and_every_concept_are_registered(self):
        row = next(row for row in json.loads((ROOT / "editions/manifest.json").read_text())["chapters"]
                   if row["number"] == 21)
        self.assertIn(row["status"], {"preview", "reviewed"})
        self.assertEqual(row["source_sha256"], hashlib.sha256((ROOT / row["source_pdf"]).read_bytes()).hexdigest())
        self.assertTrue((ROOT / row["pdf"]).read_bytes().startswith(b"%PDF-"))
        registry = json.loads((ROOT / "locales/en/documents.json").read_text())["documents"]
        names = {"knowledge/chapters/ch21.md", *(f"knowledge/concepts/{id}.md" for id in self.cards)}
        for name in names:
            self.assertIn(name, registry)
            translated = ROOT / registry[name]["path"]
            self.assertTrue(translated.is_file(), name)
            self.assertEqual(registry[name]["source_sha256"], hashlib.sha256((ROOT / name).read_bytes()).hexdigest())

    def test_both_languages_of_both_courses_cover_all_chapter_cards(self):
        self.assertTrue(self.cards)
        chinese = json.loads((ROOT / "learning-paths/courses.json").read_text())["courses"]
        english = json.loads((ROOT / "locales/en/course-updates.json").read_text())["updates"]
        for course in ("new-engineer", "graduate"):
            units = [unit for unit in chinese[course]["units"] if 21 in unit["chapters"]]
            self.assertTrue(units, course)
            self.assertTrue(self.cards <= {id for unit in units for id in unit["concepts"]}, course)
            translated = [row["unit"] for row in english if row["course"] == course and 21 in row["unit"]["chapters"]]
            self.assertTrue(translated, course)
            self.assertTrue(self.cards <= {id for unit in translated for id in unit["concepts"]}, course)

    def test_both_readmes_cover_the_complete_numbered_outline(self):
        expected = {f"21.{i}" for i in range(1, 8)}
        for i, count in enumerate((7, 4, 8, 5, 2, 0), 1):
            expected.update(f"21.{i}.{j}" for j in range(1, count + 1))
        expected.update(f"21.3.8.{i}" for i in range(1, 4))
        expected.update(f"21.5.{i}.{j}" for i in (1, 2) for j in range(1, 4))
        for name in ("README.md", "README.en.md"):
            text = (ROOT / name).read_text()
            numbers = re.findall(r"(?m)^\s*-\s+(21\.\d+(?:\.\d+){0,2})\s+", text)
            self.assertEqual(expected, set(numbers), name)
            self.assertEqual(len(expected), len(numbers), name)
            self.assertIn("reader.html#ch21&page=1", text)

    def test_chapter_site_audit_covers_crawlable_bilingual_pages(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import check_chapter_site
        result = check_chapter_site.check(ROOT, 21)
        self.assertEqual(37, result["concepts"])
        self.assertEqual(36, result["code_sources"])

    def test_graph_paper_hierarchy_and_source_pages_are_connected(self):
        self.assertIn(21, next(group for group in self.data["groups"] if group["id"] == "models")["chapters"])
        papers = {row["id"] for row in self.data["papers"] if row["chapter"] == 21}
        hierarchy = json.loads((ROOT / "knowledge/paper-hierarchy.json").read_text())["chapters"]["21"]
        assigned = [id for group in hierarchy for id in group["papers"]]
        self.assertEqual(papers, set(assigned))
        self.assertEqual(len(papers), len(assigned))
        self.assertTrue(any(source in self.cards or target in self.cards for source, target in self.data["edges"]))
        examples = catalog(ROOT, chapter=21)
        self.assertTrue(examples)
        for row in examples:
            self.assertTrue(row["description"], row["path"])
            self.assertTrue((ROOT / "knowledge-map" / row["page"].removeprefix("./")).is_file(), row["path"])


if __name__ == "__main__":
    unittest.main()
