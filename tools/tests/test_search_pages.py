from __future__ import annotations

import sys
import json
import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import build_search_pages  # noqa: E402


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.hrefs.extend(value for key, value in attrs if key == "href")


class SearchPagesTest(unittest.TestCase):
    def test_document_metadata_is_distinct_and_uses_curated_concept_titles(self):
        generated = build_search_pages.document_metadata()
        self.assertEqual(sorted(generated), list(generated))
        stored = json.loads((ROOT / "_data/page_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(generated, stored)
        descriptions = [row["description"] for row in generated.values()]
        self.assertEqual(len(descriptions), len(set(descriptions)))
        self.assertIn("双塔召回", generated["knowledge/concepts/two-tower.md"]["title"])
        self.assertNotIn("concepts｜", generated["knowledge/concepts/two-tower.md"]["title"])
        self.assertNotIn("GitHub issues", generated["README.md"]["description"])
        for name in ("METHODS.md", "VERIFICATION.md"):
            key = "ch21 多目标与多场景建模/code/" + name
            self.assertTrue(generated[key]["title"])
            self.assertTrue(generated[key]["description"])

    def test_static_catalog_has_real_links_and_pdf_evidence(self):
        generated = build_search_pages.render()
        self.assertEqual(generated, (ROOT / "knowledge-map/catalog.html").read_text(encoding="utf-8"))
        self.assertRegex(generated, r'<script src="\./site-links\.js\?v=[^" ]+" defer></script>')
        self.assertNotIn('window.KNOWLEDGE_MAP', generated)
        self.assertIn("双塔召回", generated)
        self.assertIn("PDF 第 60 页", generated)
        self.assertIn("相关教学代码", generated)
        self.assertIn("按工程问题查找出处", generated)
        self.assertIn("ANN 索引怎样权衡召回率、延迟和内存？", generated)
        links = Links()
        links.feed(generated)
        self.assertTrue(any(href.endswith("#page=60") and ".pdf" in href for href in links.hrefs))
        for href in links.hrefs:
            split = urlsplit(href)
            if split.scheme or split.path.startswith("/") or split.path in ("", "./", "../"):
                continue
            path = (ROOT / "knowledge-map" / unquote(split.path)).resolve()
            if path.is_dir():
                path = path / ("index.html" if (path / "index.html").is_file() else "README.md")
            if path.suffix == ".html" and not path.is_file():
                path = path.with_suffix(".md")
            self.assertTrue(path.is_file(), href)

    def test_sitemap_is_deterministic_and_targets_exist(self):
        generated = build_search_pages.sitemap()
        self.assertEqual(generated, (ROOT / "sitemap.xml").read_text(encoding="utf-8"))
        xml = ET.fromstring(generated)
        locations = [node.text for node in xml.iter() if node.tag.endswith("loc")]
        self.assertEqual(len(locations), len(set(locations)))
        self.assertGreaterEqual(len(locations), 400)
        self.assertTrue(any("knowledge-map/catalog.html" in loc for loc in locations))
        self.assertTrue(any("knowledge-map/code/" in loc for loc in locations))
        self.assertTrue(all(loc.startswith(build_search_pages.BASE) for loc in locations))
        self.assertIn(build_search_pages.BASE + "templates/", locations)
        for project in ("recommendation-pipeline", "two-tower-ann", "feature-consistency", "serving-reliability"):
            self.assertIn(build_search_pages.BASE + f"templates/{project}/", locations)
        self.assertFalse(any("/README.html" in loc for loc in locations))
    def test_readme_published_chapter_twelve_is_consistent(self):
        import build_readme_status
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        chapter = (ROOT / "knowledge/chapters/ch12.md").read_text(encoding="utf-8")
        self.assertTrue((ROOT / "ch12 精排模型/第十二章-精排模型.pdf").is_file())
        self.assertIn("## 📚 已发布章节 PDF 阅读入口", readme)
        self.assertIn("reader.html#ch12&page=1", readme)
        self.assertIn("| **第 12 章** | 精排模型（传统模型、深度架构、损失函数与实践；[已发布 PDF]", readme)
        self.assertIn("✅ **已发布**", readme)
        self.assertIn("| **第 13 ~ 14 章** | 尚未发布独立章节 PDF | 📋 **未发布** |", readme)
        self.assertIn("不推断尚未发布章节的写作进度", readme)
        self.assertIn("本章 PDF 已发布", chapter)
        self.assertNotIn("正式发布前", chapter)
        self.assertIn(build_readme_status.render(), readme)
        self.assertIn("| **第 28 章** | 强化学习推荐场景 | ✅ **已发布** |", readme)
        self.assertNotIn("| **第 20 ~ 38 章**", readme)

    def test_concept_layout_links_are_from_published_navigation(self):
        generated = build_search_pages.concept_links()
        committed = json.loads((ROOT / "_data/concept_links.json").read_text(encoding="utf-8"))
        self.assertEqual(generated, committed)
        self.assertTrue(committed["two-tower"]["chapter_map"].endswith("ch10.html"))
        self.assertTrue((ROOT / committed["two-tower"]["code"].lstrip("/")).is_file())

    def test_concept_links_follow_changed_source_citations(self):
        # Controlled fixture coordinates can change without editing assertions
        # about any real book chapter's current pagination.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chapters = root / "knowledge/chapters"
            concepts = root / "knowledge/concepts"
            chapters.mkdir(parents=True)
            concepts.mkdir()
            (root / "fixture.pdf").touch()
            (chapters / "ch01.md").write_text(
                "---\nchapter: 1\ntitle: Fixture\npdf: fixture.pdf\n---\n", encoding="utf-8")
            for name, content in (("graph", {"edges": []}),
                                  ("paper-map", {"papers": []}), ("aliases", {})):
                (root / f"knowledge/{name}.json").write_text(json.dumps(content), encoding="utf-8")
            with patch.object(build_search_pages, "build", return_value={
                    "concepts": [{"id": "fixture", "summary": "Fixture summary"}]}):
                for page in (7, 19):
                    with self.subTest(page=page):
                        (concepts / "fixture.md").write_text(
                            "---\nid: fixture\ntitle: Fixture\nchapter: 1\n---\n"
                            f"## 本书依据\n《fixture.pdf》，PDF 第 {page}–{page + 1}、30–31、40–41 页。\n"
                            "对应小节：PDF 第 50 页起。\n", encoding="utf-8")
                        entry = build_search_pages.concept_links(root)["fixture"]
                        self.assertEqual(page, entry["page"])
                        self.assertEqual("/fixture.pdf", entry["pdf"])
                        self.assertEqual("/knowledge/chapters/ch01.html", entry["chapter_map"])


if __name__ == "__main__":
    unittest.main()
