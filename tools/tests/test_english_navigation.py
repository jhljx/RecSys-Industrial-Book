"""English content titles, evidence and primary navigation stay in one edition."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import build_english_evidence as evidence
import build_english_map as english
import build_english_catalog as catalog
import check_english_links as links


class EnglishNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = english.dataset()

    def test_all_english_primary_links_have_english_destinations(self):
        self.assertEqual([], links.audit())

    def test_audit_rejects_chinese_pdf_and_document_links(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'knowledge-map/en').mkdir(parents=True)
            (root / 'knowledge-map/catalog.html').write_text('Chinese catalog')
            (root / 'source.pdf').write_bytes(b'PDF')
            (root / 'knowledge-map/en/map.html').write_text('<a href="../catalog.html">Catalog</a><a href="../../source.pdf">PDF</a><a lang="zh-CN" href="../catalog.html">简体中文</a>')
            problems = links.audit(root)
            self.assertEqual(2, len(problems))
            self.assertTrue(all(p[2] == 'Chinese destination' for p in problems))

    def test_all_concept_titles_have_english_hero_and_evidence(self):
        template = (ROOT / '_layouts/default.html').read_text()
        self.assertIn("{% if page.path contains 'knowledge/concepts/' %}", template)
        self.assertNotIn("contains 'knowledge/concepts/' and english == false", template)
        self.assertIn('<h1>{{ page.title | escape }}</h1>', template)
        self.assertIn('site.data.english_concept_links[page.id]', template)
        expected = catalog.concept_links(self.data, ROOT)
        self.assertEqual(expected, json.loads((ROOT / '_data/english_concept_links.json').read_text()))
        self.assertEqual(len(self.data['concepts']), len(expected))
        self.assertTrue(all(c['summary'] for c in self.data['concepts']))
        for row in expected.values():
            self.assertTrue(row['pdf'].startswith('/editions/en/'))
            self.assertTrue(row['chapter_map'].startswith('/locales/en/'))
            self.assertTrue(not row['code'] or row['code'].startswith('/knowledge-map/en/code/'))
        self.assertEqual(4, expected['simclr-views']['page'])

    def test_paper_pages_are_english_and_stale_pdfs_are_rejected(self):
        papers = {p['id']: p for p in self.data['papers']}
        self.assertEqual(len(json.loads((ROOT / 'knowledge/paper-map.json').read_text())['papers']), len(papers))
        self.assertEqual([4, 5], papers['ch20-simclr-views']['pages'])
        self.assertEqual([7, 8], papers['wide-and-deep']['pages'])
        metadata = json.loads((ROOT / 'locales/en/paper-pages.json').read_text())
        metadata['chapters']['20']['pdf_sha256'] = '0' * 64
        editions = {r['number']: r for r in json.loads((ROOT / 'editions/manifest.json').read_text())['chapters']}
        with patch.object(evidence.json, 'loads', return_value=metadata):
            with self.assertRaisesRegex(ValueError, 'Stale English paper coordinates'):
                evidence.paper_evidence(self.data['papers'], editions)

    def test_readme_covers_released_chapters_and_main_workflows(self):
        text = (ROOT / 'README.en.md').read_text()
        for chapter in self.data['chapters']:
            self.assertIn(f"knowledge-map/en/reader.html#ch{chapter['number']}&page=1", text)
        for command in ('ask', 'coach', 'course review', 'code', 'design', 'review', 'debug', 'self-eval'):
            self.assertIn('`' + command, text)
        self.assertNotIn('still being translated', text)


if __name__ == '__main__':
    unittest.main()
