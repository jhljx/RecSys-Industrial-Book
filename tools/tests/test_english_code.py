"""English code coverage, source fidelity, freshness and workflow navigation."""
from html import unescape
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import build_english_code as english
import build_language_routes as language
from recsys_code import page_name
from test_site_routes import destination, parsed


class EnglishCodeTests(unittest.TestCase):
    def test_every_public_source_has_english_description_and_page(self):
        rows = english.load_entries()
        self.assertEqual({page_name(row['path']) for row in rows},
                         {p.name for p in (ROOT / 'knowledge-map/en/code').glob('*.html')})
        for row in rows:
            page = ROOT / 'knowledge-map/en/code' / page_name(row['path'])
            self.assertEqual(english.render_source(row), page.read_text())
            self.assertNotRegex(row['description'], r'[\u4e00-\u9fff]')
            # Preserve code line contents exactly, including comments and escaping.
            lines = re.findall(r'class="source-line"><a.*?</a><span>(.*?)</span></span>', page.read_text())
            self.assertEqual([unescape(line) for line in lines],
                             (ROOT / row['path']).read_text(encoding='utf-8', errors='replace').splitlines())

    def test_templates_and_all_navigation_destinations_exist(self):
        for name in ('code.html', 'agent.html'):
            page = ROOT / 'knowledge-map/en' / name
            self.assertEqual(page.read_text(), (ROOT / 'tools/templates' / ('english_' + name)).read_text())
            self.assertNotRegex(page.read_text().split('<main', 1)[1], r'[\u4e00-\u9fff]')
        for page in [ROOT / 'knowledge-map/en/code.html', ROOT / 'knowledge-map/en/agent.html',
                     *(ROOT / 'knowledge-map/en/code').glob('*.html')]:
            for href in parsed(page).targets:
                if href.startswith(('#', 'https:')):
                    continue
                for local in (True, False):
                    self.assertTrue(destination(page, href, local).is_file(), (page, href, local))

    def test_language_switch_pairs_every_source_page(self):
        routes = language.routes()
        for name in ('code.html', 'agent.html'):
            self.assertEqual(routes['knowledge-map/' + name]['en'], 'knowledge-map/en/' + name)
            self.assertTrue(routes['knowledge-map/' + name]['translated'])
        for page in (ROOT / 'knowledge-map/code').glob('*.html'):
            row = routes['knowledge-map/code/' + page.name]
            self.assertEqual(row['en'], 'knowledge-map/en/code/' + page.name)
            self.assertTrue(row['translated'])

    def test_changed_description_rejects_stale_translation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'knowledge-map').mkdir()
            (root / 'locales/en').mkdir(parents=True)
            row = {'path': 'ch03 Example/code/demo.py', 'description': 'changed description'}
            (root / 'knowledge-map/code-data.js').write_text('window.CHAPTER_CODE = ' + json.dumps([row]) + ';')
            registry = {'version': 1, 'sources': {row['path']: {
                'description': 'English description', 'source_description_sha256': '0' * 64}}}
            (root / 'locales/en/code-descriptions.json').write_text(json.dumps(registry))
            with self.assertRaisesRegex(ValueError, 'stale'):
                english.load_entries(root)
            registry['sources'] = {}
            (root / 'locales/en/code-descriptions.json').write_text(json.dumps(registry))
            with self.assertRaisesRegex(ValueError, 'cover every public source'):
                english.load_entries(root)

    def test_changed_workflow_page_requires_translation_review(self):
        registry = json.loads((ROOT / 'locales/en/code-descriptions.json').read_text())
        registry['page_sources']['knowledge-map/agent.html'] = '0' * 64
        original_loads = json.loads
        def changed(text):
            data = original_loads(text)
            return registry if isinstance(data, dict) and 'page_sources' in data else data
        with patch.object(english.json, 'loads', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'workflow page is stale'):
                english.load_entries()


if __name__ == '__main__':
    unittest.main()
