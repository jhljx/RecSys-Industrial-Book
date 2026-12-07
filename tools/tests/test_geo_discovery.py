from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import build_geo as geo
import check_geo_discovery as audit


class GeoDiscoveryTest(unittest.TestCase):
    def test_committed_navigation_has_complete_public_routes(self):
        full = (ROOT / 'llms-full.txt').read_text()
        self.assertTrue(full.startswith(geo.discovery_navigation()))
        for path in ['knowledge-map/catalog.html', 'knowledge-map/en/catalog.html',
                     'knowledge-map/reader.html', 'knowledge-map/en/reader.html',
                     'knowledge-map/code.html', 'knowledge-map/en/code.html']:
            self.assertIn(geo.absolute(path), full)
        self.assertEqual([], audit.validate(full))
        self.assertEqual([], audit.validate((ROOT / 'llms.txt').read_text()))

    def test_bad_and_valid_html_anchors_are_distinguished(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'catalog.html').write_text('<h2 id="ch1">Chapter</h2>')
            self.assertEqual([], audit.validate('[chapter](' + geo.BASE + 'catalog.html#ch1)', root))
            self.assertIn('missing HTML anchor', audit.validate('[chapter](' + geo.BASE + 'catalog.html#ch99)', root)[0])
            self.assertIn('missing public destination', audit.validate('[chapter](' + geo.BASE + 'missing.html)', root)[0])

    def test_public_catalogs_link_back_to_discovery_files(self):
        for path, href in [('knowledge-map/catalog.html', '../llms.txt'),
                           ('knowledge-map/en/catalog.html', '../../llms.txt')]:
            self.assertIn('href="' + href + '"', (ROOT / path).read_text())

    def test_pdf_links_require_a_valid_page_and_cache_page_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'chapter.pdf').write_bytes(b'fixture')
            with patch.object(audit, 'pdf_page_count', return_value=2) as count:
                source = '[one](' + geo.BASE + 'chapter.pdf#page=1) [two](' + geo.BASE + 'chapter.pdf#page=2)'
                self.assertEqual([], audit.validate(source, root))
                count.assert_called_once()
                self.assertIn('out of range', audit.validate('[bad](' + geo.BASE + 'chapter.pdf#page=3)', root)[0])
                self.assertIn('lacks a page', audit.validate('[bad](' + geo.BASE + 'chapter.pdf)', root)[0])

    def test_relative_urls_do_not_masquerade_as_public_routes(self):
        failures = audit.validate('[local](knowledge-map/catalog.html)')
        self.assertEqual(1, len(failures))
        self.assertIn('not an absolute', failures[0])


if __name__ == '__main__':
    unittest.main()
