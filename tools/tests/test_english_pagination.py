"""Public pagination metadata distinguishes local PDF positions from printed pages."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]

class EnglishPaginationTests(unittest.TestCase):
    def test_chapters_share_one_volume_and_continuous_body_pages(self):
        rows = json.loads((ROOT/'editions/manifest.json').read_text())['chapters']
        rows = [row for row in rows if row.get('pdf')]
        self.assertTrue(rows)
        hashes = set()
        previous_printed = 0
        previous_volume_end = None
        for row in rows:
            with self.subTest(chapter=row['number']):
                pagination=row['pagination']
                self.assertEqual('volume-split',pagination['mode'])
                hashes.add(pagination['volume_sha256'])
                first,last=pagination['volume_pdf_pages']
                self.assertEqual(last-first+1,pagination['pdf_pages'])
                if row['number']:
                    printed_first,printed_last=map(int,pagination['printed_pages'])
                    self.assertEqual(previous_printed+1,printed_first)
                    self.assertEqual(printed_last-printed_first+1,pagination['pdf_pages'])
                    if previous_volume_end is not None:
                        self.assertEqual(previous_volume_end+1,first)
                    previous_printed=printed_last
                    previous_volume_end=last
        self.assertEqual(1,len(hashes))

if __name__=='__main__':
    unittest.main()
