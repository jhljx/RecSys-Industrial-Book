"""Release assets preserve both languages, chapter order and publication boundaries."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfReader, PdfWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_release_pdfs as release


class ReleasePDFTests(unittest.TestCase):
    def make_source(self, root, name, pages):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = PdfWriter()
        for _ in range(pages):
            writer.add_blank_page(width=100, height=100)
        writer.write(path)
        writer.close()
        return name

    def test_bilingual_assets_pages_bookmarks_and_checksums(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [dict(number=n, title=f"Chapter {n}", status="preview",
                         source_pdf=self.make_source(root, f"ch{n:02d}/source.pdf", n + 1),
                         pdf=self.make_source(root, f"editions/en/ch{n:02d}.pdf", n + 2))
                    for n in (0, 2)]
            # A draft PDF is present but must not enter the release.
            self.make_source(root, "draft/secret.pdf", 1)
            with patch.object(release, "load_editions", return_value=rows):
                assets = release.build(root, root / "out")
            self.assertEqual(7, len(assets))
            for suffix, count in (("", 4), (".en", 6)):
                reader = PdfReader(root / "out" / f"RecSys-Industrial-Book-all-chapters{suffix}.pdf")
                self.assertEqual(count, len(reader.pages))
                self.assertEqual(2, len(reader.outline))
                self.assertEqual([0, 1 if not suffix else 2],
                                 [reader.get_destination_page_number(item) for item in reader.outline])
            for row in rows:
                for source, name in ((row["source_pdf"], f"ch{row['number']:02d}.pdf"),
                                     (row["pdf"], f"ch{row['number']:02d}.en.pdf")):
                    self.assertEqual((root / source).read_bytes(), (root / "out" / name).read_bytes())
            for line in (root / "out/SHA256SUMS.txt").read_text().splitlines():
                digest, name = line.split("  ")
                self.assertEqual(digest, hashlib.sha256((root / "out" / name).read_bytes()).hexdigest())
            notes = (root / "out/notes.md").read_text()
            self.assertIn("await author and technical review", notes)
            self.assertIn("ch02.en.pdf", notes)
            self.assertNotIn("secret", notes)

    def test_validation_failure_writes_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "out"
            with patch.object(release, "load_editions", side_effect=ValueError("stale translation")):
                with self.assertRaisesRegex(ValueError, "stale translation"):
                    release.build(Path(folder), output)
            self.assertFalse(output.exists())

    def test_nonempty_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sentinel = root / "keep.pdf"
            sentinel.write_bytes(b"keep")
            with patch.object(release, "load_editions", return_value=[]):
                with self.assertRaisesRegex(ValueError, "must be empty"):
                    release.build(root, root)
            self.assertEqual(b"keep", sentinel.read_bytes())


if __name__ == "__main__":
    unittest.main()
