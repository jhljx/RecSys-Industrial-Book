"""All-page language coverage and real translation source provenance."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import build_language_routes as language


class LanguageRoutesTests(unittest.TestCase):
    def test_local_caches_do_not_change_public_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public = root / "ch16 Example/code/component/README.md"
            public.parent.mkdir(parents=True)
            public.write_text("# Public teaching example")
            clean_routes = language.routes(root)
            self.assertIn(public.relative_to(root).as_posix(), clean_routes)
            for name in (
                "ch16 Example/code/component/.pytest_cache/README.md",
                "ch16 Example/code/component/src/.pytest_cache/README.md",
                "ch16 Example/code/.venv/lib/README.md",
                "knowledge/.cache/note.md",
                "knowledge-map/.cache/preview.html",
            ):
                cached = root / name
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text("Local cache, not a public page")
            self.assertEqual(language.routes(root), clean_routes)

    def test_every_static_source_page_has_a_language_destination(self):
        rows = language.routes()
        for path in (ROOT / "knowledge-map").rglob("*.html"):
            relative = path.relative_to(ROOT).as_posix()
            if not relative.startswith("knowledge-map/en/"):
                self.assertIn(relative, rows)
        for source, row in rows.items():
            target = urlsplit(row["en"]).path
            self.assertTrue((ROOT / target).is_file(), (source, target))
        self.assertTrue(rows["knowledge/concepts/industrial-recsys-scope.md"]["translated"])
        for source, row in rows.items():
            if not row["translated"] and source.endswith(".md"):
                self.assertIn("untranslated.html?source=", row["en"])

    def test_changed_chinese_document_rejects_stale_translation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "knowledge").mkdir()
            (root / "knowledge/source.md").write_text("current source")
            (root / "locales/en").mkdir(parents=True)
            (root / "locales/en/translation.md").write_text("English")
            (root / "locales/en/documents.json").write_text(json.dumps({"version": 1, "documents": {
                "knowledge/source.md": {"path": "locales/en/translation.md", "source_sha256": "0" * 64}}}))
            with self.assertRaisesRegex(ValueError, "stale"):
                language.translated_documents(root)

    def test_route_dataset_matches_generated_file(self):
        source = (ROOT / "knowledge-map/language-data.js").read_text()
        data = json.loads(source.split("window.LANGUAGE_ROUTES = ", 1)[1].strip().removesuffix(";"))
        self.assertEqual(language.routes(), data)


if __name__ == "__main__":
    unittest.main()
