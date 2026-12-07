#!/usr/bin/env python3
"""Check public page metadata; maintenance thresholds are not ranking guarantees."""
from __future__ import annotations

import json
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_TITLE = 30
MIN_DESCRIPTION = 80
MAX_DESCRIPTION = 155


class HeadMetadata(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.titles: list[str] = []
        self.descriptions: list[str] = []
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.titles.append("")
            self.in_title = True
        values = dict(attrs)
        if tag == "meta" and values.get("name", "").lower() == "description":
            self.descriptions.append(values.get("content", ""))

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title:
            self.titles[-1] += data


def check(root: Path = ROOT) -> tuple[int, list[str]]:
    metadata = json.loads((root / "_data/page_meta.json").read_text(encoding="utf-8"))
    failures: list[str] = []
    rows = {path: (row["title"], row["description"]) for path, row in metadata.items()}
    for path in root.rglob("*.md"):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if relative.as_posix() not in metadata:
            failures.append(f"{relative}: public Markdown has no page-specific metadata")
    for path in root.rglob("*.html"):
        relative = path.relative_to(root)
        if relative.parts[:2] == ("tools", "templates"):
            continue  # Generator inputs are not published reader pages.
        if any(part.startswith(".") or part.startswith("_") for part in relative.parts):
            continue
        source = path.read_text(encoding="utf-8")
        if source.startswith("---\n") and "source_path:" in source.split("---", 2)[1]:
            source_path = next(line.split(":", 1)[1].strip() for line in source.split("---", 2)[1].splitlines() if line.startswith("source_path:"))
            if source_path not in metadata or not (root / source_path).is_file():
                failures.append(f"{relative}: layout-backed source has no metadata")
            continue  # The shared layout emits the source document's head tags.
        if path.parent == root and source.strip() == f"google-site-verification: {path.name}":
            continue  # Ownership verification tokens are not reader pages.
        parsed = HeadMetadata()
        parsed.feed(source)
        if len(parsed.titles) != 1 or len(parsed.descriptions) != 1:
            failures.append(f"{relative}: expected exactly one title and meta description")
            continue
        rows[relative.as_posix()] = (parsed.titles[0].strip(), parsed.descriptions[0].strip())
    descriptions: dict[str, list[str]] = defaultdict(list)
    for path, (title, description) in rows.items():
        if len(title.strip()) < MIN_TITLE:
            failures.append(f"{path}: title too short ({len(title.strip())} characters)")
        if not MIN_DESCRIPTION <= len(description.strip()) <= MAX_DESCRIPTION:
            failures.append(f"{path}: description length {len(description.strip())} outside {MIN_DESCRIPTION}–{MAX_DESCRIPTION}")
        descriptions[description.strip()].append(path)
    for description, paths in descriptions.items():
        if len(paths) > 1:
            failures.append("duplicate description: " + ", ".join(sorted(paths)))
    return len(rows), failures


def main() -> None:
    count, failures = check()
    if failures:
        print("SEO metadata check failed:\n" + "\n".join(failures))
        raise SystemExit(1)
    print(f"SEO metadata passed: {count} pages, distinct descriptions, titles >= {MIN_TITLE}, descriptions {MIN_DESCRIPTION}–{MAX_DESCRIPTION} characters")


if __name__ == "__main__":
    main()
