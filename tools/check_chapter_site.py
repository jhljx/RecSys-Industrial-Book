#!/usr/bin/env python3
"""Audit every generated public navigation surface for one released chapter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from functools import lru_cache
from html.parser import HTMLParser
from urllib.parse import unquote
import xml.etree.ElementTree as ET

from build_english_map import dataset as english_dataset
from build_knowledge_map import build
from build_search_pages import sitemap_paths
from recsys_code import catalog, page_name, page_url

build = lru_cache(maxsize=2)(build)
english_dataset = lru_cache(maxsize=2)(english_dataset)
sitemap_paths_for = lru_cache(maxsize=2)(lambda root: sitemap_paths(root, build(root)))


class SourceCode(HTMLParser):
    """Read only rendered source spans, excluding line-number anchors."""
    def __init__(self):
        super().__init__()
        self.in_code = False
        self.in_anchor = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "code" and attributes.get("id") == "source-code":
            self.in_code = True
        if self.in_code and tag == "a":
            self.in_anchor = True
        if self.in_code and tag == "span" and "source-line" in attributes.get("class", "").split():
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "code":
            self.in_code = False
        if tag == "a":
            self.in_anchor = False

    def handle_data(self, data):
        if self.in_code and not self.in_anchor:
            self.parts.append(data)


def read_assignment(path: Path, variable: str):
    source = path.read_text(encoding="utf-8")
    prefix = f"window.{variable} = "
    if prefix not in source:
        raise ValueError(f"{path}: missing {variable} assignment")
    return json.loads(source.split(prefix, 1)[1].strip().removesuffix(";"))


def check(root: Path, number: int) -> dict[str, int]:
    root = root.resolve()
    data = build(root)
    english = english_dataset(root)
    return _check_chapter(root, number, data, english)


def check_all_released(root: Path) -> list[dict[str, int]]:
    root = root.resolve()
    data = build(root)
    english = english_dataset(root)
    numbers = sorted(row["number"] for row in data["chapters"])
    if not numbers:
        raise ValueError("no released chapters found")
    return [_check_chapter(root, number, data, english) for number in numbers]


def _check_chapter(root: Path, number: int, data: dict, english: dict) -> dict[str, int]:
    chapter_rows = [row for row in data["chapters"] if row["number"] == number]
    if len(chapter_rows) != 1:
        raise ValueError(f"chapter {number} must occur exactly once in the released knowledge map")
    cards = {row["id"] for row in data["concepts"] if row["chapter"] == number}
    papers = {row["id"] for row in data["papers"] if row["chapter"] == number}

    # Generated interactive graph data must match its authoritative source.
    zh_map = read_assignment(root / "knowledge-map/data.js", "KNOWLEDGE_MAP")
    en_map = read_assignment(root / "knowledge-map/en/map-data.js", "KNOWLEDGE_MAP")
    for label, current, expected in (("Chinese", zh_map, data), ("English", en_map, english)):
        rows = [row for row in current["chapters"] if row["number"] == number]
        if len(rows) != 1:
            raise ValueError(f"{label} interactive map omits chapter {number}")
        if not rows[0].get("sections"):
            raise ValueError(f"{label} chapter {number} has no reading checkpoints")
        if {row["id"] for row in current["concepts"] if row["chapter"] == number} != cards:
            raise ValueError(f"{label} interactive map has incomplete chapter {number} concepts")
        if {row["id"] for row in current["papers"] if row["chapter"] == number} != papers:
            raise ValueError(f"{label} interactive map has incomplete chapter {number} paper nodes")
        if current != expected:
            raise ValueError(f"{label} interactive map data is stale; rebuild the knowledge map")

    # Chapter maps, concept cards, course units and paper hierarchy are all connected.
    zh_path = root / "knowledge/chapters" / f"ch{number:02d}.md"
    registry = json.loads((root / "locales/en/documents.json").read_text(encoding="utf-8"))["documents"]
    zh_key = zh_path.relative_to(root).as_posix()
    en_path = root / registry[zh_key]["path"]
    for label, path in (("Chinese", zh_path), ("English", en_path)):
        if not path.is_file() or f"{number}" not in path.read_text(encoding="utf-8"):
            raise ValueError(f"{label} chapter reading map is missing or malformed: {path}")
    for ident in cards:
        zh_card = root / "knowledge/concepts" / f"{ident}.md"
        key = zh_card.relative_to(root).as_posix()
        if not zh_card.is_file() or key not in registry:
            raise ValueError(f"missing Chinese/English concept card route: {ident}")
        en_card = root / registry[key]["path"]
        if not en_card.is_file():
            raise ValueError(f"missing English concept card: {ident}")

    courses = json.loads((root / "learning-paths/courses.json").read_text(encoding="utf-8"))["courses"]
    english_courses = json.loads((root / "locales/en/course-updates.json").read_text(encoding="utf-8"))["updates"]
    for course in (("new-engineer", "graduate") if number > 0 else ()):
        zh_units = [unit for unit in courses[course]["units"] if number in unit["chapters"]]
        en_units = [row["unit"] for row in english_courses if row["course"] == course and number in row["unit"]["chapters"]]
        if not zh_units or not en_units:
            raise ValueError(f"chapter {number} is missing from the {course} course in one language")
        for label, units in (("Chinese", zh_units), ("English", en_units)):
            if not cards <= {ident for unit in units for ident in unit["concepts"]}:
                raise ValueError(f"{label} {course} course does not cover all chapter {number} concepts")
    hierarchy = json.loads((root / "knowledge/paper-hierarchy.json").read_text(encoding="utf-8"))["chapters"].get(str(number))
    if papers and not hierarchy:
        raise ValueError(f"chapter {number} is missing paper hierarchy")
    assigned_papers = [ident for group in (hierarchy or []) for ident in group["papers"]]
    if set(assigned_papers) != papers or len(assigned_papers) != len(set(assigned_papers)):
        raise ValueError(f"chapter {number} paper hierarchy does not cover each paper exactly once")

    # Chinese and English code explorers, individual source pages, and maps.
    zh_code = read_assignment(root / "knowledge-map/code-data.js", "CHAPTER_CODE")
    en_code = read_assignment(root / "knowledge-map/en/code-data.js", "CHAPTER_CODE")
    source_rows = [row for row in catalog(root, chapter=number)]
    expected_sources = {row["path"] for row in source_rows}
    for label, rows, directory, reader, chapter_map in (
        ("Chinese", zh_code, root / "knowledge-map/code", "../reader.html", f"../../{zh_path.relative_to(root).with_suffix('.html')}"),
        ("English", en_code, root / "knowledge-map/en/code", "../reader.html", f"../../../{en_path.relative_to(root).with_suffix('.html')}"),
    ):
        entries = [row for row in rows if row["chapter"] == number]
        if len(entries) != len(expected_sources) or {row["path"] for row in entries} != expected_sources:
            raise ValueError(f"{label} code catalog does not cover all {len(expected_sources)} chapter source files")
        for row in entries:
            page = directory / page_name(row["path"])
            if not page.is_file():
                raise ValueError(f"{label} code page is missing: {page.relative_to(root)}")
            html = page.read_text(encoding="utf-8")
            source = SourceCode()
            source.feed(html)
            expected_code = (root / row["path"]).read_text(encoding="utf-8")
            if "".join(source.parts)[1:].rstrip("\n") != expected_code.rstrip("\n"):
                raise ValueError(f"{label} code page source is stale: {page.relative_to(root)}")
            if f'data-source="{row["path"]}"' not in html or f"{reader}#ch{number}" not in html:
                raise ValueError(f"{label} code page lacks source identity or PDF navigation: {page.relative_to(root)}")
            if f'href="{chapter_map}"' not in html:
                raise ValueError(f"{label} code page lacks chapter reading-map navigation: {page.relative_to(root)}")

    # Crawlable catalog, chapter and code routes must be present in the sitemap.
    paths = set(sitemap_paths_for(root))
    required_routes = {
        f"knowledge/chapters/ch{number:02d}.html",
        en_path.relative_to(root).with_suffix(".html").as_posix(),
        "knowledge-map/catalog.html", "knowledge-map/en/catalog.html",
        "knowledge-map/code.html", "knowledge-map/en/code.html",
    }
    for ident in cards:
        required_routes.add(f"knowledge/concepts/{ident}.html")
        required_routes.add(Path(registry[f"knowledge/concepts/{ident}.md"]["path"]).with_suffix(".html").as_posix())
    for row in source_rows:
        required_routes.add("knowledge-map/" + page_url(row["path"]).removeprefix("./"))
        required_routes.add("knowledge-map/en/" + page_url(row["path"]).removeprefix("./"))
    missing = required_routes - paths
    if missing:
        raise ValueError(f"sitemap omits chapter {number} routes: {sorted(missing)[:8]}")
    sitemap = ET.parse(root / "sitemap.xml").getroot()
    namespace = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    published_routes = {
        unquote(node.text.removeprefix("https://jhljx.github.io/RecSys-Industrial-Book/"))
        for node in sitemap.findall("sm:url/sm:loc", namespace) if node.text
    }
    missing_published = required_routes - published_routes
    if missing_published:
        raise ValueError(f"generated sitemap.xml omits chapter {number} routes: {sorted(missing_published)[:8]}")
    for label, path, card_prefix in (
        ("Chinese", root / "knowledge-map/catalog.html", "../knowledge/concepts/"),
        ("English", root / "knowledge-map/en/catalog.html", "../../locales/en/knowledge/concepts/"),
    ):
        page = path.read_text(encoding="utf-8")
        match = re.search(rf'<section id="ch{number}".*?</section>', page, re.S)
        if not match:
            raise ValueError(f"{label} crawlable chapter catalog omits chapter {number}")
        section = match.group(0)
        for ident in cards:
            if f'href="{card_prefix}{ident}.html"' not in section:
                raise ValueError(f"{label} crawlable chapter catalog omits concept {ident}")

    # Search/AI discovery and language-switch metadata must point at both editions.
    for name in ("llms-full.txt",):
        source = (root / name).read_text(encoding="utf-8")
        if f"catalog.html#ch{number}" not in source:
            raise ValueError(f"{name} omits chapter {number} navigation")
    geo_zh = json.loads((root / "_data/geo_zh.json").read_text(encoding="utf-8"))
    geo_en = json.loads((root / "_data/geo_en.json").read_text(encoding="utf-8"))
    en_key = en_path.relative_to(root).as_posix()
    if zh_key not in geo_zh or en_key not in geo_en:
        raise ValueError(f"GEO metadata omits a bilingual chapter reading map: {zh_key}, {en_key}")
    for ident in cards:
        key = f"knowledge/concepts/{ident}.md"
        en_card_key = registry[key]["path"]
        if key not in geo_zh or en_card_key not in geo_en:
            raise ValueError(f"GEO metadata omits bilingual concept: {ident}")
    for name in ("concept_links.json", "english_concept_links.json"):
        links = json.loads((root / "_data" / name).read_text(encoding="utf-8"))
        if not cards <= links.keys():
            raise ValueError(f"{name} omits chapter {number} concepts")
    language_routes = read_assignment(root / "knowledge-map/language-data.js", "LANGUAGE_ROUTES")
    if zh_key not in language_routes or language_routes[zh_key]["en"] != en_path.relative_to(root).as_posix():
        raise ValueError(f"language switch does not map chapter {number} to its English reading map")

    result = {"concepts": len(cards), "papers": len(papers), "code_sources": len(expected_sources),
              "sitemap_routes": len(required_routes)}
    print(f"chapter site ch{number:02d}: bilingual maps/catalogs, {result['concepts']} concepts, "
          f"{result['papers']} papers, {result['code_sources']} bilingual code pages and {result['sitemap_routes']} sitemap routes passed")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--chapter", type=int, help="check one released chapter")
    selection.add_argument("--all-released", action="store_true", help="check every released chapter in current metadata")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        if args.all_released:
            check_all_released(args.root)
        else:
            check(args.root, args.chapter)
    except (OSError, KeyError, TypeError, ValueError, ET.ParseError) as error:
        print(f"chapter site check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
