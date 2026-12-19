#!/usr/bin/env python3
"""Check public page metadata; maintenance thresholds are not ranking guarantees."""
from __future__ import annotations

import json
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
from seo_metadata import MIN_DESCRIPTION, MAX_DESCRIPTION, MIN_TITLE

BASE = "https://jhljx.github.io/RecSys-Industrial-Book/"


def description_identity(description: str) -> str:
    """Whitespace and capitalization do not make a description page-specific."""
    return " ".join(description.split()).casefold()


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
        source = path.read_text(encoding="utf-8")
        if source.startswith("---\n"):
            for line in source.split("---", 2)[1].splitlines():
                if line.startswith("title:"):
                    value = line.split(":", 1)[1].strip()
                    if ": " in value and not value.startswith(('"', "'")):
                        failures.append(f"{relative}: YAML title containing a colon must be quoted")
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
        descriptions[description_identity(description)].append(path)
    for description, paths in descriptions.items():
        if len(paths) > 1:
            failures.append("duplicate description: " + ", ".join(sorted(paths)))
    return len(rows), failures


def published_targets(root: Path = ROOT, identities: dict | None = None, *, site_dir: Path | None = None) -> dict[str, tuple[str, str]]:
    """Map public source metadata to Jekyll routes, including directory READMEs."""
    metadata = json.loads((root / "_data/page_meta.json").read_text(encoding="utf-8"))
    targets = {}
    identities = identities if identities is not None else {}
    excluded = site_dir.resolve() if site_dir is not None else None
    for path, row in metadata.items():
        route = path.removesuffix("README.md") if path.endswith("/README.md") else path.removesuffix(".md") + ".html"
        targets[route] = (row["title"], row["description"])
        identities[route] = path
    for path in root.rglob("*.html"):
        if excluded is not None and path.resolve().is_relative_to(excluded):
            continue  # Build output is evidence, never another source page.
        relative = path.relative_to(root)
        if any(part.startswith((".", "_")) for part in relative.parts) or relative.parts[:2] == ("tools", "templates"):
            continue
        source = path.read_text(encoding="utf-8")
        if source.strip() == f"google-site-verification: {path.name}":
            continue
        source_path = None
        if source.startswith("---\n"):
            for line in source.split("---", 2)[1].splitlines():
                if line.startswith("source_path:"):
                    source_path = line.split(":", 1)[1].strip()
        parsed = HeadMetadata()
        parsed.feed(source)
        route = relative.as_posix()
        route = route.removesuffix("index.html") if route.endswith("index.html") else route
        if source_path and source_path in metadata:
            row = metadata[source_path]
            targets[route] = (row["title"], row["description"])
            identities[route] = source_path
        elif len(parsed.titles) == len(parsed.descriptions) == 1:
            targets[route] = (parsed.titles[0].strip(), parsed.descriptions[0].strip())
            identities[route] = relative.as_posix()
    return targets


def audit_published(root: Path = ROOT, *, site_dir: Path | None = None,
                    live: bool = False, urls: list[str] | None = None) -> dict:
    """Compare actual HTML with generated metadata; a network failure is a failure."""
    if (site_dir is None) == (not live):
        raise ValueError("select exactly one of site_dir or live")
    if site_dir is not None and not site_dir.is_dir():
        raise ValueError(f"build directory does not exist: {site_dir}; check the Jekyll action destination and --site-dir")
    identities = {}
    targets = published_targets(root, identities, site_dir=site_dir)
    if urls is not None:
        selected = {}
        for url in urls:
            if not url.startswith(BASE) or urlsplit(url).query or urlsplit(url).fragment:
                raise ValueError(f"URL must be a canonical project page: {url}")
            route = unquote(url.removeprefix(BASE))
            if route not in targets:
                raise ValueError(f"URL has no public source metadata: {url}")
            selected[route] = targets[route]
        targets = selected
    # Inspect the crawlable sitemap on the live site. Local builds cover all sources.
    elif live:
        sitemap = ET.fromstring((root / "sitemap.xml").read_text(encoding="utf-8"))
        routes = {unquote(node.text.removeprefix(BASE)) for node in sitemap.iter()
                  if node.tag.endswith("}loc") and node.text and node.text.startswith(BASE)}
        targets = {route: row for route, row in targets.items() if route in routes or route == "AGENTS.html"}
    if not targets:
        raise ValueError("no public HTML pages selected for SEO audit")

    def inspect(item):
        route, expected = item
        row = {"url": BASE + quote(route, safe="/-._~"), "route": route, "errors": []}
        try:
            if live:
                request = Request(row["url"], headers={"User-Agent": "RecSys-Industrial-Book-SEO-check/1.0"})
                with urlopen(request, timeout=20) as response:
                    if not response.headers.get("Content-Type", "").startswith("text/html"):
                        raise ValueError("expected text/html")
                    source = response.read().decode("utf-8")
            else:
                filename = route + "index.html" if route.endswith("/") or not route else route
                source = (site_dir / filename).read_text(encoding="utf-8")
            parsed = HeadMetadata()
            parsed.feed(source)
            if len(parsed.titles) != 1 or len(parsed.descriptions) != 1:
                row["errors"].append("expected exactly one title and meta description")
            else:
                title, description = parsed.titles[0].strip(), parsed.descriptions[0].strip()
                row.update(title=title, description=description)
                if len(title) < MIN_TITLE:
                    row["errors"].append(f"title too short ({len(title)} characters)")
                if not MIN_DESCRIPTION <= len(description) <= MAX_DESCRIPTION:
                    row["errors"].append(f"description length {len(description)} outside {MIN_DESCRIPTION}–{MAX_DESCRIPTION}")
                if (title, description) != expected:
                    row["errors"].append("rendered metadata differs from current source (template or deployment mismatch)")
        except (OSError, ValueError) as error:
            row["errors"].append(f"HTML unavailable: {error}")
        return row

    with ThreadPoolExecutor(max_workers=8 if live else 1) as pool:
        pages = list(pool.map(inspect, sorted(targets.items())))
    descriptions = defaultdict(list)
    # source_path aliases represent one document and should not be counted twice.
    seen = set()
    for page in pages:
        identity = identities[page["route"]]
        if page.get("description") and identity not in seen:
            descriptions[description_identity(page["description"])].append(page)
            seen.add(identity)
    for group in descriptions.values():
        if len(group) > 1:
            for page in group:
                page["errors"].append("duplicate description: " + ", ".join(other["route"] for other in group if other != page))
    return {"mode": "live" if live else "build", "page_count": len(pages),
            "failed_pages": sum(bool(page["errors"]) for page in pages), "pages": pages,
            "metadata_error_pages": sum(any("differs from current source" not in error for error in page["errors"]) for page in pages),
            "source_mismatch_pages": sum(any("differs from current source" in error for error in page["errors"]) for page in pages),
            "external_links": "not assessed: requires genuine third-party citations and a webmaster backlink report"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--site-dir", type=Path, help="audit final Jekyll HTML in this build directory")
    mode.add_argument("--live", action="store_true", help="read deployed sitemap pages; does not request indexing")
    parser.add_argument("--urls", type=Path, help="one affected canonical project URL per line; requires --live or --site-dir")
    parser.add_argument("--report", type=Path, help="write actual per-page metadata and errors to JSON")
    args = parser.parse_args()
    if (args.urls or args.report) and not (args.live or args.site_dir):
        parser.error("--urls and --report require --live or --site-dir")
    if args.live or args.site_dir:
        urls = [line.strip() for line in args.urls.read_text(encoding="utf-8").splitlines() if line.strip()] if args.urls else None
        try:
            report = audit_published(site_dir=args.site_dir, live=args.live, urls=urls)
        except ValueError as error:
            parser.error(str(error))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        count = report["page_count"]
        print(f"SEO {report['mode']} audit: {count} pages; {report['metadata_error_pages']} with HTML/metadata errors; {report['source_mismatch_pages']} with source/deployment differences")
        failures = [page["url"] + ": " + error for page in report["pages"] for error in page["errors"]]
    else:
        count, failures = check()
    if failures:
        print("SEO metadata check failed:\n" + "\n".join(failures))
        raise SystemExit(1)
    print(f"SEO metadata passed: {count} pages, distinct descriptions, titles >= {MIN_TITLE}, descriptions {MIN_DESCRIPTION}–{MAX_DESCRIPTION} characters")


if __name__ == "__main__":
    main()
