#!/usr/bin/env python3
"""Generate English navigation from editorial metadata, never extracted prose."""
from __future__ import annotations
from seo_metadata import description_snippet

from build_geo import geo_page

import hashlib
import json
from html import escape
from pathlib import Path
from urllib.parse import quote
from urllib.parse import unquote

from build_knowledge_map import build

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://jhljx.github.io/RecSys-Industrial-Book/"
STATUSES = {"not_started": "Not yet translated", "preview": "Translation preview", "reviewed": "Reviewed translation"}


def load_editions(root: Path = ROOT) -> list[dict]:
    manifest = json.loads((root / "editions/manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("version") != 1 or manifest.get("source_language") != "zh-CN"
            or manifest.get("target_language") != "en"):
        raise ValueError("unsupported edition manifest")
    rows = manifest["chapters"]
    source_rows = build(root)["chapters"]
    published = {row["number"] for row in source_rows}
    source_paths = {row["number"]: unquote(row["pdf"].removeprefix("../")) for row in source_rows}
    if len(rows) != len(published) or {row["number"] for row in rows} != published:
        raise ValueError("English catalog must cover each released chapter exactly once")
    for row in rows:
        if row["source_pdf"] != source_paths[row["number"]]:
            raise ValueError("edition source must match the released chapter PDF")
        if row["status"] not in STATUSES or not row["title"].strip():
            raise ValueError("invalid translation status or title")
        for key in ("source_pdf", "pdf"):
            value = row[key]
            if value is None and key == "pdf":
                continue
            path = Path(value)
            if path.is_absolute() or ".." in path.parts or path.suffix != ".pdf" or not (root / path).is_file():
                raise ValueError(f"invalid or missing PDF: {value}")
            if key == "pdf" and not value.startswith("editions/en/"):
                raise ValueError("English PDFs must live in editions/en/")
        if (row["status"] == "not_started") != (row["pdf"] is None):
            raise ValueError("translation status must match PDF availability")
        actual = hashlib.sha256((root / row["source_pdf"]).read_bytes()).hexdigest()
        if actual != row["source_sha256"]:
            raise ValueError(f"Chinese source changed; review translation baseline for chapter {row['number']}")
    return sorted(rows, key=lambda row: row["number"])


def link(path: str, label: str) -> str:
    return f'<a href="../../{quote(path, safe="/-._~")}#page=1&amp;view=FitH">{escape(label)}</a>'


@geo_page("knowledge-map/en/index.html")
def render(root: Path = ROOT) -> str:
    rows = load_editions(root)
    registry_file = root / "locales/en/documents.json"
    documents = json.loads(registry_file.read_text())["documents"] if registry_file.is_file() else {}
    cards = []
    for row in rows:
        english = (link(row["pdf"], STATUSES[row["status"]] + " (English PDF)")
                   if row["pdf"] else "English PDF: not yet available")
        source_map = f"knowledge/chapters/ch{row['number']:02d}.md"
        guide = ('<p><a href="../../' + documents[source_map]["path"].replace('.md', '.html') + '">English reading map</a></p>') if source_map in documents else ''
        cards.append(f'''<article id="ch{row['number']}" class="chapter">
<p class="overline">CHAPTER {row['number']:02d}</p><h3>{escape(row['title'])}</h3>
<p>{english}</p>{guide}</article>''')
    count = sum(row["pdf"] is not None for row in rows)
    previews = sum(row["status"] == "preview" for row in rows)
    reviewed = sum(row["status"] == "reviewed" for row in rows)
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recommender Systems: Industrial Architecture and Core Algorithms | English Edition</title>
<meta name="description" content="{escape(description_snippet('Explore English recommender-system PDFs, chapter previews, concept guides, learning paths, Chinese source links, and translation review status.'), quote=True)}">
<link rel="canonical" href="{BASE}knowledge-map/en/">
<link rel="alternate" hreflang="en" href="{BASE}knowledge-map/en/">
<link rel="alternate" hreflang="zh-CN" href="{BASE}knowledge-map/">
<link rel="stylesheet" href="../style.css?v=hero-actions-3"><link rel="stylesheet" href="./style.css">
<script src="../site-links.js?v=routes-3&amp;readme=1" defer></script><script src="../language-data.js" defer></script><script src="../language.js" defer></script></head><body>
<a class="skip" href="#main">Skip to content</a>
<header class="site-header"><a class="brand" href="./index.html">RECSYS <span>/ English edition</span></a>
<nav aria-label="Main navigation"><a href="./catalog.html">Catalog</a><a href="./map.html">Knowledge map</a><a href="./reader.html">Read PDFs</a><a href="./code.html">Code</a><a href="./courses.html">Learning paths</a><a href="./agent.html">Local Agent</a><a href="../../README.en.html">Project guide</a><a href="../catalog.html" lang="zh-CN">简体中文</a></nav></header>
<main id="main"><section class="hero"><div class="eyebrow">ENGLISH EDITION / IN PROGRESS</div>
<h1>Recommender Systems:<br><em>Industrial Architecture and Core Algorithms</em></h1>
<p>By Jingxin Liu. Learn how retrieval, ranking, models, data, and serving fit together in industrial recommender systems.</p>
<p>See each chapter below for PDF language and review status. English reading maps, concept guides, learning paths, and interactive navigation accompany the available previews. English code descriptions and the local Agent guide cover the same public examples and workflows as the Chinese site.</p>
<div class="hero-actions"><a class="button primary" href="./preface.html">Read the English preface</a><a class="button secondary" href="#chapters">Browse all chapters</a></div>
<div class="hero-actions readme-links" role="group" aria-label="Project overview"><a class="button secondary" href="../../README.en.html" lang="en">English project overview (README)</a><a class="button secondary" href="../../README.html" lang="zh-CN">中文 README</a></div>
<p class="edition-status">{len(rows)} released Chinese chapters · {count} English PDFs · {previews} translation previews · {reviewed} reviewed translations</p></section>
<section id="chapters"><div class="section-heading"><div><span class="overline">CHAPTER CATALOG</span><h2>Choose a chapter</h2>
<p>English titles help you navigate. Each PDF link names its language and translation status. Missing English translations always have an explicit Chinese source link.</p></div></div>
<div class="chapter-grid">{''.join(cards)}</div></section>
<section id="roadmap" class="boundary"><span class="overline">TRANSLATION ROADMAP</span><h2>From a preview to a complete edition</h2>
<ol><li>Validate terminology and typesetting with the full preface translation.</li><li>Translate the introductory chapters and recommendation pipeline, then the model and engineering chapters.</li><li>Review formulas, figures, tables, references, and cross-references against each released source PDF.</li><li>Translate concept navigation, learning paths, teaching-code explanations, and Agent instructions.</li></ol>
<p>Translated PDFs have their own pagination. Cite the language, PDF filename, and PDF page. A preview is not an author-reviewed edition.</p>
<p><a href="../../docs/internationalization.html">Translation workflow and terminology</a> · <a href="./code.html">Teaching-code explorer</a> · <a href="./agent.html">Local Agent guide</a></p>
<p>This is a static reading site. AI Q&amp;A and personal learning progress run locally. Check the <a href="../../LICENSE">repository license</a> and the notice inside each PDF before reusing content.</p></section></main>
<footer><span>Recommender Systems / English edition in progress</span><a href="#main">Back to top ↑</a></footer></body></html>
'''


def render_preface(root: Path = ROOT) -> str:
    row = next(row for row in load_editions(root) if row["number"] == 0)
    if row["pdf"] is None:
        raise ValueError("preface PDF required for preview reader")
    url = "../../" + quote(row["pdf"], safe="/-._~") + "#page=1&amp;view=FitH"
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>English Preface Preview | Recommender Systems: Industrial Architecture and Core Algorithms</title>
<meta name="description" content="{escape(description_snippet('Read the complete English preface translation preview, compare it with the released Chinese source PDF, and check the edition status before citing.'), quote=True)}">
<link rel="canonical" href="{BASE}knowledge-map/en/preface.html">
<link rel="stylesheet" href="../style.css?v=hero-actions-3"><link rel="stylesheet" href="./style.css"><script src="../language-data.js" defer></script><script src="../language.js" defer></script></head><body>
<a class="skip" href="#main">Skip to content</a><header class="site-header"><a class="brand" href="./index.html">RECSYS <span>/ English preface</span></a><nav aria-label="Reader navigation"><a href="./index.html#chapters">All chapters</a><a href="../reader.html#ch0&amp;page=1" lang="zh-CN">简体中文</a></nav></header>
<main id="main" class="pdf-reader"><h1>Preface — English translation preview</h1><p>Complete translation of the released Chinese preface, including its original copyright notice. Awaiting author review; pagination differs from the source.</p>
<p><a href="{url}">Open or download the English PDF</a></p>
<iframe class="edition-frame" src="{url}" title="English preface PDF preview"></iframe>
<p>If your browser cannot display the embedded PDF, use the direct PDF link above.</p></main></body></html>
'''


def main() -> None:
    output = ROOT / "knowledge-map/en"
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(render(), encoding="utf-8")
    (output / "preface.html").write_text(render_preface(), encoding="utf-8")
    rows = load_editions()
    (output / "editions.js").write_text("/* Generated edition metadata; no PDF text. */\nwindow.ENGLISH_EDITIONS = " + json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + ";\n")
    (output / "reader.html").write_text(render_reader(), encoding="utf-8")
    from build_english_code import build as build_code
    build_code(ROOT)
    from build_english_map import main as build_map
    build_map(ROOT)
    from build_geo import main as build_geo
    build_geo(ROOT)
    print("English catalog and preface reader generated")


@geo_page("knowledge-map/en/reader.html")
def render_reader() -> str:
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>English Edition PDF Reader | Industrial Recommender Systems Book</title>
<meta name="description" content="{escape(description_snippet('Read English chapter translations with their own PDF pagination, browse all released chapters, and use explicitly labeled Chinese fallbacks when needed.'), quote=True)}">
<link rel="canonical" href="{BASE}knowledge-map/en/reader.html"><link rel="stylesheet" href="../reader.css?v=mobile-pdf-2">
<script src="./editions.js" defer></script><script src="../language-data.js" defer></script><script src="../mobile-pdf.js?v=mobile-pdf-1" defer></script><script src="./reader.js?v=mobile-pdf-2" defer></script>
<script src="../site-links.js?v=routes-3" defer></script><script src="../language.js" defer></script></head><body>
<a class="skip" href="#reader">Skip to PDF reader</a>
<header class="site-header"><a class="brand" href="./map.html">RECSYS <span>/ PDF reader</span></a><nav aria-label="Reader navigation"><a href="./map.html">Knowledge map</a><a href="./index.html">Book home</a><a href="../reader.html" lang="zh-CN">简体中文</a></nav></header>
<main id="reader" class="reader-layout" tabindex="-1">
<aside class="sidebar" aria-labelledby="chapters-heading"><h1 id="chapters-heading">Released chapters</h1><p id="chapter-count">Loading chapters…</p><nav aria-label="Chapter list"><ol id="chapter-list"></ol></nav></aside>
<section class="reading" aria-labelledby="chapter-title">
<div class="reading-heading"><span class="overline">ENGLISH EDITION / CHAPTER PDF</span><h2 id="chapter-title">Choose a chapter</h2><p id="reader-status" role="status" aria-live="polite"></p></div>
<div class="controls" aria-label="Reading controls"><div class="chapter-controls"><a id="previous" href="#">← Previous chapter</a><a id="next" href="#">Next chapter →</a></div>
<form id="page-form"><label for="page-number">PDF page</label><input id="page-number" type="number" min="1" step="1" inputmode="numeric" value="1" required aria-describedby="page-help"><button type="submit">Go</button></form></div>
<p class="hint" id="page-help">Use the page position in this PDF, not the printed book page. Chapters start at page 1; English and Chinese pagination are independent.</p>
<div class="pdf-area"><iframe id="pdf-frame" title="Chapter PDF" loading="eager"></iframe></div>
<div class="fallback"><p>If your browser cannot embed PDFs or preview local files, open the original file directly.</p><a id="direct-pdf" href="../../editions/en/ch00.pdf">Open English PDF ↗</a><a id="chapter-map" href="./map.html">Chapter reading map ↗</a></div>
</section></main>
<footer><span>Chapter PDFs are the book text · Reading progress stays private</span><a href="./map.html">Back to knowledge map ↑</a></footer></body></html>'''


if __name__ == "__main__":
    main()
