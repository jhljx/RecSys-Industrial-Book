#!/usr/bin/env python3
"""Build English teaching-code pages from public sources and curated descriptions."""
from __future__ import annotations

import hashlib
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

from build_code_pages import overview
from recsys_code import page_name

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://jhljx.github.io/RecSys-Industrial-Book/'


def load_entries(root: Path = ROOT) -> list[dict]:
    source = (root / 'knowledge-map/code-data.js').read_text()
    entries = json.loads(source.split('window.CHAPTER_CODE = ', 1)[1].strip().removesuffix(';'))
    registry = json.loads((root / 'locales/en/code-descriptions.json').read_text())
    if registry.get('version') != 1:
        raise ValueError('unsupported English code-description registry')
    for source, baseline in registry.get('page_sources', {}).items():
        if hashlib.sha256((root / source).read_bytes()).hexdigest() != baseline:
            raise ValueError(f'English workflow page is stale: {source}')
    descriptions = registry['sources']
    if set(descriptions) != {row['path'] for row in entries}:
        raise ValueError('English code descriptions must cover every public source exactly once')
    translated = []
    for row in entries:
        description = descriptions[row['path']]
        actual = hashlib.sha256(row['description'].encode()).hexdigest()
        if actual != description['source_description_sha256']:
            raise ValueError(f"English code description is stale: {row['path']}")
        text = description['description'].strip()
        if not text or any('\u4e00' <= c <= '\u9fff' for c in text):
            raise ValueError(f"Missing English code description: {row['path']}")
        translated.append({**row, 'description': text})
    return translated


def header(relative: str, title: str, original: str) -> str:
    return f'''<header class="site-header"><a class="brand" href="{relative}map.html">RECSYS <span>/ {title}</span></a>
<nav aria-label="Main navigation"><a href="{relative}map.html">Knowledge map</a><a href="{relative}catalog.html">Catalog</a><a href="{relative}reader.html">Read PDFs</a><a href="{relative}code.html">Code</a><a href="{relative}courses.html">Learning paths</a><a href="{relative}agent.html">Local Agent</a><a href="{original}" lang="zh-CN">简体中文</a></nav></header>'''


def render_source(row: dict, root: Path = ROOT) -> str:
    path = root / row['path']
    source = path.read_text(encoding='utf-8', errors='replace')
    _, symbols = overview(path, source)
    lines = source.splitlines()
    code = ''.join(f'<span id="L{i}" class="source-line"><a class="line-number" href="#L{i}" aria-label="Line {i}">{i}</a><span>{escape(line)}</span></span>'
                   for i, line in enumerate(lines, 1))
    structure = ('<ol class="symbol-list">' + ''.join(
        f'<li><a href="#L{item["line"]}"><code>{escape(str(item["name"]))}</code> · Line {item["line"]} · {item["kind"]}</a></li>'
        for item in symbols) + '</ol>') if symbols else '<p>No top-level Python classes or functions were extracted. Read the complete source by line.</p>'
    name = escape(path.name)
    chapter = row['chapter']
    filename = page_name(row['path'])
    description = f'Read {path.name} in Chapter {chapter}: source code, English explanation, function entry points and links to the chapter PDF.'
    if len(description) > 155:
        description = f'Chapter {chapter} example {path.name}: English overview, complete source, line anchors and PDF navigation.'[:155]
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{name} | Chapter {chapter} Teaching Code | Industrial Recommender Systems</title>
<meta name="description" content="{escape(description, quote=True)}">
<link rel="canonical" href="{BASE}knowledge-map/en/code/{filename}">
<link rel="stylesheet" href="../../style.css?v=bilingual-layout-2"><link rel="stylesheet" href="../../code.css">
<script src="../../code.js?v=bilingual-code-1" defer></script><script src="../../site-links.js?v=routes-3" defer></script><script src="../../language-data.js" defer></script><script src="../../language.js" defer></script></head><body>
<a class="skip" href="#main">Skip to source</a>{header('../', 'Code', '../../code/' + filename)}
<main id="main" class="code-page" data-source="{escape(row['path'], quote=True)}">
<div class="overline">CH {chapter:02d} / SOURCE EXAMPLE</div><h1>{name}</h1><p class="source-path">{escape(row['path'])}</p>
<div class="detail-links"><a href="../../../locales/en/knowledge/chapters/ch{chapter:02d}.html">Chapter reading map ↗</a><a href="../../../{quote(row['path'], safe='/')}">Original source ↗</a><a href="../reader.html#ch{chapter}&amp;page=1">Read Chapter {chapter} PDF ↗</a></div>
<section class="code-intro" aria-labelledby="overview"><h2 id="overview">What this example covers</h2><p>{escape(row['description'])}</p>
<p class="boundary-note">This English overview translates the public chapter-code description. Original source, identifiers, comments and docstrings are preserved below. Code examples and their README explanations do not prove a claim in the book or establish a successful run; verify the relevant PDF page and actual behavior separately.</p></section>
<section class="code-intro" aria-labelledby="structure"><h2 id="structure">Source structure and entry points</h2>{structure}</section>
<section class="code-source" aria-labelledby="source-title"><div class="source-toolbar"><h2 id="source-title">Complete source · {len(lines)} lines</h2><button type="button" id="copy-code">Copy source</button></div><pre><code id="source-code" class="language-{escape(row['language'])}">{code}</code></pre></section>
<section class="code-intro"><h2>Use this example for learning or implementation</h2><ol><li>Read the chapter README for dependencies and runtime costs. Identify inputs, outputs and the key transformation.</li><li>Locate the relevant concept in the released PDF. Separate book evidence from code demonstrations.</li><li>Run a single example only after checking dependencies and cost. Change one parameter and record the real output and a failure case.</li><li>When implementing new code, identify what you reused, what changed, what you tested and which production integrations remain. Examples marked [MOCK] are teaching substitutes.</li></ol></section>
</main><footer><span>Public teaching source / English explanation</span><a href="../code.html#ch{chapter}">Back to chapter code ↑</a></footer></body></html>'''


def build(root: Path = ROOT) -> list[dict]:
    entries = load_entries(root)
    output = root / 'knowledge-map/en/code'
    output.mkdir(parents=True, exist_ok=True)
    for row in entries:
        (output / page_name(row['path'])).write_text(render_source(row, root), encoding='utf-8')
    expected = {page_name(row['path']) for row in entries}
    for page in output.glob('*.html'):
        if page.name not in expected:
            page.unlink()
    (root / 'knowledge-map/en/code-data.js').write_text(
        '/* Generated English code metadata; edit locales/en/code-descriptions.json. */\nwindow.CHAPTER_CODE = '
        + json.dumps(entries, ensure_ascii=False, separators=(',', ':')) + ';\n')
    for name in ('code.html', 'agent.html'):
        (root / 'knowledge-map/en' / name).write_text((root / 'tools/templates' / ('english_' + name)).read_text())
    print(f'English code pages: {len(entries)} sources; English Local Agent guide generated')
    return entries


if __name__ == '__main__':
    build()
