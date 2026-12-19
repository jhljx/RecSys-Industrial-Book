#!/usr/bin/env python3
"""English counterpart of the curated chapter/concept index; no PDF extraction."""
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from build_geo import geo_page
from build_english_code import header
from recsys_code import page_name
from recsys_navigation import NavigationIndex
from seo_metadata import description_snippet

BASE = 'https://jhljx.github.io/RecSys-Industrial-Book/'


def concept_links(data: dict, root: Path) -> dict:
    navigation = NavigationIndex(root)
    entries = {}
    for concept in data['concepts']:
        evidence = concept['evidence']
        candidates = navigation._code(concept['id'], [p for p in navigation.papers if concept['id'] in p['concepts']])
        code = next((path for path in candidates if (root / 'knowledge-map/en/code' / page_name(path)).is_file()), None)
        entries[concept['id']] = {'chapter': evidence['chapter'], 'pdf': '/' + evidence['pdf'],
            'page': evidence['pages'][0], 'chapter_map': f"/locales/en/knowledge/chapters/ch{evidence['chapter']:02d}.html",
            'code': '/knowledge-map/en/code/' + page_name(code) if code else '', 'summary': concept['summary']}
    return entries


def link(path: str, label: str) -> str:
    target, separator, query = path.partition('?')
    path = target.replace('.md', '.html') + separator + query
    return f'<a href="{escape(path, quote=True)}">{escape(label)}</a>'


@geo_page("knowledge-map/en/catalog.html")
def render(data: dict, root: Path) -> str:
    navigation = NavigationIndex(root)
    by_chapter = defaultdict(list)
    for concept in data['concepts']:
        by_chapter[concept['chapter']].append(concept)
    def concept_item(concept: dict) -> str:
        source = concept['evidence']
        evidence = '../../' + quote(source['pdf'], safe='/') + '#page=' + str(source['pages'][0]) + '&view=FitH'
        candidates = navigation._code(concept['id'], [p for p in navigation.papers if concept['id'] in p['concepts']])
        code = next((path for path in candidates if (root / 'knowledge-map/en/code' / page_name(path)).is_file()), None)
        code_link = ' · ' + link('./code/' + page_name(code), 'Related teaching code') if code else ''
        return ('<li data-concept="' + escape(concept['id'], quote=True) + '">' + link(concept['url'], concept['title'])
                + ' · ' + link(evidence, f"English PDF · page {source['pages'][0]}") + code_link + '</li>')
    sections = []
    for chapter in data['chapters']:
        n = chapter['number']
        code_link = ' · ' + link('./code.html#ch' + str(n), 'Chapter code') if any((p / 'code/README.md').is_file() for p in root.glob(f'ch{n:02d} *')) else ''
        items = ''.join(concept_item(c) for c in by_chapter[n]) or '<li>No separate concept card is available for this chapter. Use its PDF and reading map.</li>'
        sections.append(f'''<section id="ch{n}" aria-labelledby="chapter-{n}"><h2 id="chapter-{n}">Chapter {n}: {escape(chapter['title'])}</h2>
<p>{link(chapter['map'], 'Chapter reading map')} · {link('./reader.html#ch' + str(n) + '&page=1', 'Read chapter PDF')}{code_link}</p>
<h3>Concepts and source PDF pages</h3><ul>{items}</ul></section>''')
    released = {row['number'] for row in data['chapters']}
    other = [c for c in data['concepts'] if c['chapter'] not in released]
    if other:
        sections.append('<section><h2>Other cited concept cards</h2><p>These cards cover a chapter not released separately. Links identify their released source evidence.</p><ul>'
                        + ''.join(concept_item(c) for c in other) + '</ul></section>')
    focus = {c['id']: c for c in data['concepts']}
    questions = [('two-tower', 'How can large-scale retrieval balance efficiency and sampling bias?'),
                 ('ann-index', 'How should ANN indexes trade recall against latency and memory?'),
                 ('feature-freshness', 'Why are real-time features still stale online?'),
                 ('fallback', 'How should recommendation services degrade after a timeout?')]
    focus_links = ''.join('<li>' + escape(question) + ' ' + link(focus[ident]['url'], focus[ident]['title']) + '</li>'
                          for ident, question in questions if ident in focus)
    chapter_links = ''.join('<li>' + link('#ch' + str(c['number']), f"Chapter {c['number']}: {c['title']}") + '</li>' for c in data['chapters'])
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chapter and Concept Index with PDF Evidence | Industrial Recommender Systems</title>
<meta name="description" content="{escape(description_snippet('Browse English chapter maps, curated concept cards, source PDF page citations and teaching-code links in the static industrial recommender-system index.'), quote=True)}">
<link rel="canonical" href="{BASE}knowledge-map/en/catalog.html"><link rel="stylesheet" href="../style.css?v=bilingual-layout-2"><link rel="stylesheet" href="../document.css">
<script src="../site-links.js?v=routes-3" defer></script><script src="../language-data.js" defer></script><script src="../language.js" defer></script></head><body>
<a class="skip" href="#main">Skip to index</a>{header('./', 'Reading and practice', '../catalog.html')}
<main id="main" class="document catalog-page"><h1>Chapter and concept index</h1>
<p>Browse the same published chapters, independently written concept cards and teaching-code candidates as the Chinese index. Released PDFs are the authoritative book text; concept cards and code pages help with navigation and practice.</p>
<p>The index covers retrieval and ANN, pre-ranking, ranking, multi-task learning, features and offline or online services. Separate book evidence from supplementary explanations and code demonstrations. Candidate code does not prove that a paper or book claim has been implemented.</p>
<p>Evidence links open the English PDF at the page cited by its English concept card. English and Chinese chapter files have independent pagination.</p>
<p>{link('./index.html', 'English edition availability')} · {link('./code.html', 'Complete code catalog')} · {link('./agent.html', 'Local Agent guide')}</p>
<section aria-labelledby="focus-questions"><h2 id="focus-questions">Find evidence for engineering questions</h2><p><a href="./questions.html">Concise answers and selection trade-offs</a></p><ul>{focus_links}</ul><p>Check the released PDF pages cited by each card; teaching code is a separate implementation reference.</p></section>
<nav aria-label="Chapter shortcuts"><h2>Released chapters</h2><ul>{chapter_links}</ul></nav>
{''.join(sections)}</main><footer><span>Recommender Systems / Static index</span><a href="../../llms.txt">AI discovery guide</a><a href="./map.html">Back to knowledge map ↑</a></footer></body></html>'''
