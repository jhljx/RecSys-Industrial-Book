#!/usr/bin/env python3
"""Build the English interactive atlas from curated translations only."""
from __future__ import annotations

import copy
import hashlib
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import quote

from build_knowledge_map import build, frontmatter, section

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    'foundation': ('System Foundations', 'Objectives, feedback, architecture, and evaluation.'),
    'funnel': ('Recommendation Funnel', 'Online decisions from candidate supply to the final list.'),
    'models': ('Core Models', 'Choose retrieval and ranking models within each stage’s budget.'),
    'engineering': ('Data and Serving', 'Keep features, training, inference, and retrieval available and consistent.'),
    'frontiers': ('Challenges and Frontiers', 'Diagnose bias, model watch time, and introduce exploration carefully.'),
    'additional': ('Additional Chapters', 'Released chapters awaiting a permanent topic group.'),
}


def dataset(root: Path = ROOT) -> dict:
    # Reuse the original graph identities and topology, not its Chinese prose.
    data = copy.deepcopy(build(root))
    editions = {r['number']: r for r in json.loads((root / 'editions/manifest.json').read_text())['chapters']}
    registry = json.loads((root / 'locales/en/documents.json').read_text())['documents']
    from build_language_routes import translated_documents
    translated_documents(root)  # Reject stale originals before consuming translations.
    for group in data['groups']:
        group['title'], group['description'] = GROUPS.get(group['id'], GROUPS['additional'])
    translated_chapters = 0
    for chapter in data['chapters']:
        n = chapter['number']
        edition = editions[n]
        chapter.update(title=edition['title'], sourcePdf=chapter['pdf'], translated=False)
        key = f'knowledge/chapters/ch{n:02d}.md'
        chapter['sections'] = []
        if key not in registry:
            chapter['map'] = './untranslated.html?source=' + quote(key, safe='')
            chapter['pdf'] = '../../' + quote(edition['source_pdf'], safe='/')
            chapter['title'] += ' (Chinese PDF)'
            continue
        translated_chapters += 1
        text = (root / registry[key]['path']).read_text()
        chapter.update(map='../../' + registry[key]['path'], translated=True)
        chapter['pdf'] = '../../' + quote(edition['pdf'], safe='/')
        for line in text.splitlines():
            cells = [s.strip() for s in line.strip('| ').split('|')]
            if line.startswith('| ') and len(cells) == 5 and re.search(r'\d', cells[1]):
                chapter['sections'].append(dict(section=cells[0], pages=cells[1], question=cells[3], check=cells[4]))
    headings = {'definition': 'Definition', 'summary': 'Core judgment', 'check': 'Engineering checks',
                'source': 'Book evidence', 'tradeoffs': 'Applicability and tradeoffs',
                'verification': 'Verification', 'misjudgments': 'Common misjudgments'}
    translated_concepts = 0
    for concept in data['concepts']:
        key = f"knowledge/concepts/{concept['id']}.md"
        original_source = concept['source']
        concept.update(translated=key in registry)
        if key in registry:
            translated_concepts += 1
            text = (root / registry[key]['path']).read_text()
            concept.update(title=frontmatter(text)['title'], url='../../' + registry[key]['path'])
            for field, heading in headings.items():
                concept[field] = section(text, heading)
        else:
            for field in headings:
                concept[field] = ''
            concept.update(title=concept['id'] + ' (Chinese guide)',
                           definition='This concept guide has not yet been translated.',
                           summary='Open the explicitly labeled Chinese source or choose a translated concept.',
                           url='./untranslated.html?source=' + quote(key, safe=''))
            pages = re.search(r'PDF\s*第\s*([\d–—\-、\s]+)', original_source)
            concept['source'] = f"Chinese source, Chapter {concept['chapter']}: PDF pages {pages[1].strip() if pages else 'see the original guide'}."
    updates = json.loads((root / 'locales/en/course-updates.json').read_text())['updates']
    by_unit = {(u['course'], u['unit']['id']): u['unit'] for u in updates}
    originals = json.loads((root / 'learning-paths/courses.json').read_text())['courses']
    for row in updates:
        original = next(u for u in originals[row['course']]['units'] if u['id'] == row['unit']['id'])
        actual = hashlib.sha256(json.dumps(original, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if row.get('source_unit_sha256') and row['source_unit_sha256'] != actual:
            raise ValueError(f"Stale English course unit: {row['unit']['id']}")
    for path in data['paths']:
        path.update(title='New Engineer Path' if path['id'] == 'new-engineer' else 'Graduate Research Path',
                    audience='New and junior recommendation engineers' if path['id'] == 'new-engineer' else 'Graduate students and recommendation researchers',
                    url='./courses.html#' + path['id'])
        for unit in path['units']:
            original = by_unit.get((path['id'], unit['id']))
            unit['translated'] = original is not None
            if original:
                for field in ('title', 'deliverable', 'reading'):
                    unit[field] = original[field]
            else:
                unit.update(title=f"Week {unit['week']} — translation pending", reading='Consult the original Chinese course.',
                            deliverable='This unit has not yet been translated. Its chapter and concept IDs are retained for navigation.')
    data['translationCoverage'] = dict(chapters=translated_chapters, concepts=translated_concepts,
                                       units=len(by_unit), totalChapters=len(data['chapters']),
                                       totalConcepts=len(data['concepts']))
    # Paper metadata already uses original English publication titles. Source
    # page coordinates remain Chinese and the UI labels them explicitly.
    for paper in data['papers']:
        if re.search(r'[\u4e00-\u9fff]', paper['method']):
            paper['method'] = paper['id']
    return data


def main(root: Path = ROOT) -> None:
    out = root / 'knowledge-map/en'
    out.mkdir(exist_ok=True)
    (out / 'map.html').write_text((root / 'tools/templates/english_map.html').read_text())
    data = dataset(root)
    courses = json.loads((root / 'locales/en/course-updates.json').read_text())['updates']
    chapters = {c['number']: c for c in data['chapters']}
    sections = []
    for path in data['paths']:
        cards = []
        for row in courses:
            if row['course'] != path['id']:
                continue
            unit = row['unit']
            checks = ''.join('<li>' + escape(s) + '</li>' for s in unit['acceptance'])
            questions = ''.join('<li>' + escape(s) + '</li>' for s in unit['questions'])
            practice = ''.join('<pre><code>' + escape(s) + '</code></pre>' for s in unit.get('practice', []))
            links = ' · '.join(f'<a href="./reader.html#ch{n}&amp;page=1">Chapter {n}: {escape(chapters[n]["title"])}</a>' for n in unit['chapters'])
            cards.append(f'<article class="boundary" id="{unit["id"]}"><span class="overline">WEEK {unit["week"]} / {unit["id"]}</span><h3>{escape(unit["title"])}</h3><p>{links}</p><p>{escape(unit["reading"])}</p><h4>Deliverable</h4><p>{escape(unit["deliverable"])}</p><h4>Acceptance checks</h4><ul>{checks}</ul><h4>Questions</h4><ul>{questions}</ul>{practice}<details><summary>Stable concept IDs</summary><p>{escape(", ".join(unit["concepts"]))}</p></details></article>')
        sections.append(f'<section id="{path["id"]}"><h2>{escape(path["title"])}</h2><p>{escape(path["audience"])}</p>{"".join(cards)}</section>')
    (out / 'courses.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>English Learning Paths | Industrial Recommender Systems</title><meta name="description" content="Study industrial recommender systems through two English courses, with chapter readings, practical tasks, deliverables, and acceptance checks."><link rel="canonical" href="https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/en/courses.html"><link rel="stylesheet" href="../style.css"><script src="../site-links.js" defer></script><script src="../language-data.js" defer></script><script src="../language.js" defer></script></head><body><header class="site-header"><a class="brand" href="./map.html">RECSYS / Learning paths</a><nav><a href="./index.html">Chapters</a><a href="../../learning-paths/new-engineer.md" lang="zh-CN">简体中文</a></nav></header><main><h1>English learning paths</h1><p>Practice runs locally. PDF readings explicitly name their language; English and Chinese pagination differ. Course translations do not imply the corresponding book chapters are translated.</p>' + ''.join(sections) + '</main></body></html>')
    (out / 'map-data.js').write_text('/* Generated English curated metadata. */\nwindow.KNOWLEDGE_MAP = '
                                  + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n')
    replacements = json.loads((root / 'locales/en/map-ui.json').read_text())['replacements']
    for name, target in [('app.js', 'map-app.js'), ('paper-map.js', 'map-papers.js')]:
        script = (root / 'knowledge-map' / name).read_text()
        for source, translated in replacements:
            script = script.replace(source, translated)
        # Code pages currently remain Chinese; preserve their real URLs.
        script = script.replace('`./code.html#', '`../code.html#')
        if name == 'app.js':
            script = script.replace('row.url))', r"'../' + row.url.replace(/^\.\//, '')))")
            script = script.replace("  const chapters = new Map", "  $('translation-coverage').textContent = `${data.translationCoverage.chapters}/${data.translationCoverage.totalChapters} English reading maps · ${data.translationCoverage.concepts}/${data.translationCoverage.totalConcepts} English concept guides. Untranslated entries are labeled explicitly.`;\n  const chapters = new Map")
        else:
            script = script.replace('`./reader.html#ch${paper.chapter}&page=${paper.pages[0]}`',
                                    '`../reader.html#ch${paper.chapter}&page=${paper.pages[0]}`')
        (out / target).write_text('/* Generated English UI; edit locales/en/map-ui.json. */\n' + script)
    print('English interactive map generated:', data['translationCoverage'])


if __name__ == '__main__':
    main()
