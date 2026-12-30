#!/usr/bin/env python3
"""Build the English interactive atlas from curated translations only."""
from __future__ import annotations
from seo_metadata import description_snippet

import copy
import hashlib
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import quote

from build_knowledge_map import build, frontmatter, section
from reading_checkpoints import checkpoints, check_pair
from build_english_evidence import concept_evidence, paper_evidence

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    'foundation': ('System Foundations', 'Objectives, feedback, architecture, and evaluation.'),
    'funnel': ('Recommendation Funnel', 'Online decisions from candidate supply to the final list.'),
    'models': ('Core Models', 'Choose retrieval and ranking models within each stage’s budget.'),
    'engineering': ('Data and Serving', 'Keep features, training, inference, and retrieval available and consistent.'),
    'frontiers': ('Challenges and Frontiers', 'Diagnose bias, model watch time, and learn exploration and multiobjective policies.'),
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
        source_rows = chapter['sections']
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
        chapter['sections'] = checkpoints(text, n, english=True)
        check_pair(n, source_rows, chapter['sections'])
    headings = {'definition': ('Definition',), 'summary': ('Core judgment', 'Key judgment'),
                'check': ('Engineering checks',), 'source': ('Book evidence',),
                'tradeoffs': ('Applicability and tradeoffs', 'Applicability and trade-offs'),
                'verification': ('Verification', 'Validation'),
                'misjudgments': ('Common misjudgments', 'Common misjudgment', 'Common misinterpretations')}
    translated_concepts = 0
    for concept in data['concepts']:
        key = f"knowledge/concepts/{concept['id']}.md"
        original_source = concept['source']
        concept.update(translated=key in registry)
        if key in registry:
            translated_concepts += 1
            text = (root / registry[key]['path']).read_text()
            concept.update(title=frontmatter(text)['title'], url='../../' + registry[key]['path'])
            for field, aliases in headings.items():
                concept[field] = next((value for heading in aliases if (value := section(text, heading))), '')
            concept['evidence'] = concept_evidence(concept['source'], editions)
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
    pointers = paper_evidence(data['papers'], editions, root)
    for paper in data['papers']:
        paper['sourcePages'] = paper['pages']
        paper['pages'] = pointers[paper['id']]['pages']
        paper['section'] = pointers[paper['id']]['section']
        if re.search(r'[\u4e00-\u9fff]', paper['method']):
            paper['method'] = paper['id']
    return data


def main(root: Path = ROOT) -> None:
    out = root / 'knowledge-map/en'
    out.mkdir(exist_ok=True)
    (out / 'map.html').write_text((root / 'tools/templates/english_map.html').read_text())
    data = dataset(root)
    from build_english_catalog import render as render_catalog, concept_links
    (out / 'catalog.html').write_text(render_catalog(data, root))
    (root / '_data/english_concept_links.json').write_text(json.dumps(concept_links(data, root), ensure_ascii=False, indent=2) + '\n')
    courses = json.loads((root / 'locales/en/course-updates.json').read_text())['updates']
    chapters = {c['number']: c for c in data['chapters']}
    sections = []
    for path in data['paths']:
        cards = []
        by_id = {row['unit']['id']: row['unit'] for row in courses if row['course'] == path['id']}
        for original in path['units']:
            if original['id'] not in by_id:
                continue
            unit = by_id[original['id']]
            checks = ''.join('<li>' + escape(s) + '</li>' for s in unit['acceptance'])
            questions = ''.join('<li>' + escape(s) + '</li>' for s in unit['questions'])
            practice = ''.join('<pre><code>' + escape(s) + '</code></pre>' for s in unit.get('practice', []))
            links = ''.join(f'<a href="./reader.html#ch{n}&amp;page=1">Chapter {n}: {escape(chapters[n]["title"])}</a>' for n in unit['chapters'])
            card_class = 'course-card course-card--capstone' if unit['id'].endswith('-12') else 'course-card'
            cards.append(f'<article class="{card_class}" id="{unit["id"]}"><span class="overline">WEEK {unit["week"]} / {unit["id"]}</span><h3>{escape(unit["title"])}</h3><div class="course-chapters">{links}</div><p class="course-reading">{escape(unit["reading"])}</p><h4>Deliverable</h4><p>{escape(unit["deliverable"])}</p><h4>Acceptance checks</h4><ul>{checks}</ul><h4>Questions</h4><ul>{questions}</ul>{practice}<details><summary>Stable concept IDs</summary><p>{escape(", ".join(unit["concepts"]))}</p></details></article>')
        sections.append(f'<section class="course-section" id="{path["id"]}"><div class="section-heading"><div><h2>{escape(path["title"])}</h2><p>{escape(path["audience"])}</p><p><a href="../../locales/en/learning-paths/{path["id"]}.html">Path overview and study guidance</a></p></div></div><div class="course-card-grid">{"".join(cards)}</div></section>')
    (out / 'courses.html').write_text(f"""<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>English Learning Paths | Industrial Recommender Systems</title>
<meta name="description" content="{escape(description_snippet('Study industrial recommender systems through two English courses, with chapter readings, practical tasks, deliverables, and acceptance checks.'), quote=True)}">
<link rel="canonical" href="https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/en/courses.html">
<link rel="stylesheet" href="../style.css?v=bilingual-layout-2"><link rel="stylesheet" href="./style.css?v=english-layout-3">
<script src="../site-links.js?v=routes-3" defer></script><script src="../language-data.js" defer></script><script src="../language.js" defer></script>
</head><body><a class="skip" href="#main">Skip to content</a>
<header class="site-header"><a class="brand" href="./map.html">RECSYS <span>/ Learning paths</span></a>
<nav aria-label="Main navigation"><a href="./map.html">Knowledge map</a><a href="./index.html">Chapters</a><a href="./reader.html">Read PDFs</a><a href="./code.html">Code</a><a href="./agent.html">Local Agent</a><a href="../../learning-paths/new-engineer.md" lang="zh-CN">简体中文</a></nav></header>
<main id="main" class="english-courses"><div class="courses-intro"><span class="overline">TWO PATHS / TWELVE WEEKS</span>
<h1>English learning paths</h1><p>Choose the engineering or research path. Each week connects chapter readings with a practical deliverable and acceptance checks.</p>
<nav class="courses-nav" aria-label="Choose a learning path"><a class="button primary" href="#new-engineer">New Engineer Path</a><a class="button secondary" href="#graduate">Graduate Research Path</a></nav>
<p class="courses-note">Practice runs locally. PDF readings name their language and use each chapter file's page positions.</p></div>""" + ''.join(sections) +
        '<footer><span>Recommender Systems / Learning paths</span><a href="#main">Back to top ↑</a></footer></main></body></html>')

    (out / 'map-data.js').write_text('/* Generated English curated metadata. */\nwindow.KNOWLEDGE_MAP = '
                                  + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n')
    replacements = json.loads((root / 'locales/en/map-ui.json').read_text())['replacements']
    # Replace complete phrases before their shorter fragments.  Otherwise a
    # generic entry such as 「论文方法」 can partially rewrite a longer
    # sentence and prevent its curated English translation from matching.
    replacements = sorted(replacements, key=lambda pair: len(pair[0]), reverse=True)
    for name, target in [('app.js', 'map-app.js'), ('paper-map.js', 'map-papers.js')]:
        script = (root / 'knowledge-map' / name).read_text()
        for source, translated in replacements:
            script = script.replace(source, translated)
        if name == 'app.js':
            script = script.replace("  const chapters = new Map", "  $('translation-coverage').textContent = `${data.translationCoverage.chapters}/${data.translationCoverage.totalChapters} English reading maps · ${data.translationCoverage.concepts}/${data.translationCoverage.totalConcepts} English concept guides. Untranslated entries are labeled explicitly.`;\n  const chapters = new Map")
            start = script.index('      const citationChapter =')
            end = script.index('      add(panel, actions);', start)
            script = script[:start] + """      const citationChapter = chapters.get(c.evidence.chapter);
      add(actions, link('Read cited English PDF ↗', `./reader.html#ch${c.evidence.chapter}&page=${c.evidence.pages[0]}`));
      if (chapters.has(c.chapter) && c.evidence.chapter !== c.chapter)
        add(actions, link('Chapter PDF ↗', `./reader.html#ch${c.chapter}`));
""" + script[end:]
        (out / target).write_text('/* Generated English UI; edit locales/en/map-ui.json. */\n' + script)
    print('English interactive map generated:', data['translationCoverage'])


if __name__ == '__main__':
    main()
