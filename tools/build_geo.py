#!/usr/bin/env python3
"""Generate cited question navigation and machine-readable public semantics.

Only curated cards and edition metadata are consumed; never extracted PDF text.
"""
from __future__ import annotations
from seo_metadata import description_snippet, page_title

from functools import wraps
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://jhljx.github.io/RecSys-Industrial-Book/'
START, END = '<!-- GEO: generated -->', '<!-- /GEO -->'
STATIC_PAIRS = [
    ('knowledge-map/index.html', 'knowledge-map/en/map.html'),
    ('knowledge-map/catalog.html', 'knowledge-map/en/catalog.html'),
    ('knowledge-map/reader.html', 'knowledge-map/en/reader.html'),
    ('knowledge-map/questions.html', 'knowledge-map/en/questions.html'),
    ('README.md', 'README.en.md'),
]


def public_path(path: str) -> str:
    if path == 'knowledge-map/index.html':
        return 'knowledge-map/'
    if path.endswith('README.md') and '/' in path:
        return path.removesuffix('README.md')
    return path.removesuffix('.md') + '.html' if path.endswith('.md') else path


def absolute(path: str) -> str:
    return BASE + quote(public_path(path).lstrip('/'), safe='/-._~#=&')


def pairs(root: Path = ROOT) -> dict:
    registry = json.loads((root / 'locales/en/documents.json').read_text())['documents']
    rows = [(source, row['path']) for source, row in registry.items()] + STATIC_PAIRS
    result = {}
    for zh, en in rows:
        # Only actual counterparts, never translation-pending or course redirects.
        if (root / zh).is_file() and (root / en).is_file():
            value = {'zh': absolute(zh), 'en': absolute(en)}
            for source in (zh, en):
                result[source] = value
                result[public_path(source)] = value
    return result


def json_script(value: dict) -> str:
    # A translated title must never terminate a script element.
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')


def partition(rows: dict) -> dict:
    """Store actual source routes once, with shared language pairs and native graphs."""
    output = {'geo_zh': {}, 'geo_en': {}, 'geo_pairs': {}}
    for path, row in rows.items():
        language = 'en' if path.startswith('locales/en/') or '/en/' in path or path == 'README.en.md' else 'zh'
        value = {key: item for key, item in row.items() if key != 'alternates'}
        if row.get('alternates'):
            pair = row['alternates']
            key = pair['zh'].removeprefix(BASE)
            output['geo_pairs'][key] = pair
            value['pair'] = key
        output['geo_' + language][path] = value
    return output


def course_graph(root: Path, english: bool, course_id: str | None = None) -> list:
    courses = json.loads((root / 'learning-paths/courses.json').read_text())['courses']
    updates = json.loads((root / 'locales/en/course-updates.json').read_text())['updates']
    result = []
    for ident, course in courses.items():
        if course_id and ident != course_id:
            continue
        original = absolute('learning-paths/' + ident + '.md')
        translated = absolute('knowledge-map/en/courses.html') + '#' + ident
        url = translated if english else original
        title = ('New Engineer Path' if ident == 'new-engineer' else 'Graduate Research Path') if english else course['title']
        description = ('New and junior recommendation engineers' if ident == 'new-engineer' else 'Graduate students and recommendation researchers') if english else course['audience']
        entity = {'@type': 'Course', '@id': url, 'url': url, 'name': title,
                  'description': description, 'inLanguage': 'en' if english else 'zh-Hans',
                  'timeRequired': 'P12W', 'isBasedOn': {'@id': BASE + '#book-' + ('en' if english else 'zh-Hans')}}
        entity['translationOfWork' if english else 'workTranslation'] = {'@id': original if english else translated}
        if english:
            entity['hasPart'] = [{'@type': 'LearningResource', 'name': row['unit']['title'],
                                  'url': absolute('knowledge-map/en/courses.html') + '#' + row['unit']['id'],
                                  'learningResourceType': 'Learning unit', 'description': row['unit']['deliverable']}
                                 for row in updates if row['course'] == ident]
        result.append(entity)
    return result


def book_graph(root: Path, english: bool) -> list:
    editions = json.loads((root / 'editions/manifest.json').read_text())['chapters']
    lang = 'en' if english else 'zh-Hans'
    ident = BASE + '#book-' + lang
    author = {'@type': 'Person', 'name': '刘京欣', 'alternateName': 'Jingxin Liu'}
    book = {'@type': 'Book', '@id': ident, 'name': 'Recommender Systems: Industrial Architecture and Core Algorithms' if english else '推荐系统：工业架构与核心算法',
            'inLanguage': lang, 'author': author, 'url': absolute('knowledge-map/en/index.html' if english else 'knowledge-map/'),
            'hasPart': []}
    if english:
        book['translationOfWork'] = {'@id': BASE + '#book-zh-Hans'}
        book['description'] = 'English translation preview of the released chapters; awaiting author and technical review. Pagination differs from Chinese.'
    else:
        book['workTranslation'] = {'@id': BASE + '#book-en'}
    chapters = []
    for row in editions:
        pdf = row['pdf'] if english else row['source_pdf']
        if not pdf:
            continue
        chapter = {'@type': 'Chapter', '@id': absolute(pdf), 'url': absolute(pdf), 'position': row['number'],
                   'name': row['title'] if english else Path(pdf).stem, 'inLanguage': lang, 'isPartOf': {'@id': ident}}
        chapters.append(chapter)
        book['hasPart'].append({'@id': chapter['@id']})
    listing = {'@type': 'ItemList', 'name': 'Released chapter PDFs' if english else '已发布章节 PDF',
               'numberOfItems': len(chapters), 'itemListElement': [
                   {'@type': 'ListItem', 'position': n, 'item': {'@id': ch['@id']}} for n, ch in enumerate(chapters, 1)]}
    return [book, listing, *chapters]


def metadata(root: Path = ROOT) -> dict:
    from build_knowledge_map import build, frontmatter, section
    from build_english_evidence import concept_evidence
    from recsys_navigation import NavigationIndex
    data = build(root)
    navigation = NavigationIndex(root)
    registry = json.loads((root / 'locales/en/documents.json').read_text())['documents']
    editions = {r['number']: r for r in json.loads((root / 'editions/manifest.json').read_text())['chapters']}
    language_pairs = pairs(root)
    result = {}
    sets = {'zh': [], 'en': []}
    for concept in data['concepts']:
        source = f"knowledge/concepts/{concept['id']}.md"
        original = navigation.concepts[concept['id']]
        chapter = navigation.chapters[original['evidence_chapter']]
        english_text = (root / registry[source]['path']).read_text()
        english_title = frontmatter(english_text)['title']
        english_evidence = concept_evidence(english_text, editions)
        english_summary = section(english_text, 'Core judgment') or section(english_text, 'Key judgment')
        for lang, path in [('zh', source), ('en', registry[source]['path'])]:
            title = english_title if lang == 'en' else concept['title']
            evidence = {'pdf': english_evidence['pdf'], 'page': english_evidence['pages'][0], 'summary': english_summary} if lang == 'en' else {'pdf': '/' + chapter['pdf'], 'page': original['pdf_page']}
            page = absolute(path)
            description = evidence.get('summary', concept['summary'])
            alternate = concept['title'] if lang == 'en' else english_title
            term = {'@type': 'DefinedTerm', '@id': page + '#term', 'name': title, 'alternateName': alternate,
                    'description': section(english_text, 'Definition') if lang == 'en' else concept['definition'], 'termCode': concept['id'], 'url': page,
                    'inDefinedTermSet': absolute('knowledge-map/en/catalog.html' if lang == 'en' else 'knowledge-map/catalog.html') + '#terms'}
            article = {'@type': 'TechArticle', '@id': page, 'url': page, 'headline': title,
                       'description': description, 'inLanguage': 'en' if lang == 'en' else 'zh-Hans',
                       'about': {'@id': term['@id']}, 'citation': absolute(evidence['pdf']) + '#page=' + str(evidence['page']),
                       'isBasedOn': {'@id': BASE + '#book-' + ('en' if lang == 'en' else 'zh-Hans')}}
            article['author'] = {'@type': 'Organization', 'name': 'RecSys-Industrial-Book contributors',
                                 'url': 'https://github.com/jhljx/RecSys-Industrial-Book'}
            graph = {'@context': 'https://schema.org', '@graph': [term, article]}
            result[path] = {'alternates': language_pairs.get(path), 'canonical': page,
                            'citation': {'pdf': absolute(evidence['pdf']), 'page': evidence['page'], 'url': article['citation']},
                            'jsonld': graph}
            sets[lang].append(term)
    for path in ['knowledge-map/index.html', 'knowledge-map/en/map.html', 'knowledge-map/en/index.html',
                 'knowledge-map/catalog.html', 'knowledge-map/en/catalog.html', 'knowledge-map/reader.html',
                 'knowledge-map/en/reader.html', 'README.md', 'README.en.md']:
        english = '/en/' in path or path == 'README.en.md'
        graph = book_graph(root, english)
        if path.endswith('catalog.html'):
            terms = sets['en' if english else 'zh']
            graph.extend([{'@type': 'DefinedTermSet', '@id': absolute(path) + '#terms', 'name': 'Concept navigation terms' if english else '概念导航术语',
                           'url': absolute(path), 'hasDefinedTerm': [{'@id': t['@id']} for t in terms]}])
        result[path] = {'alternates': language_pairs.get(path), 'canonical': absolute(path),
                        'jsonld': {'@context': 'https://schema.org', '@graph': graph}}
    for path, course_id in [('learning-paths/new-engineer.md', 'new-engineer'),
                            ('learning-paths/graduate.md', 'graduate'), ('knowledge-map/en/courses.html', None)]:
        result[path] = {'canonical': absolute(path), 'alternates': language_pairs.get(path), 'jsonld': {'@context': 'https://schema.org',
                        '@graph': course_graph(root, '/en/' in path, course_id)}}
    for path, value in language_pairs.items():
        if (root / path).is_file() and not (path.endswith('.html') and (root / path).read_text().startswith('---\n')):
            result.setdefault(path, {'alternates': value})
    return result


def head(row: dict) -> str:
    tags = []
    if row.get('alternates'):
        pair = row['alternates']
        for lang, url in [('zh-Hans', pair['zh']), ('en', pair['en']), ('x-default', pair['zh'])]:
            tags.append(f'<link rel="alternate" hreflang="{lang}" href="{escape(url, quote=True)}">')
    if row.get('jsonld'):
        tags.append('<script type="application/ld+json">' + json_script(row['jsonld']) + '</script>')
    return START + '\n' + '\n'.join(tags) + '\n' + END


def annotate(source: str, path: str, root: Path = ROOT) -> str:
    row = metadata(root).get(path)
    if not row:
        return source
    source = re.sub(re.escape(START) + r'.*?' + re.escape(END) + r'\n?', '', source, flags=re.S)
    source = re.sub(r'\s*<link\b[^>]*hreflang=[^>]*>', '', source)
    return source.replace('</head>', head(row) + '\n</head>', 1)


def geo_page(path: str):
    def decorate(render):
        @wraps(render)
        def wrapped(*args, **kwargs):
            root = kwargs.get('root', next((a for a in args if isinstance(a, Path)), ROOT))
            return annotate(render(*args, **kwargs), path, root)
        return wrapped
    return decorate


def questions(root: Path = ROOT) -> list:
    return json.loads((root / 'knowledge/geo-questions.json').read_text())['questions']


def discovery_navigation(root: Path = ROOT) -> str:
    """Public discovery routes, separate from instructions requiring a local checkout."""
    from build_knowledge_map import build
    data = build(root)
    editions = {row['number']: row for row in json.loads((root / 'editions/manifest.json').read_text())['chapters']}
    concepts = len(data['concepts'])
    lines = ['# RecSys-Industrial-Book', '',
             '> 推荐系统：工业架构与核心算法 / Recommender Systems: Industrial Architecture and Core Algorithms, by 刘京欣 (Jingxin Liu).', '',
             '<!-- Generated navigation: tools/build_geo.py; no extracted book text. -->', '',
             '## Authoritative content and citation rules', '',
             'Released chapter PDFs are the authoritative book content. Concept cards, question guides and teaching code are independently written navigation and engineering context, not substitute chapters.',
             'English PDFs are translation previews awaiting author and technical review. English and Chinese pagination is independent; collected-volume page numbers must not be used as chapter-PDF page numbers.',
             'For a book claim, cite the language, chapter PDF filename and exact PDF page using its direct PDF URL with #page=N. Use the concept HTML as the canonical guide URL, not as a replacement for the PDF source. Separate Book evidence / 本书依据 from Extended guidance / 扩展说明. Do not infer production readiness or online results from teaching mocks.', '',
             '## Complete public knowledge navigation', '',
             f'The indexes below cover all {concepts} current concepts and {len(data["chapters"])} released chapters. Selected questions and concepts later in this file are examples, not the full topic coverage. The current concept catalog is curated coverage, not every fact in the book.', '']
    entries = [('Chinese complete chapter and concept index', 'knowledge-map/catalog.html'),
               ('English complete chapter and concept index', 'knowledge-map/en/catalog.html'),
               ('Chinese chapter PDF reader', 'knowledge-map/reader.html'), ('English chapter PDF reader', 'knowledge-map/en/reader.html'),
               ('English PDF availability and preview status', 'knowledge-map/en/index.html'),
               ('Chinese interactive knowledge and paper map', 'knowledge-map/index.html'), ('English interactive knowledge and paper map', 'knowledge-map/en/map.html'),
               ('Chinese engineering question guides', 'knowledge-map/questions.html'), ('English engineering question guides', 'knowledge-map/en/questions.html'),
               ('Chinese teaching-code explorer', 'knowledge-map/code.html'), ('English teaching-code explorer', 'knowledge-map/en/code.html'),
               ('Chinese project overview', 'README.md'), ('English project overview', 'README.en.md')]
    lines.extend('- [' + label + '](' + absolute(path) + ')' for label, path in entries)
    lines.extend(['', '## Released chapters: full bilingual index routes', '',
                  'Each chapter index contains its reading map, concept guides and available teaching-code links. Direct PDFs below start at chapter PDF page 1; use the cited page from the relevant guide for a specific claim.', '',
                  '| Chapter | Chinese title | English title | Concept indexes | Released chapter PDFs |',
                  '|---|---|---|---|---|'])
    for chapter in data['chapters']:
        number = chapter['number']; edition = editions[number]
        indexes = '[中文](' + absolute('knowledge-map/catalog.html') + '#ch' + str(number) + ') · [English](' + absolute('knowledge-map/en/catalog.html') + '#ch' + str(number) + ')'
        pdfs = '[中文 PDF](' + absolute(edition['source_pdf']) + '#page=1)'
        if edition['pdf']:
            pdfs += ' · [English preview PDF](' + absolute(edition['pdf']) + '#page=1)'
        else:
            pdfs += ' · English PDF not released'
        lines.append(f'| {number} | {chapter["title"].replace("|", "/")} | {edition["title"].replace("|", "/")} | {indexes} | {pdfs} |')
    lines.extend(['', '## Learning paths', ''])
    for ident, label in [('new-engineer', 'New and junior engineer path'), ('graduate', 'Graduate research path')]:
        lines.append('- ' + label + ': [中文](' + absolute('learning-paths/' + ident + '.md') + ') · [English](' + absolute('knowledge-map/en/courses.html') + '#' + ident + ')')
    lines.extend(['', '## Source policy and discovery metadata', '',
                  '- [Repository and source instructions](https://github.com/jhljx/RecSys-Industrial-Book/blob/main/AGENTS.md)',
                  '- [Project citation metadata](https://github.com/jhljx/RecSys-Industrial-Book/blob/main/CITATION.cff)',
                  '- [Sitemap](' + BASE + 'sitemap.xml)', '- [Concise discovery entry](' + BASE + 'llms.txt)', '',
                  'Concept HTML pages expose canonical URLs, reciprocal language links and JSON-LD with chapter-PDF citations. Planned chapters have no invented public PDF links. A sitemap, llms file or structured-data entry does not prove search indexing or AI citation.', '',
                  '## Local Agent use — requires cloning the repository', '',
                  '- [中文 Agent guide](' + absolute('docs/agent-guide.md') + ')',
                  '- [English Agent guide](' + absolute('knowledge-map/en/agent.html') + ')', '',
                  'Run these commands from a local checkout. The static website does not execute them or read personal learning state.', '',
                  '```bash', 'python3 tools/recsys_agent.py index', 'python3 tools/recsys_agent.py search "双塔召回 负采样偏差"',
                  'python3 tools/recsys_agent.py search "two-tower retrieval"', '```', '',
                  'The .recsys-agent/ index is ignored local state. Search discovers relevant PDF pages; read those pages before making precise book claims. No extracted PDF text is published.'])
    return '\n'.join(lines)


def render_questions(english: bool = False, root: Path = ROOT) -> str:
    lang = 'en' if english else 'zh'
    prefix = '../../' if english else '../'
    citations = json.loads((root / ('_data/english_concept_links.json' if english else '_data/concept_links.json')).read_text())
    sections, entities = [], []
    for row in questions(root):
        text = row[lang]
        evidence = dict(citations[row['concept']])
        evidence['page'] = row.get('pdf_page', {}).get(lang, evidence['page'])
        pdf = prefix + quote(evidence['pdf'].lstrip('/'), safe='/') + '#page=' + str(evidence['page'])
        card = prefix + ('locales/en/' if english else '') + 'knowledge/concepts/' + row['concept'] + '.html'
        table = ''
        if text.get('rows'):
            table = '<h3>' + ('Selection trade-offs — extended guidance' if english else '选型取舍（扩展说明）') + '</h3><table><caption>' + escape(text['question']) + '</caption><thead><tr>' + ''.join('<th scope="col">' + escape(h) + '</th>' for h in text['columns']) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + escape(c) + '</td>' for c in cells) + '</tr>' for cells in text['rows']) + '</tbody></table>'
        related = []
        for ident in row.get('related', []):
            item = citations[ident]
            related.append('<a href="' + prefix + ('locales/en/' if english else '') + 'knowledge/concepts/' + ident + '.html">' + escape(ident) + '</a> · <a href="' + prefix + quote(item['pdf'].lstrip('/'), safe='/') + '#page=' + str(item['page']) + '">' + escape(Path(item['pdf']).name) + ' · PDF ' + str(item['page']) + '</a>')
        extra = '<p>' + ' · '.join(related) + '</p>' if related else ''
        checks = ''.join('<li>' + escape(c) + '</li>' for c in text['checks'])
        sections.append(f'<article id="{row["id"]}"><h2>{escape(text["question"])}</h2><p>{escape(text["answer"])}</p><h3>{"Book evidence" if english else "本书依据"}</h3><p>{escape(text["basis"])} <a href="{pdf}">{escape(Path(evidence["pdf"]).name)} · {"PDF page" if english else "PDF 第"} {evidence["page"]}</a> · <a href="{card}">{"Concept guide" if english else "概念卡与完整出处"}</a></p>{extra}{table}<h3>{"Engineering checks — extended guidance" if english else "工程检查（扩展说明）"}</h3><ul>{checks}</ul></article>')
        entities.append({'@type': 'Question', 'name': text['question'], 'url': absolute('knowledge-map/en/questions.html' if english else 'knowledge-map/questions.html') + '#' + row['id'],
                         'acceptedAnswer': {'@type': 'Answer', 'text': text['answer']}})
    title = 'Engineering Questions and Cited Answers | Industrial Recommender Systems' if english else '推荐系统工程常见问题与选型取舍｜已发布 PDF 出处及概念导航'
    description = 'Explore retrieval bias, ANN, freshness, fallback, cascade alignment and watch-time modeling, with cited PDF pages and separate engineering guidance.' if english else '围绕双塔负采样、ANN 选型、实时特征、降级兜底、ECMM 与 COPR 对比及 MSE/WLR 时长建模，提供答案前置的精炼问题导航、取舍对比与工程检查。每个问题关联已发布 PDF 页码与概念卡，并明确区分本书依据和扩展说明，便于核查技术论断。'
    path = 'knowledge-map/en/questions.html' if english else 'knowledge-map/questions.html'
    counterpart = '../questions.html' if english else './en/questions.html'
    assets = '../' if english else './'
    content = f'''<!doctype html><html lang="{'en' if english else 'zh-CN'}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(page_title(title))}</title><meta name="description" content="{escape(description_snippet(description), quote=True)}"><link rel="canonical" href="{absolute(path)}">
<link rel="stylesheet" href="{assets}style.css"><link rel="stylesheet" href="{assets}document.css"><script src="{assets}site-links.js?v=routes-3" defer></script></head><body>
<header class="site-header"><a class="brand" href="./catalog.html">RECSYS</a><nav aria-label="Navigation"><a href="./catalog.html">{'Concept index' if english else '概念索引'}</a><a href="./reader.html">{'Read PDFs' if english else '阅读 PDF'}</a><a href="{counterpart}" lang="{'zh-CN' if english else 'en'}">{'简体中文' if english else 'English'}</a></nav></header>
<main id="main" class="document"><h1>{'Engineering questions and cited answers' if english else '工程问题与出处导航'}</h1><p>{'Independently written, selective navigation. Released PDFs are authoritative; engineering checks and comparison tables are extended guidance. English PDFs are translation previews with independent pagination.' if english else '以下是独立撰写的精选问题导航。已发布 PDF 是正文权威；工程检查与对比表属于扩展说明，须结合业务验证。这里不覆盖整章，也不替代原书。'}</p>
<nav aria-label="Questions"><ul>{''.join('<li><a href="#' + r['id'] + '">' + escape(r[lang]['question']) + '</a></li>' for r in questions(root))}</ul></nav>{''.join(sections)}</main></body></html>'''
    value = {'alternates': {'zh': absolute('knowledge-map/questions.html'), 'en': absolute('knowledge-map/en/questions.html')},
             'jsonld': {'@context': 'https://schema.org', '@type': 'FAQPage', 'inLanguage': 'en' if english else 'zh-Hans', 'mainEntity': entities}}
    return content.replace('</head>', head(value) + '\n</head>')


def main(root: Path = ROOT) -> None:
    for english in (False, True):
        path = root / ('knowledge-map/en/questions.html' if english else 'knowledge-map/questions.html')
        path.write_text(render_questions(english, root))
    rows = metadata(root)
    for name, values in partition(rows).items():
        # One route per line keeps native objects inspectable without verbose repetition.
        entries = [json.dumps(path, ensure_ascii=False) + ': ' + json.dumps(row, ensure_ascii=False, separators=(',', ':'))
                   for path, row in values.items()]
        (root / '_data' / (name + '.json')).write_text('{\n  ' + ',\n  '.join(entries) + '\n}\n')
    (root / '_data/geo.json').unlink(missing_ok=True)
    for path in rows:
        target = root / path
        if path.endswith('.html') and target.is_file() and not path.startswith('locales/') and not path.endswith('questions.html'):
            source = target.read_text()
            source = re.sub(re.escape(START) + r'.*?' + re.escape(END) + r'\n?', '', source, flags=re.S)
            source = re.sub(r'\s*<link\b[^>]*hreflang=[^>]*>', '', source)
            target.write_text(source.replace('</head>', head(rows[path]) + '\n</head>', 1))
    full = root / 'llms-full.txt'
    source = discovery_navigation(root)
    start, end = '<!-- GEO questions -->', '<!-- /GEO questions -->'
    source = re.sub(re.escape(start) + r'.*?' + re.escape(end) + r'\n?', '', source, flags=re.S).rstrip()
    lines = [start, '## Selective bilingual engineering question navigation',
             'Independently written answers and extended checks; cite the released PDF page linked by each guide.']
    for row in questions(root):
        for lang, path in [('zh', 'knowledge-map/questions.html'), ('en', 'knowledge-map/en/questions.html')]:
            lines.append('- [' + row[lang]['question'] + '](' + absolute(path) + '#' + row['id'] + ')')
    lines.extend(['', '## Selected concept citation anchors / 精选概念引用锚点',
                  'Each concept page is canonical for its language. Cite the linked chapter PDF page for book claims; English previews use independent pagination.'])
    selected = sorted({ident for question in questions(root) for ident in [question['concept'], *question.get('related', [])]})
    english_lines = []
    for ident in selected:
        for lang, prefix in [('zh', 'knowledge/concepts/'), ('en', 'locales/en/knowledge/concepts/')]:
            row = rows[prefix + ident + '.md']
            title = row['jsonld']['@graph'][0]['name']
            link = '- [' + title + '](' + row['canonical'] + ') · [' + ('English preview PDF' if lang == 'en' else '中文 PDF') + '](' + row['citation']['url'] + ')'
            lines.append(link)
            if lang == 'en':
                english_lines.append(link)
    lines.append(end)
    full.write_text(source + '\n\n' + '\n'.join(lines) + '\n')
    concise = root / 'llms.txt'
    source = concise.read_text()
    start, end = '<!-- GEO English concepts -->', '<!-- /GEO English concepts -->'
    source = re.sub(re.escape(start) + r'.*?' + re.escape(end) + r'\n?', '', source, flags=re.S).rstrip()
    concise.write_text(source + '\n\n' + start + '\n## Selected English concepts with PDF evidence\n'
                       + '\n'.join(english_lines) + '\n' + end + '\n')
    print(f'GEO: {len(questions(root))} bilingual questions; {len(rows)} page metadata entries')


if __name__ == '__main__':
    main()
