"""Semantic, citation, bilingual and generation contracts for public GEO pages."""
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
import unittest
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import build_geo as geo
import build_search_pages


class Head(HTMLParser):
    def __init__(self):
        super().__init__()
        self.alternates = {}
        self.graphs = []
        self.script = False
    def handle_starttag(self, tag, attrs):
        row = dict(attrs)
        if tag == 'link' and row.get('hreflang'):
            self.alternates[row['hreflang']] = row['href']
        if tag == 'script' and row.get('type') == 'application/ld+json':
            self.script = True
    def handle_data(self, data):
        if self.script:
            self.graphs.append(json.loads(data))
    def handle_endtag(self, tag):
        if tag == 'script':
            self.script = False


class GeoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = geo.metadata()

    def test_generated_metadata_is_current_and_terms_have_real_sources(self):
        self.assertFalse((ROOT / '_data/geo.json').exists())
        for name, expected in geo.partition(self.rows).items():
            self.assertEqual(expected, json.loads((ROOT / '_data' / (name + '.json')).read_text()))
        for language, prefix in [('zh', 'knowledge/concepts/'), ('en', 'locales/en/knowledge/concepts/')]:
            cards = {p: v for p, v in self.rows.items() if p.startswith(prefix) and p.endswith('.md')}
            self.assertEqual({p.relative_to(ROOT).as_posix() for p in (ROOT / prefix).glob("*.md")}, set(cards))
            for source, row in cards.items():
                graph = row['jsonld']['@graph']
                term, article = graph
                self.assertEqual('DefinedTerm', term['@type'])
                self.assertEqual('TechArticle', article['@type'])
                self.assertTrue(term['alternateName'])
                citation = urlsplit(article['citation'])
                self.assertTrue((ROOT / unquote(citation.path.removeprefix('/RecSys-Industrial-Book/'))).is_file(), source)
                self.assertRegex(citation.fragment, r'^page=\d+$')
                if language == 'en':
                    self.assertIn('/editions/en/', article['citation'])

    def test_reciprocal_alternates_match_html_sitemap_and_document_metadata(self):
        for path, pair in geo.pairs().items():
            if path.endswith('.md'):
                self.assertEqual(pair, self.rows[path]['alternates'])
            if path.endswith('.html') and (ROOT / path).is_file():
                source = (ROOT / path).read_text()
                if source.startswith('---\n'):
                    self.assertIn('source_path: README.md', source)
                    self.assertEqual(pair, self.rows['README.md']['alternates'])
                    continue  # The shared Jekyll layout emits these alternates.
                parsed = Head(); parsed.feed(source)
                self.assertEqual({'zh-Hans': pair['zh'], 'en': pair['en'], 'x-default': pair['zh']}, parsed.alternates, path)
        xml = ET.fromstring(build_search_pages.sitemap())
        ns = {'s': 'http://www.sitemaps.org/schemas/sitemap/0.9', 'x': 'http://www.w3.org/1999/xhtml'}
        for entry in xml.findall('s:url', ns):
            location = entry.find('s:loc', ns).text
            path = unquote(location.removeprefix(geo.BASE))
            if path in geo.pairs():
                self.assertEqual(3, len(entry.findall('x:link', ns)), location)

    def test_question_schema_matches_visible_answers_and_bilingual_generation(self):
        for english in (False, True):
            source = geo.render_questions(english)
            path = ROOT / ('knowledge-map/en/questions.html' if english else 'knowledge-map/questions.html')
            self.assertEqual(source, path.read_text())
            parsed = Head(); parsed.feed(source)
            self.assertEqual(1, len(parsed.graphs))
            faq = parsed.graphs[0]
            self.assertEqual('FAQPage', faq['@type'])
            self.assertEqual(len(geo.questions()), len(faq['mainEntity']))
            for row in faq['mainEntity']:
                from html import escape
                self.assertIn('<h2>' + escape(row['name']) + '</h2>', source)
                self.assertIn('<p>' + escape(row['acceptedAnswer']['text']) + '</p>', source)
            self.assertIn('#page=47' if english else '#page=59', source)
            self.assertIn('#page=11' if english else '#page=14', source)
            self.assertIn('<table>', source)
            self.assertIn('site-links.js', source)
            self.assertNotIn('window.KNOWLEDGE_MAP', source)

    def test_book_preview_and_released_chapters_are_not_fabricated(self):
        graph = self.rows['knowledge-map/en/catalog.html']['jsonld']['@graph']
        book = graph[0]
        self.assertEqual('Book', book['@type'])
        self.assertIn('preview', book['description'])
        self.assertEqual(geo.BASE + '#book-zh-Hans', book['translationOfWork']['@id'])
        self.assertNotIn('datePublished', book)
        self.assertNotIn('dateModified', book)
        self.assertNotIn('isbn', book)
        term_set = next(row for row in graph if row['@type'] == 'DefinedTermSet')
        expected = {row['jsonld']['@graph'][0]['@id'] for path, row in self.rows.items()
                    if path.startswith('locales/en/knowledge/concepts/') and path.endswith('.md')}
        self.assertEqual(expected, {term['@id'] for term in term_set['hasDefinedTerm']})
        self.assertEqual(len(book['hasPart']), graph[1]['numberOfItems'])

    def test_native_graph_canonical_and_citation_agree_with_reader_metadata(self):
        for prefix, filename in [('knowledge/concepts/', 'concept_links.json'),
                                 ('locales/en/knowledge/concepts/', 'english_concept_links.json')]:
            links = json.loads((ROOT / '_data' / filename).read_text())
            for path, row in self.rows.items():
                if not path.startswith(prefix) or not path.endswith('.md'):
                    continue
                ident = Path(path).stem
                term, article = row['jsonld']['@graph']
                self.assertEqual(geo.absolute(path), row['canonical'])
                self.assertEqual(row['canonical'], article['url'])
                self.assertEqual(row['canonical'] + '#term', term['@id'])
                self.assertEqual(geo.absolute(links[ident]['pdf']) + '#page=' + str(links[ident]['page']), row['citation']['url'])
                self.assertEqual(row['citation']['url'], article['citation'])
                self.assertEqual('RecSys-Industrial-Book contributors', article['author']['name'])
                self.assertNotIn('dateModified', article)

    def test_course_entities_describe_visible_units_and_translation_links(self):
        graph = self.rows['knowledge-map/en/courses.html']['jsonld']['@graph']
        self.assertEqual(2, len(graph))
        page = (ROOT / 'knowledge-map/en/courses.html').read_text()
        for course in graph:
            self.assertEqual('Course', course['@type'])
            self.assertEqual('P12W', course['timeRequired'])
            self.assertEqual(12, len(course['hasPart']))
            self.assertIn('id="' + course['url'].split('#')[1] + '"', page)
            self.assertEqual(course['translationOfWork']['@id'], self.rows[course['translationOfWork']['@id'].removeprefix(geo.BASE).replace('.html', '.md')]['jsonld']['@graph'][0]['@id'])
            for unit in course['hasPart']:
                self.assertIn('id="' + unit['url'].split('#')[1] + '"', page)
                from html import escape
                self.assertIn(escape(unit['name']), page)

    def test_llms_selected_english_links_use_canonical_cards_and_pdf_pages(self):
        concise = (ROOT / 'llms.txt').read_text()
        full = (ROOT / 'llms-full.txt').read_text()
        selected = {ident for question in geo.questions() for ident in [question['concept'], *question.get('related', [])]}
        for ident in selected:
            for prefix in ['knowledge/concepts/', 'locales/en/knowledge/concepts/']:
                row = self.rows[prefix + ident + '.md']
                self.assertIn(row['canonical'], full)
                self.assertIn(row['citation']['url'], full)
                if prefix.startswith('locales/'):
                    self.assertIn(row['canonical'], concise)
                    self.assertIn(row['citation']['url'], concise)

    def test_script_serialization_cannot_inject_html_and_annotation_is_idempotent(self):
        encoded = geo.json_script({'name': '</script><script>alert(1)</script>'})
        self.assertNotIn('<', encoded)
        self.assertEqual('</script><script>alert(1)</script>', json.loads(encoded)['name'])
        source = (ROOT / 'knowledge-map/catalog.html').read_text()
        self.assertEqual(source, geo.annotate(source, 'knowledge-map/catalog.html'))


if __name__ == '__main__':
    unittest.main()
