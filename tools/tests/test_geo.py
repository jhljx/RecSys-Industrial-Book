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
        self.assertEqual(self.rows, json.loads((ROOT / '_data/geo.json').read_text()))
        for language, prefix in [('zh', 'knowledge/concepts/'), ('en', 'locales/en/knowledge/concepts/')]:
            cards = {p: v for p, v in self.rows.items() if p.startswith(prefix) and p.endswith('.md')}
            self.assertEqual(223, len(cards))
            for source, row in cards.items():
                graph = json.loads(row['jsonld'])['@graph']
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
                parsed = Head(); parsed.feed((ROOT / path).read_text())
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
        graph = json.loads(self.rows['knowledge-map/en/catalog.html']['jsonld'])['@graph']
        book = graph[0]
        self.assertEqual('Book', book['@type'])
        self.assertIn('preview', book['description'])
        self.assertEqual(geo.BASE + '#book-zh-Hans', book['translationOfWork']['@id'])
        self.assertNotIn('datePublished', book)
        self.assertNotIn('dateModified', book)
        self.assertNotIn('isbn', book)
        terms = [row for row in graph if row['@type'] == 'DefinedTerm']
        self.assertEqual(223, len(terms))
        self.assertEqual(len(book['hasPart']), graph[1]['numberOfItems'])

    def test_script_serialization_cannot_inject_html_and_annotation_is_idempotent(self):
        encoded = geo.json_script({'name': '</script><script>alert(1)</script>'})
        self.assertNotIn('<', encoded)
        self.assertEqual('</script><script>alert(1)</script>', json.loads(encoded)['name'])
        source = (ROOT / 'knowledge-map/catalog.html').read_text()
        self.assertEqual(source, geo.annotate(source, 'knowledge-map/catalog.html'))


if __name__ == '__main__':
    unittest.main()
