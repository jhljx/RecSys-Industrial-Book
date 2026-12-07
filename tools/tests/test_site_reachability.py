from pathlib import Path
import sys
import tempfile
import unittest
import json
import shutil
import threading
import re
from functools import partial
from http.server import ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import check_site_reachability as audit
import test_browser_navigation as browser


class SiteReachabilityTest(unittest.TestCase):
    def pages(self, root, contents):
        pages = {}
        for name, text in contents.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            pages[name] = path
        return pages

    def test_disconnected_cycle_is_not_reachable(self):
        edges = {'index.html': {'catalog.html'}, 'catalog.html': set(),
                 'a.html': {'b.html'}, 'b.html': {'a.html'}, 'orphan.html': set()}
        self.assertEqual(['a.html', 'b.html', 'orphan.html'], audit.unreachable(edges))
        edges['catalog.html'].add('a.html')
        self.assertEqual(['orphan.html'], audit.unreachable(edges))

    def test_metadata_and_code_examples_do_not_supply_navigation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pages = self.pages(root, {
                'index.html': '<a href="guide.html">guide</a><link rel="alternate" href="orphan.html">',
                'guide.md': '```html\n<a href="orphan.html">example</a>\n```\n![image](orphan.html)\n',
                'orphan.html': '<link rel="canonical" href="guide.html">'})
            self.assertEqual(['orphan.html'], audit.unreachable(audit.graph(root, pages)))

    def test_document_and_directory_routes_in_both_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pages = self.pages(root, {
                'index.html': '<a href="README.md">project</a>',
                'README.md': '[directory](knowledge/) [concept](knowledge/ann-index.html)',
                'knowledge/README.md': '[back](../README.html)',
                'knowledge/ann-index.md': '# ANN'})
            for local in (False, True):
                self.assertEqual([], audit.unreachable(audit.graph(root, pages, local)))
            self.assertEqual('knowledge/ann-index.html', audit.route('knowledge/ann-index.html'))

    def test_dynamic_code_and_translation_links_need_active_script(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pages = self.pages(root, {
                'index.html': '<a href="knowledge-map/code.html">code</a>',
                'knowledge-map/code.html': '<script src="./code.js?v=1"></script><script src="./language.js"></script>',
                'knowledge-map/code/example.html': 'example',
                'knowledge-map/en/untranslated.html': 'translation status'})
            (root / 'knowledge-map/code-data.js').write_text('window.CHAPTER_CODE = [{"url":"./code/example.html"}];')
            (root / 'knowledge-map/language-data.js').write_text('window.LANGUAGE_ROUTES = {"code":{"zh":"knowledge-map/code.html","en":"knowledge-map/en/untranslated.html?source=code"}};')
            for local in (False, True):
                self.assertEqual([], audit.unreachable(audit.graph(root, pages, local)))
            pages['knowledge-map/code.html'].write_text('No scripts')
            self.assertEqual(['knowledge-map/code/example.html', 'knowledge-map/en/untranslated.html'],
                             audit.unreachable(audit.graph(root, pages)))

    @unittest.skipUnless(browser.CHROME, 'Chrome not installed')
    def test_new_catalog_entries_resolve_in_real_browser(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'knowledge-map/en').mkdir(parents=True)
            shutil.copy2(ROOT / 'knowledge-map/site-links.js', root / 'knowledge-map/site-links.js')
            fixtures = [
                ('knowledge-map/catalog.html', 'section[aria-labelledby="project-guides"] a', [
                    'cases/', 'knowledge/chapter-code-testing.html', 'evals/',
                    'docs/local-preview.html', 'docs/discoverability.html', 'CHANGELOG.html']),
                ('knowledge-map/en/courses.html', '.section-heading a', [
                    'locales/en/learning-paths/new-engineer.html', 'locales/en/learning-paths/graduate.html'])]
            server = ThreadingHTTPServer(('127.0.0.1', 0), partial(browser.PagesHandler, directory=str(root)))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                for local in (False, True):
                    for name, selector, targets in fixtures:
                        suffixes = [target + 'README.md' if target.endswith('/') else target.replace('.html', '.md')
                                    for target in targets] if local else targets
                        for target in suffixes:
                            source = target if local else target + 'README.md' if target.endswith('/') else target.replace('.html', '.md')
                            self.assertTrue((ROOT / source).is_file(), source)
                        text = (ROOT / name).read_text()
                        text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.S)
                        script = '../site-links.js?v=routes-3' if '/en/' in name else './site-links.js?v=routes-3'
                        probe = '''<script src="SCRIPT"></script><script>
window.addEventListener('load',()=>{
const expected=EXPECTED; const links=[...document.querySelectorAll(SELECTOR)];
const checks=expected.map((path,i)=>({name:path,ok:!!links[i]?.href.endsWith('/'+path),detail:links[i]?.href || 'missing anchor'}));
const out=document.createElement('output');out.id='browser-test-result';
out.textContent=JSON.stringify(checks);document.body.append(out);
});</script>'''.replace('SCRIPT', script).replace('EXPECTED', json.dumps(suffixes)).replace('SELECTOR', json.dumps(selector))
                        page = root / name
                        page.write_text(text.replace('</body>', probe + '</body>'))
                        url = page.as_uri() if local else f'http://127.0.0.1:{server.server_port}' + browser.PREFIX + name
                        browser.BrowserNavigationTest().run_browser(url)
            finally:
                server.shutdown()
                server.server_close()

    def test_public_reader_pages_are_reachable(self):
        pages = audit.reader_pages(ROOT)
        self.assertIn('docs/discoverability.md', pages)
        self.assertIn('locales/en/learning-paths/graduate.md', pages)
        for local in (False, True):
            self.assertEqual([], audit.unreachable(audit.graph(ROOT, pages, local)))


if __name__ == '__main__':
    unittest.main()
