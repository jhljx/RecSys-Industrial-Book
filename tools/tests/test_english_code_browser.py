"""Exercise English code filtering, source reading and workflow navigation in Chrome."""
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
import test_browser_navigation as browser

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import build_english_code
import build_english_map
CATALOG = r'''<script>window.addEventListener('load', () => {
 const checks=[]; const check=(name,ok)=>checks.push({name,ok:!!ok});
 check('no horizontal page overflow', document.documentElement.scrollWidth <= innerWidth);
 check('same source coverage', document.querySelectorAll('.code-item').length === window.CHAPTER_CODE.length);
 check('English descriptions', !/[\u4e00-\u9fff]/.test(document.querySelector('#code-results').textContent));
 const search=document.querySelector('#code-search'); search.value='HNSW';search.dispatchEvent(new Event('input'));
 const chapter=document.querySelector('#code-chapter');chapter.value='18';chapter.dispatchEvent(new Event('change'));
 check('English filtering', document.querySelectorAll('.code-item').length === 1 && document.querySelector('.code-item strong').textContent === 'hnsw.py');
 check('English source destination', document.querySelector('.code-item').href.includes('/en/code/'));
 search.value='no-such-method-987654';search.dispatchEvent(new Event('input'));
 check('English empty state',document.querySelector('.empty').textContent.startsWith('No matching examples'));
 check('language switch retains catalog',document.querySelector('[data-language-switch]').href.endsWith('/knowledge-map/code.html'));
 const marker=document.createElement('output');marker.id='browser-test-result';marker.textContent=JSON.stringify(checks);document.body.append(marker);
});</script>'''
SOURCE = r'''<script>window.addEventListener('load', () => {
 const checks=[];const check=(name,ok)=>checks.push({name,ok:!!ok});
 check('no horizontal page overflow', document.documentElement.scrollWidth <= innerWidth);
 check('source and anchors', document.querySelectorAll('.source-line').length > 0 && document.querySelector('#L1'));
 check('English explanation', !/[\u4e00-\u9fff]/.test(document.querySelector('.code-intro').textContent));
 check('English copy control', document.querySelector('#copy-code').textContent === 'Copy source');
 check('English chapter PDF', [...document.querySelectorAll('.detail-links a')].some(a=>a.href.includes('/en/reader.html#ch')));
 check('matching Chinese page',document.querySelector('[data-language-switch]').href.includes('/knowledge-map/code/'));
 const marker=document.createElement('output');marker.id='browser-test-result';marker.textContent=JSON.stringify(checks);document.body.append(marker);
});</script>'''
AGENT = r'''<script>window.addEventListener('load', () => {
 const checks=[];const check=(name,ok)=>checks.push({name,ok:!!ok});
 check('no horizontal page overflow', document.documentElement.scrollWidth <= innerWidth);
 check('complete English workflows',document.querySelectorAll('.agent-grid article').length===4 && !/[\u4e00-\u9fff]/.test(document.querySelector('main').textContent));
 check('installation commands',document.querySelector('main').textContent.includes('tools/install_skills.py --client claude'));
 check('English code link',[...document.querySelectorAll('.agent-grid a')].some(a=>a.href.includes('/en/code.html')));
 check('matching Chinese Agent',document.querySelector('[data-language-switch]').href.endsWith('/knowledge-map/agent.html'));
 const marker=document.createElement('output');marker.id='browser-test-result';marker.textContent=JSON.stringify(checks);document.body.append(marker);
});</script>'''

CATALOG_INDEX = r'''<script>window.addEventListener('load', () => {
 const a=document.querySelector('[data-concept] a');
 const checks=[{name:'all English concepts',ok:document.querySelectorAll('[data-concept]').length===Object.keys(window.TEST_ENGLISH_CONCEPT_IDS).length},
 {name:'local Markdown and Pages HTML links',ok:a.href.endsWith(location.protocol==='file:'?'.md':'.html')},
 {name:'matching Chinese catalog',ok:document.querySelector('[data-language-switch]').href.endsWith('/knowledge-map/catalog.html')}];
 const o=document.createElement('output');o.id='browser-test-result';o.textContent=JSON.stringify(checks);document.body.append(o);
});</script>'''


class EnglishCodeBrowserTests(unittest.TestCase):
    @unittest.skipUnless(browser.CHROME, 'Chrome not installed')
    def test_english_code_and_agent_in_file_and_pages_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);shutil.copytree(ROOT/'knowledge-map',root/'knowledge-map')
            row=next(r for r in build_english_code.load_entries() if r['path'].endswith('/hnsw.py'))
            targets=[('code.html',CATALOG),('code/'+Path(row['url']).name,SOURCE),('agent.html',AGENT),('catalog.html',CATALOG_INDEX)]
            for name,probe in targets:
                page=root/'knowledge-map/en'/name
                concept_ids = {row['id']: True for row in build_english_map.dataset()['concepts']}
                import json
                bootstrap = '<script>window.TEST_ENGLISH_CONCEPT_IDS=' + json.dumps(concept_ids) + ';</script>'
                page.write_text(page.read_text().replace('</body>',bootstrap+probe+'</body>'))
            server=ThreadingHTTPServer(('127.0.0.1',0),partial(browser.PagesHandler,directory=str(root)))
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                for name,_ in targets:
                    page=root/'knowledge-map/en'/name
                    for url in (page.as_uri(),f'http://127.0.0.1:{server.server_port}{browser.PREFIX}knowledge-map/en/{name}'):
                        with self.subTest(url=url):browser.BrowserNavigationTest().run_browser(url)
            finally:server.shutdown();server.server_close();thread.join()
