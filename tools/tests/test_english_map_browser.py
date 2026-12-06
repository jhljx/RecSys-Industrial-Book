"""Real-browser English map and course navigation in local and Pages modes."""
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
import test_browser_navigation as browser

ROOT = Path(__file__).resolve().parents[2]
PROBE = r'''<script>
window.addEventListener('load', () => {
 const checks=[];const check=(name,ok)=>checks.push({name,ok:!!ok});
 try {
  check('English map initialized',document.querySelectorAll('#items .item').length>0);
  check('English translation coverage',document.querySelector('#translation-coverage').textContent.includes('English reading maps'));
  check('Two English courses',document.querySelectorAll('#course-tabs button').length===2);
  check('English unit cards',document.querySelectorAll('#course-list').length>0 && !/[\u4e00-\u9fff]/.test(document.querySelector('#course-list').textContent));
  check('English chapter guide',window.KNOWLEDGE_MAP.chapters.find(c=>c.number===5).map.includes('locales/en/'));
  check('English switch returns to Chinese map',document.querySelector('[data-language-switch]').href.includes('/knowledge-map/index.html'));
  check('English code navigation', [...document.querySelectorAll('.site-header nav a')].some(a => a.textContent === 'Code' && a.href.includes('/en/code.html')));
  check('English Agent navigation', [...document.querySelectorAll('.site-header nav a')].some(a => a.textContent === 'Local Agent' && a.href.includes('/en/agent.html')));
  check('English navigation fits without horizontal scrolling', document.querySelector('.site-header nav').scrollWidth <= document.querySelector('.site-header nav').clientWidth);
  check('Header fits viewport', document.documentElement.scrollWidth<=innerWidth);
  document.querySelector('[data-kind="concepts"]').click();
  [...document.querySelectorAll('#items .item')].find(a=>a.querySelector('small')?.textContent==='simclr-views').click();
  check('Concept opens cited English page', [...document.querySelectorAll('#detail a')].some(a=>a.href.includes('/en/reader.html#ch20&page=4')));
  document.querySelector('#graph-chapter').value='5';document.querySelector('#graph-chapter').dispatchEvent(new Event('change',{bubbles:true}));
  check('English dependencies',document.querySelectorAll('#graph-view .graph-node').length>0);
 }catch(e){checks.push({name:String(e),ok:false});}
 setTimeout(()=>{
  try {
   const simclr=[...document.querySelectorAll('g.markmap-node')].find(g=>window.d3.select(g).datum()?.payload?.paperId==='ch20-simclr-views');
   simclr.dispatchEvent(new MouseEvent('click',{bubbles:true}));
   check('Paper opens English PDF page', document.querySelector('#paper-detail a').href.includes('/en/reader.html#ch20&page=4'));
   check('Paper uses English citation', document.querySelector('#paper-detail .citation').textContent.includes('English preview') && document.querySelector('#paper-detail .citation').textContent.includes('4–5'));
  }catch(e){checks.push({name:String(e),ok:false});}
  const marker=document.createElement('output');marker.id='browser-test-result';marker.textContent=JSON.stringify(checks);document.body.append(marker);
 },700);
});</script>'''
COURSE_PROBE = r'''<script>
window.addEventListener('load', () => {
 const anchor=document.querySelector('[data-language-switch]');
 const checks=[{name:'course-specific Chinese route',ok:!!anchor && anchor.href.includes('/learning-paths/graduate.')},
 {name:'all translated units',ok:document.querySelectorAll('article.course-card').length===24},
 {name:'courses fit viewport',ok:document.documentElement.scrollWidth<=window.innerWidth},
 {name:'weeks in order',ok:[...document.querySelectorAll('.course-section')].every(section=>[...section.querySelectorAll('article .overline')].every((el,i)=>el.textContent.startsWith(`WEEK ${i+1} /`)))},
 {name:'English learning tasks',ok:!/[\u4e00-\u9fff]/.test(document.querySelector('main').textContent)}];
 const marker=document.createElement('output');marker.id='browser-test-result';marker.textContent=JSON.stringify(checks);document.body.append(marker);
});</script>'''

class EnglishMapBrowserTest(unittest.TestCase):
 @unittest.skipUnless(browser.CHROME,'Chrome not installed')
 def test_english_map_local_and_pages(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);shutil.copytree(ROOT/'knowledge-map',root/'knowledge-map')
   for name in ('locales','editions','knowledge','learning-paths'):
    (root/name).symlink_to(ROOT/name,target_is_directory=True)
   for name,probe in [('map.html',PROBE),('courses.html',COURSE_PROBE)]:
    page=root/'knowledge-map/en'/name;page.write_text(page.read_text().replace('</body>',probe+'</body>'))
   server=ThreadingHTTPServer(('127.0.0.1',0),partial(browser.PagesHandler,directory=str(root)))
   thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
   try:
    for name,fragment in [('map.html',''),('courses.html','#graduate')]:
     page=root/'knowledge-map/en'/name
     for url in [page.as_uri()+fragment,f'http://127.0.0.1:{server.server_port}{browser.PREFIX}knowledge-map/en/{name}{fragment}']:
      with self.subTest(url=url):browser.BrowserNavigationTest().run_browser(url)
   finally:server.shutdown();server.server_close();thread.join()
