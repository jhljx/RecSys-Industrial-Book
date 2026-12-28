"""Inspect the rendered bilingual paper trees after changing chapter selection."""
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
import test_browser_navigation as browser
import test_mobile_pdf_browser as wall_browser

ROOT = Path(__file__).resolve().parents[2]
PROBE = r'''<script>
window.addEventListener('load', async () => {
 const checks=[];
 const check=(name,ok,detail)=>checks.push({name,ok:!!ok,detail});
 const pause=()=>new Promise(resolve=>setTimeout(resolve,650));
 try {
  await pause();
  const data=window.KNOWLEDGE_MAP;
  for(const chapter of [22,23,24,25,30]) {
   const select=document.querySelector('#paper-chapter');
   select.value=String(chapter);select.dispatchEvent(new Event('change',{bubbles:true}));
   await pause();
   const nodes=[...document.querySelectorAll('#paper-map-view g.markmap-node')].map(g=>window.d3.select(g).datum());
   const groups=data.paperHierarchy[String(chapter)];
   const papers=data.papers.filter(p=>p.chapter===chapter);
   const leaves=nodes.filter(n=>n.payload?.paperId);
   const parents=nodes.filter(n=>n.payload?.conceptId);
   check(`ch${chapter} rendered every paper exactly once`,leaves.length===papers.length && new Set(leaves.map(n=>n.payload.paperId)).size===papers.length, {actual:leaves.length,expected:papers.length});
   check(`ch${chapter} only macro concept nodes`,parents.length===groups.length && parents.every(n=>groups.some(g=>g.concept===n.payload.conceptId)),{actual:parents.length,expected:groups.length});
   check(`ch${chapter} translated macro titles`,groups.every(g=>document.querySelector('#paper-map-view').textContent.includes(data.concepts.find(c=>c.id===g.concept).title)));
   if(chapter===23)check('GR and FlowTime use generative parent',groups.find(g=>g.concept==='generative-duration-estimation').papers.join(',')==='generative-regression-duration,flowtime');
   if(chapter===30)check('supporting concepts are absent from paper leaves',!nodes.some(n=>['ch30-mdp-decision-horizon','ch30-state-action-contract'].includes(n.payload?.conceptId)));
  }
 }catch(e){checks.push({name:e.stack||String(e),ok:false});}
 const marker=document.createElement('output');marker.id='browser-test-result';marker.textContent=JSON.stringify(checks);document.body.append(marker);
});</script>'''


class PaperTaxonomyBrowserTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  wall_browser.MobilePDFBrowserTest.setUpClass()
 @unittest.skipUnless(browser.CHROME, 'Chrome not installed')
 def test_repaired_taxonomies_render_in_both_languages(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder)
   shutil.copytree(ROOT/'knowledge-map',root/'knowledge-map')
   for name in ('locales','editions','knowledge','learning-paths'):
    (root/name).symlink_to(ROOT/name,target_is_directory=True)
   for name in ('index.html','en/map.html'):
    page=root/'knowledge-map'/name
    page.write_text(page.read_text().replace('</body>',PROBE+'</body>'))
   server=ThreadingHTTPServer(('127.0.0.1',0),partial(browser.PagesHandler,directory=str(root)))
   thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
   try:
    for name in ('index.html','en/map.html'):
     with self.subTest(language=name):
      # Use the existing real-clock CDP runner: virtual time retains d3 exit
      # nodes and cannot establish the visible tree after chapter changes.
      wall_browser.MobilePDFBrowserTest().run_browser(f'http://127.0.0.1:{server.server_port}{browser.PREFIX}knowledge-map/{name}', False)
   finally:server.shutdown();server.server_close();thread.join()
