"""Both language headers wrap within mobile viewports and share layout rules."""
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import json
import re
import tempfile
import threading
import unittest

import test_browser_navigation as browser

ROOT = Path(__file__).resolve().parents[2]
PROBE = r'''<script>
window.addEventListener('load', async () => {
 const checks=[];
 const check=(name,ok)=>checks.push({name,ok:!!ok});
 for (const width of [320,390,700,1280]) {
  const styles=[];
  for (const language of ['zh','en']) {
   const frame=document.createElement('iframe');
   frame.style.width=width+'px';frame.style.border='0';
   const loaded=new Promise(resolve=>frame.onload=resolve);
   frame.srcdoc=window.HEADER_FIXTURES[language];document.body.append(frame);await loaded;
   const doc=frame.contentDocument,win=frame.contentWindow;
   const header=doc.querySelector('.site-header'),nav=header.querySelector('nav');
   const links=[...nav.querySelectorAll('a')];
   const rects=links.map(a=>a.getBoundingClientRect());
   const name=language+' '+width;
   check(name+' all navigation links fit',rects.every(r=>r.left>=0 && r.right<=width));
   check(name+' navigation needs no horizontal scroll',nav.scrollWidth<=nav.clientWidth);
   check(name+' document fits',doc.documentElement.scrollWidth<=width);
   if(width<=700) {
    check(name+' navigation wraps',new Set(rects.map(r=>Math.round(r.top))).size>1);
    check(name+' brand precedes navigation',header.querySelector('.brand').getBoundingClientRect().bottom<=nav.getBoundingClientRect().top);
   }
   const hs=win.getComputedStyle(header),ns=win.getComputedStyle(nav);
   styles.push(JSON.stringify([hs.flexDirection,hs.padding,hs.gap,hs.alignItems,ns.flexWrap,ns.gap,win.getComputedStyle(links[0]).fontSize]));
   frame.remove();
  }
  check(width+' languages share header layout',styles[0]===styles[1]);
 }
 const marker=document.createElement('output');marker.id='browser-test-result';
 marker.textContent=JSON.stringify(checks);document.body.append(marker);
});</script>'''


class BilingualHeaderBrowserTest(unittest.TestCase):
    @unittest.skipUnless(browser.CHROME, 'Chrome not installed')
    def test_mobile_and_desktop_headers_in_file_and_pages_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stylesheet = (ROOT / 'knowledge-map/style.css').read_text()
            fixtures = {}
            for language, source in [('zh', 'index.html'), ('en', 'en/map.html')]:
                page = (ROOT / 'knowledge-map' / source).read_text()
                header = re.search(r'<header\b.*?</header>', page, re.S).group(0)
                fixtures[language] = (
                    f'<html lang="{language}"><head><meta name="viewport" content="width=device-width, initial-scale=1">'
                    f'<style>{stylesheet}</style></head><body>{header}</body></html>')
            page = root / 'probe.html'
            page.write_text('<html><body><script>window.HEADER_FIXTURES=' + json.dumps(fixtures)
                            + ';</script>' + PROBE + '</body></html>')
            server = ThreadingHTTPServer(('127.0.0.1', 0), partial(browser.PagesHandler, directory=str(root)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for url in [page.as_uri(), f'http://127.0.0.1:{server.server_port}{browser.PREFIX}probe.html']:
                    with self.subTest(url=url):
                        browser.BrowserNavigationTest().run_browser(url)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
