"""Render real PDF pages with the self-hosted worker in mobile Chrome fixtures."""
from functools import partial
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from urllib.parse import urlsplit
from urllib.request import urlopen

from test_browser_navigation import CHROME, PREFIX, ROOT, SANDBOX_FLAGS, PagesHandler

try:
    from websocket import create_connection
except ImportError:
    create_connection = None


def sample_pdf():
    """Four distinguishable pages, with no PDF or browser test dependency."""
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>',
               b'<< /Type /Pages /Kids [3 0 R 5 0 R 7 0 R 9 0 R] /Count 4 >>']
    for index in range(4):
        content = f'{(index + 1) / 5} 0.3 0.7 rg 0 0 300 420 re f'.encode()
        objects.append(f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 420] /Resources << >> /Contents {4 + index * 2} 0 R >>'.encode())
        objects.append(b'<< /Length ' + str(len(content)).encode() + b' >>\nstream\n' + content + b'\nendstream')
    result = b'%PDF-1.4\n'
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(result))
        result += f'{number} 0 obj\n'.encode() + obj + b'\nendobj\n'
    xref = len(result)
    result += f'xref\n0 {len(offsets)}\n0000000000 65535 f \n'.encode()
    result += b''.join(f'{offset:010} 00000 n \n'.encode() for offset in offsets[1:])
    return result + f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()


MOBILE_PROBE = r"""<script>
window.addEventListener('DOMContentLoaded', async () => {
  const checks = [];
  const check = (name, ok) => { checks.push({name, ok: !!ok}); if (!ok) throw new Error(name); };
  const wait = async predicate => {
    for (let i=0; i<160; i++) { if (predicate()) return; await new Promise(r => setTimeout(r, 50)); }
    throw new Error('Timed out: ' + predicate);
  };
  const viewer = document.querySelector('#mobile-pdf');
  const canvas = number => viewer.querySelector(`[data-page="${number}"] canvas`);
  const painted = number => {
    const c = canvas(number); if (!c || !c.width) return false;
    const pixel = c.getContext('2d').getImageData(c.width/2, c.height/2, 1, 1).data;
    return pixel[3] === 255 && pixel[2] > 100 && pixel[1] < 150;
  };
  try {
    viewer.scrollIntoView();
    await wait(() => viewer.querySelectorAll('article').length === 4 && painted(1));
    check('mobile iframe replaced by all four PDF pages', document.querySelector('#pdf-frame').hidden);
    check('PDF area scrolls', viewer.scrollHeight > viewer.clientHeight && getComputedStyle(viewer).overflowY === 'auto');
    viewer.scrollTop = viewer.scrollHeight;
    await wait(() => painted(4));
    check('scroll reaches rendered final page', viewer.scrollTop > 0);
    document.querySelector('#page-number').value = '2';
    document.querySelector('#page-form').dispatchEvent(new Event('submit', {cancelable:true}));
    await wait(() => location.hash.endsWith('&page=2') && painted(2) && Math.abs(viewer.querySelector('[data-page="2"]').getBoundingClientRect().top - viewer.getBoundingClientRect().top) < 3);
    check('page form navigates inside PDF area', Math.abs(viewer.querySelector('[data-page="2"]').getBoundingClientRect().top - viewer.getBoundingClientRect().top) < 3);
    check('direct original PDF retained', document.querySelector('#direct-pdf').href.includes('#page=2&view=FitH'));
    const oldCanvas = canvas(2);
    location.hash = '#ch2&page=3';
    await wait(() => painted(3) && !oldCanvas.isConnected);
    check('chapter switch replaces old document and renders target page', document.querySelector('#chapter-list [aria-current]').dataset.chapter === '2');
    check('localized labels', document.documentElement.lang === 'en' ? !/[\u4e00-\u9fff]/.test(viewer.textContent) : viewer.textContent.includes('第 3 页'));
    await window.RECSYS_PDF_VIEWER.open('/RecSys-Industrial-Book/transient.pdf', 1);
    const retry = viewer.querySelector('button');
    check('failed load offers retry and direct fallback', !retry.hidden && !!document.querySelector('#direct-pdf').href);
    retry.click();
    await wait(() => painted(1) && retry.hidden);
    check('retry successfully renders PDF', viewer.querySelectorAll('article').length === 4);
  } catch(error) { checks.push({name:(error.stack || String(error)) + ' | ' + viewer.textContent + ' | canvases: ' + viewer.querySelectorAll('canvas').length, ok:false}); }
  const result = document.createElement('output'); result.id='browser-test-result';
  result.textContent=JSON.stringify(checks); document.body.append(result);
});
</script>"""

NATIVE_PROBE = r"""<script>
window.addEventListener('DOMContentLoaded', () => {
  const frame = document.querySelector('#pdf-frame');
  const result = document.createElement('output'); result.id='browser-test-result';
  result.textContent=JSON.stringify([{name:'native PDF fallback',ok:!frame.hidden && frame.src.includes('#page=1&view=FitH') && document.querySelector('#mobile-pdf').hidden}]);
  document.body.append(result);
});
</script>"""


class PDFHandler(PagesHandler):
    transient_requests = 0

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.endswith('.pdf'):
            if path.endswith('/transient.pdf'):
                type(self).transient_requests += 1
                if type(self).transient_requests % 2:
                    self.send_error(503)
                    return
            data = sample_pdf()
            self.send_response(200)
            self.send_header('Content-Type', 'application/pdf')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()


@unittest.skipUnless(CHROME, 'Chrome not installed; optional local PDF browser test')
class MobilePDFBrowserTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if create_connection is None:
            if os.environ.get('RECSYS_REQUIRE_BROWSER') == '1':
                raise AssertionError('CI PDF rendering tests require websocket-client')
            raise unittest.SkipTest('Install websocket-client for PDF rendering browser tests')

    def run_browser(self, url, mobile):
        # Real wall time is essential: Chrome's virtual-time clock can expire
        # before a PDF worker has initialized or painted its canvas.
        with tempfile.TemporaryDirectory() as profile:
            process = subprocess.Popen([
                CHROME, '--headless', *SANDBOX_FLAGS, '--remote-debugging-port=0',
                '--remote-debugging-address=127.0.0.1', f'--user-data-dir={profile}',
                '--no-first-run', 'about:blank',
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            connection = None
            try:
                port_file = Path(profile) / 'DevToolsActivePort'
                for _ in range(100):
                    if port_file.exists():
                        break
                    time.sleep(0.1)
                self.assertTrue(port_file.exists(), 'Chrome debugging endpoint did not start')
                port = port_file.read_text().splitlines()[0]
                with urlopen(f'http://127.0.0.1:{port}/json', timeout=5) as response:
                    targets = json.load(response)
                connection = create_connection(next(row['webSocketDebuggerUrl'] for row in targets
                                                    if row['type'] == 'page'), timeout=10, suppress_origin=True)
                request_id = 0

                def command(method, params):
                    nonlocal request_id
                    request_id += 1
                    connection.send(json.dumps({'id':request_id, 'method':method, 'params':params}))
                    while True:
                        response = json.loads(connection.recv())
                        if response.get('id') == request_id:
                            self.assertNotIn('error', response)
                            return response.get('result', {})

                command('Emulation.setDeviceMetricsOverride', {
                    'width':390, 'height':844, 'deviceScaleFactor':2, 'mobile':mobile})
                if mobile:
                    command('Emulation.setTouchEmulationEnabled', {'enabled':True})
                    command('Emulation.setUserAgentOverride', {'userAgent':'Mozilla/5.0 (iPhone)'})
                command('Page.navigate', {'url':url})
                checks = None
                for _ in range(200):
                    result = command('Runtime.evaluate', {
                        'expression':"document.querySelector('#browser-test-result')?.textContent",
                        'returnByValue':True})
                    value = result.get('result', {}).get('value')
                    if value:
                        checks = json.loads(value)
                        break
                    time.sleep(0.15)
                self.assertIsNotNone(checks, 'PDF probe did not finish in 30 seconds')
            finally:
                if connection:
                    connection.close()
                process.terminate()
                process.wait(timeout=10)
        self.assertTrue(checks and all(row['ok'] for row in checks), checks)

    def test_bilingual_mobile_scroll_jump_switch_and_retry(self):
        self.check_readers(MOBILE_PROBE, mobile=True)

    def test_desktop_and_local_file_keep_native_fallback(self):
        self.check_readers(NATIVE_PROBE, mobile=False, local=True)

    def check_readers(self, probe, mobile, local=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            website = root / 'knowledge-map'
            website.mkdir()
            (website / 'en').mkdir()
            for folder in (website, website / 'en'):
                source = ROOT / 'knowledge-map' / ('en' if folder.name == 'en' else '')
                for resource in source.iterdir():
                    if resource.name in ('reader.html', 'en'):
                        continue
                    (folder / resource.name).symlink_to(resource, target_is_directory=resource.is_dir())
                (folder / 'reader.html').write_text((source / 'reader.html').read_text().replace('</body>', probe + '</body>'))
            with ThreadingHTTPServer(('127.0.0.1', 0), partial(PDFHandler, directory=str(root))) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    for language in ('', 'en/'):
                        with self.subTest(language=language, mobile=mobile):
                            url = f'http://127.0.0.1:{server.server_port}{PREFIX}knowledge-map/{language}reader.html#ch1&page=1'
                            self.run_browser(url, mobile)
                            if local:
                                self.run_browser((website / language / 'reader.html').as_uri() + '#ch1&page=1', True)
                finally:
                    server.shutdown()
