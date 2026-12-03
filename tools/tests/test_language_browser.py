"""Exercise the English reader and language switch in actual Chrome."""
from pathlib import Path
import json
import re
import shutil
import subprocess
import tempfile
import unittest

import test_browser_navigation as browser

ROOT = Path(__file__).resolve().parents[2]

PROBE = '''<script>
window.addEventListener('load', async () => {
  const checks = [];
  const check = (name, ok) => checks.push({name, ok: !!ok});
  const pause = () => new Promise(resolve => setTimeout(resolve, 100));
  check('English chapter titles omit redundant suffix', [...document.querySelectorAll('#chapter-list a')].filter(a => window.ENGLISH_EDITIONS.find(row => String(row.number) === a.dataset.chapter)?.pdf).every(a => !a.textContent.endsWith(' — English')));
  check('English PDF selected', document.querySelector('#pdf-frame').src.includes('/editions/en/ch00.pdf'));
  check('English preview status', document.querySelector('#reader-status').textContent.includes('English translation preview'));
  check('first chapter has no previous', document.querySelector('#previous').getAttribute('aria-disabled') === 'true');
  check('next chapter control', document.querySelector('#next').getAttribute('href') === '#ch1&page=1');
  check('English reading map', document.querySelector('#chapter-map').href.includes('/locales/en/knowledge/chapters/ch00.'));
  const missing = window.ENGLISH_EDITIONS.find(row => !row.pdf);
  const n = missing ? missing.number : 4;
  location.hash = `ch${n}&page=2`; await pause();
  check('explicit PDF language', document.querySelector('#reader-status').textContent.includes(missing ? 'original Chinese PDF' : 'English translation preview'));
  check('page number updated', document.querySelector('#page-number').value === '2');
  check('switch retains chapter and resets page', document.querySelector('[data-language-switch]').href.endsWith(`reader.html#ch${n}&page=1`));
  document.querySelector('#page-number').value = '3'; document.querySelector('#page-form').requestSubmit(); await pause();
  check('page form navigates', location.hash === `#ch${n}&page=3`);
  document.querySelector('#next').click(); await pause();
  check('adjacent chapter resets page', location.hash.endsWith('&page=1') && document.querySelector('#page-number').value === '1');
  const output = document.createElement('output'); output.id = 'browser-test-result';
  output.textContent = JSON.stringify(checks); document.body.append(output);
});</script>'''


class LanguageBrowserTests(unittest.TestCase):
    @unittest.skipUnless(browser.CHROME, 'Chrome not installed')
    def test_readers_have_identical_desktop_and_mobile_geometry(self):
        probe = '''<script>window.addEventListener('load', () => {
          const result = {viewport: innerWidth, page: document.documentElement.scrollWidth};
          for (const selector of ['.reader-layout', '.sidebar', '.reading', '.pdf-area', '#pdf-frame']) {
            const rect = document.querySelector(selector).getBoundingClientRect();
            result[selector] = {x: rect.x, width: rect.width};
          }
          const output = document.createElement('output'); output.id = 'geometry-result';
          output.textContent = JSON.stringify(result); document.body.append(output);
        });</script>'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / 'knowledge-map', root / 'knowledge-map')
            for folder in ('editions', 'locales'):
                (root / folder).symlink_to(ROOT / folder, target_is_directory=True)
            pages = [root / 'knowledge-map/reader.html', root / 'knowledge-map/en/reader.html']
            for page in pages:
                page.write_text(page.read_text().replace('</body>', probe + '</body>'))
            for width in (1568, 390):
                results = []
                for page in pages:
                    run = subprocess.run([browser.CHROME, *browser.SANDBOX_FLAGS, '--headless=new',
                        '--disable-gpu', '--no-pdf-header-footer', '--allow-file-access-from-files',
                        f'--window-size={width},1000', '--virtual-time-budget=4000', '--dump-dom',
                        page.as_uri() + '#ch17&page=1'], capture_output=True, text=True, timeout=45)
                    self.assertEqual(run.returncode, 0, run.stderr[-1000:])
                    match = re.search(r'<output id="geometry-result">(.*?)</output>', run.stdout)
                    self.assertIsNotNone(match, run.stderr[-1000:])
                    result = json.loads(match[1])
                    self.assertLessEqual(result['page'], result['viewport'])
                    results.append(result)
                with self.subTest(width=width):
                    self.assertEqual(results[0], results[1])

    @unittest.skipUnless(browser.CHROME, 'Chrome not installed')
    def test_reader_language_and_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / 'knowledge-map', root / 'knowledge-map')
            for folder in ('editions', 'locales'):
                (root / folder).symlink_to(ROOT / folder, target_is_directory=True)
            page = root / 'knowledge-map/en/reader.html'
            page.write_text(page.read_text().replace('</body>', PROBE + '</body>'))
            browser.BrowserNavigationTest().run_browser(page.as_uri() + '#ch0&page=1')


if __name__ == '__main__':
    unittest.main()
