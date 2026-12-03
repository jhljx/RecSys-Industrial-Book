"""Exercise the English reader and language switch in actual Chrome."""
from pathlib import Path
import shutil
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
  const missing = window.ENGLISH_EDITIONS.find(row => !row.pdf);
  const n = missing ? missing.number : 4;
  location.hash = `ch${n}&page=2`; await pause();
  check('explicit PDF language', document.querySelector('#reader-status').textContent.includes(missing ? 'original Chinese PDF' : 'English translation preview'));
  check('page number updated', document.querySelector('#page-number').value === '2');
  check('switch retains chapter and resets page', document.querySelector('[data-language-switch]').href.endsWith(`reader.html#ch${n}&page=1`));
  document.querySelector('#page-number').value = '3'; document.querySelector('#page-form').requestSubmit(); await pause();
  check('page form navigates', location.hash === `#ch${n}&page=3`);
  const output = document.createElement('output'); output.id = 'browser-test-result';
  output.textContent = JSON.stringify(checks); document.body.append(output);
});</script>'''


class LanguageBrowserTests(unittest.TestCase):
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
