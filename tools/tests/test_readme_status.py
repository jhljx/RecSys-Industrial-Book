"""Verify both project overviews against public release metadata and PDFs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import build_readme_status as status


class ReadmeStatusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = status.build(ROOT)
        cls.editions = json.loads((ROOT / 'editions/manifest.json').read_text())['chapters']
        cls.texts = {name: (ROOT / name).read_text() for name in ('README.md', 'README.en.md')}

    def test_all_published_chapters_have_both_readers_and_accurate_status(self):
        cn = self.texts['README.md']
        table = cn.split('## 📚 已发布章节 PDF 阅读入口', 1)[1].split('<!-- released-status:start -->', 1)[0]
        self.assertEqual({row['number'] for row in self.data['chapters']},
                         {int(n) for n in re.findall(r'^\| \*\*第 (\d+) 章', table, re.M)})
        for edition in self.editions:
            n = edition['number']
            row = re.search(rf'^\| \*\*第 {n} 章[^\n]+', table, re.M)[0]
            self.assertIn(f'[中文](knowledge-map/reader.html#ch{n}&page=1)', row)
            if edition['pdf']:
                self.assertIn(f'[English](knowledge-map/en/reader.html#ch{n}&page=1)', row)
        for name, text in self.texts.items():
            progress = text.split('## Current writing progress' if name.endswith('en.md') else '## ✍️ 当前写作进度', 1)[1].split('\n## ', 1)[0]
            pattern = r'^\| \*\*(\d+)(?:–(\d+))?\*\* \|[^\n]+' if name.endswith('en.md') else r'^\| \*\*第 (\d+)(?: ~ (\d+))? 章\*\* \|[^\n]+'
            listed = []
            for match in re.finditer(pattern, progress, re.M):
                numbers = range(int(match[1]), int(match[2] or match[1]) + 1)
                listed.extend(numbers)
                for n in numbers:
                    published = n in {row['number'] for row in self.data['chapters']}
                    self.assertIn(('**Published**' if published else '**Not released**') if name.endswith('en.md') else ('**已发布**' if published else '**未发布**'), match[0])
            self.assertEqual(list(range(1, 39)), listed, name)

    def test_statistics_match_the_complete_public_graph(self):
        n, cards, edges, papers = (len(self.data[key]) for key in ('chapters', 'concepts', 'edges', 'papers'))
        self.assertIn(f'知识地图连接 **{n} 章、{cards} 张概念卡、{edges} 条前置依赖**，并整理 **{papers} 个代表论文方法**', self.texts['README.md'])
        en = self.texts['README.en.md']
        self.assertIn(f'The companion map connects {n} chapters, {cards} concept cards, {edges} prerequisite edges and {papers} paper methods', en)
        self.assertIn(f'with {cards} concept cards, {edges} prerequisite edges and a separate map of {papers} paper methods', en)
        self.assertIn('translation previews', en)

    def test_english_example_count_matches_actual_public_sources(self):
        count = len(status.catalog(ROOT))
        self.assertIn(f'English explanations accompany {count} public source examples',
                      self.texts['README.en.md'])

    def test_markdown_tables_lists_and_local_links(self):
        numbers = []
        for name, text in self.texts.items():
            self.assertEqual(0, text.count('```') % 2, name)
            for tag in ('details', 'div'):
                self.assertEqual(len(re.findall(rf'<{tag}\b', text)), text.count(f'</{tag}>'), (name, tag))
            for block in re.findall(r'(?m)^\|[^\n]+\|\n(?:\|[^\n]+\|\n)+', text):
                widths = {len(re.split(r'(?<!\\)\|', line)) for line in block.splitlines()}
                self.assertEqual(1, len(widths), (name, block[:80]))
            numbered = re.findall(r'(?m)^( *)(?:- )?(\d+\.\d+(?:\.\d+)*) +[^\n]+', text)
            for indent, number in numbered:
                self.assertRegex(text, rf'(?m)^' + ' ' * (4 * number.count('.')) + r'- ' + re.escape(number) + r' ', (name, number))
                if number.count('.') > 1:
                    self.assertTrue(any(n == number.rsplit('.', 1)[0] for _, n in numbered), (name, number))
            ids = [n for _, n in numbered]
            self.assertFalse([n for n, count in Counter(ids).items() if count > 1], name)
            numbers.append(ids)
            targets = re.findall(r'\]\(([^\s)]+)\)|(?:href|src)="([^"]+)"', text)
            for choices in targets:
                target = next(x for x in choices if x)
                url = urlsplit(target)
                if target.startswith('https://jhljx.github.io/RecSys-Industrial-Book/'):
                    target = target.removeprefix('https://jhljx.github.io/RecSys-Industrial-Book/')
                    url = urlsplit(target)
                if url.scheme or url.netloc or not url.path:
                    continue
                self.assertTrue((ROOT / unquote(url.path)).exists(), (name, target))
        self.assertEqual(numbers[0], numbers[1])

    def test_published_outline_through_subsubsections_matches_each_pdf(self):
        # The README is a navigation outline; deeper numbered paragraph headings
        # remain in the PDF. Compare chapter/section/subsection/subsubsection IDs.
        def check(edition):
            n = edition['number']
            if n == 0:
                return
            for name, key in [('README.md', 'source_pdf'), ('README.en.md', 'pdf')]:
                if not edition[key]:
                    continue
                found = set()
                pattern = rf'^\s*({n}\.\d+(?:\.\d+){{0,2}})(?![\d.])\s+\S'
                for mode in ('-layout', '-raw'):
                    output = subprocess.run(['pdftotext', mode, str(ROOT / edition[key]), '-'], check=True, capture_output=True, text=True).stdout
                    found.update(re.findall(pattern, output, re.M))
                listed = re.findall(rf'^\s*- ({n}\.\d+(?:\.\d+){{0,2}})(?![\d.])\s+', self.texts[name], re.M)
                self.assertEqual(found, set(listed), (name, n))
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(check, self.editions))

    def test_generator_repairs_stale_entries_and_is_repeatable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('README.md', 'README.en.md', 'editions/manifest.json', 'locales/en/documents.json', 'locales/en/course-updates.json'):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT / name).read_bytes())
            (root / 'evals').mkdir()
            (root / 'evals/retrieval.jsonl').write_text('{}\n\n{}\n{}\n')
            (root / 'evals/README.md').write_text('当前含 97 条中英文高频查询。')
            cn = (root / 'README.md').read_text()
            cn = re.sub(r'^\| \*\*第 21 章\*\* \|[^\n]+', '| **第 21 章** | 尚未发布独立章节 PDF | 📋 **未发布** |', cn, flags=re.M)
            cn = cn.replace('- [**第 21 章 多目标与多场景建模**](knowledge-map/reader.html#ch21&page=1)', '- **第 21 章 多目标与多场景建模**')
            (root / 'README.md').write_text(cn)
            snapshot = status.render(ROOT)
            sources = status.catalog(ROOT)
            with patch.object(status, 'build', return_value=self.data), patch.object(status, 'render', return_value=snapshot), patch.object(status, 'catalog', return_value=sources), patch.object(status, 'pdf_page_count', return_value=1):
                status.update(root)
                first = [(root / name).read_bytes() for name in self.texts]
                self.assertIn('[English](knowledge-map/en/reader.html#ch21&page=1)', first[0].decode())
                self.assertIn('| **第 21 章** | 多目标与多场景建模 | ✅ **已发布** |', first[0].decode())
                self.assertIn('当前含 3 条中英文高频查询', (root / 'evals/README.md').read_text())
                status.update(root)
                self.assertEqual(first, [(root / name).read_bytes() for name in self.texts])


if __name__ == '__main__':
    unittest.main()
