#!/usr/bin/env python3
"""Reject accidental English-site links to Chinese documents or source PDFs.

Explicit language switches and downloadable source code are intentional.
Markdown source and Pages destinations resolve to repository artifacts.
"""
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
ENGLISH_PREFIXES = ('knowledge-map/en/', 'locales/en/', 'editions/en/')
ENGLISH_DOCUMENTS = {'README.en.md', 'README.en.html', 'docs/internationalization.md',
                     'docs/internationalization.html'}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'a' and 'href' in attrs:
            self.links.append((attrs['href'], attrs.get('lang')))


def audit(root: Path = ROOT) -> list:
    problems = []
    pages = [*root.glob('knowledge-map/en/**/*.html'), *root.glob('locales/en/**/*.md'),
             root / 'README.en.md', root / 'docs/internationalization.md']
    for page in pages:
        if not page.is_file():
            continue
        text = page.read_text()
        if page.suffix == '.html':
            parser = Links()
            parser.feed(text)
            links = parser.links
        else:
            links = [(url, 'zh-CN' if label in {'简体中文', '简体中文说明', '中文说明'} else None)
                     for label, url in re.findall(r'\[([^\]]+)\]\(([^)]+)\)', text)]
        for href, language in links:
            if language == 'zh-CN' or href.startswith(('#', 'mailto:')):
                continue
            url = urlsplit(href)
            if url.scheme:
                if url.netloc != 'jhljx.github.io':
                    continue
                target = root / unquote(url.path).removeprefix('/RecSys-Industrial-Book/')
            elif url.path.startswith('/'):
                target = root / unquote(url.path).lstrip('/')
            else:
                target = (page.parent / unquote(url.path)).resolve()
            relative = target.relative_to(root).as_posix() if target.is_relative_to(root) else str(target)
            if target.suffix == '.html' and not target.exists():
                target = target.with_suffix('.md')
            if target.is_dir():
                target = target / ('index.html' if (target / 'index.html').is_file() else 'README.md')
            if not target.is_file():
                problems.append((page.relative_to(root).as_posix(), href, 'missing'))
            elif (target.suffix in ('.html', '.md', '.pdf')
                  and not (relative.startswith(ENGLISH_PREFIXES) or relative in ENGLISH_DOCUMENTS)):
                problems.append((page.relative_to(root).as_posix(), href, 'Chinese destination'))
    return problems


if __name__ == '__main__':
    problems = audit()
    for row in problems:
        print(row)
    print(f'English link audit: {len(problems)} problems')
    raise SystemExit(bool(problems))
