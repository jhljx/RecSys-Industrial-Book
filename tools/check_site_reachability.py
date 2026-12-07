#!/usr/bin/env python3
"""Check reader-page reachability through clickable links, including JS directories.

Canonical/hreflang metadata, sitemap and llms listings are not navigation edges.
Machine instructions, skills and build fixtures are outside the reader-page scope.
"""
from collections import deque
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urljoin, urlsplit

from check_public_boundary import tracked_files

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://jhljx.github.io/RecSys-Industrial-Book/'
DIRECTORIES = {'docs', 'knowledge', 'learning-paths', 'cases', 'templates', 'locales', 'evals'}
ROOT_DOCUMENTS = {'README.md', 'README.en.md', 'CONTRIBUTING.md', 'CHANGELOG.md'}


def reader_pages(root: Path) -> dict[str, Path]:
    pages = {}
    for path in set(tracked_files(root)):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        name = relative.as_posix()
        if (path.suffix == '.html' and (relative.parts[0] == 'knowledge-map' or name == 'index.html')
                or path.suffix == '.md' and (relative.parts[0] in DIRECTORIES
                    or name in ROOT_DOCUMENTS or '/code/' in name and path.name == 'README.md')):
            pages[name] = path
    return pages


def route(path: str) -> str:
    if path == 'README.md':
        return 'README.html'
    if path.endswith('/README.md'):
        return path.removesuffix('README.md')
    if path == 'index.html' or path.endswith('/index.html'):
        return path.removesuffix('index.html')
    return path.removesuffix('.md') + '.html' if path.endswith('.md') else path


class NavigationLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.scripts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'a' and attrs.get('href'):
            self.links.append(attrs['href'])
        if tag == 'script' and attrs.get('src'):
            self.scripts.append(attrs['src'].split('?', 1)[0])


def assignment(path: Path, variable: str):
    return json.loads(path.read_text().split('window.' + variable + ' = ', 1)[1].strip().removesuffix(';'))


def graph(root: Path, pages: dict[str, Path], local: bool = False) -> dict[str, set[str]]:
    routes = {route(name): name for name in pages}
    edges = {name: set() for name in pages}

    def destination(source, href):
        origin = (root / source).as_uri() if local else BASE + route(source)
        url = urlsplit(urljoin(origin, href))
        if local and url.scheme == 'file':
            try:
                path = Path(unquote(url.path)).relative_to(root).as_posix()
                if url.path.endswith('/') and path != '.':
                    path += '/'
            except ValueError:
                return None
        elif url.scheme in {'http', 'https'} and url.netloc == 'jhljx.github.io' and url.path.startswith('/RecSys-Industrial-Book/'):
            path = unquote(url.path.removeprefix('/RecSys-Industrial-Book/'))
        else:
            return None
        return routes.get(route(path))

    language_path = root / 'knowledge-map/language-data.js'
    languages = assignment(language_path, 'LANGUAGE_ROUTES') if language_path.is_file() else {}
    language_edges = {name: set() for name in pages}
    for pair in languages.values():
        zh = destination('index.html', BASE + pair['zh'])
        en = destination('index.html', BASE + pair['en'])
        if zh and en:
            language_edges[zh].add(en)
            if '?' not in pair['en']:
                language_edges[en].add(zh)
    for name, path in pages.items():
        text = path.read_text()
        if path.suffix == '.md':
            # Code examples are not rendered links. Parse actual Markdown + HTML.
            text = re.sub(r'^(`{3,}|~{3,}).*?^\1[^\n]*$', '', text, flags=re.M | re.S)
            text = re.sub(r'`[^`\n]+`', '', text)
            text = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', text)
        parser = NavigationLinks()
        parser.feed(text)
        links = list(parser.links)
        if path.suffix == '.md':
            links += re.findall(r'(?<!!)\]\(\s*(<[^>]+>|[^)\s]+)(?:\s+[^)]*)?\)', text)
            # The shared Jekyll document shell has links to both reader entries.
            links += [BASE + 'knowledge-map/', BASE + 'knowledge-map/en/index.html']
        for link in links:
            target = destination(name, link.strip('<>'))
            if target:
                edges[name].add(target)
        # code.js creates a real anchor for every code-data row.
        if name in {'knowledge-map/code.html', 'knowledge-map/en/code.html'} and any(s.endswith('/code.js') or s == 'code.js' for s in parser.scripts):
            data_path = path.with_name('code-data.js')
            for row in assignment(data_path, 'CHAPTER_CODE'):
                target = destination(name, row['url'])
                if target:
                    edges[name].add(target)
        # language.js adds switches only for the current registered source page.
        if path.suffix == '.md' or any(s.endswith('/language.js') or s == 'language.js' for s in parser.scripts):
            edges[name].update(language_edges[name])
    return edges


def unreachable(edges: dict[str, set[str]], entries=('index.html',)) -> list[str]:
    seen = set()
    queue = deque(entries)
    while queue:
        name = queue.popleft()
        if name in seen or name not in edges:
            continue
        seen.add(name)
        queue.extend(edges[name] - seen)
    return sorted(set(edges) - seen)


def main():
    pages = reader_pages(ROOT)
    failures = []
    for local in (False, True):
        missing = unreachable(graph(ROOT, pages, local))
        failures += [('file' if local else 'Pages') + ': ' + name for name in missing]
    if failures:
        raise SystemExit('Unreachable reader pages:\n' + '\n'.join(failures))
    print(f'Site navigation passed: {len(pages)} reader pages reachable from root in Pages and file modes (including code-directory and language-switch JS links)')


if __name__ == '__main__':
    main()
