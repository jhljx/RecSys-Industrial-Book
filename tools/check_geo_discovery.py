"""Check public llms routes and anchors against the local published assets."""
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit

from build_geo import BASE, ROOT
from check_knowledge import pdf_page_count

REPOSITORY = 'https://github.com/jhljx/RecSys-Industrial-Book/blob/main/'


class Anchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        value = dict(attrs).get('id')
        if value:
            self.ids.add(value)


def validate(source: str, root: Path = ROOT) -> list[str]:
    failures = []
    page_counts = {}
    anchors = {}
    for url in re.findall(r'\]\(([^)\s]+)\)', source):
        if url.startswith(REPOSITORY):
            path = root / unquote(url.removeprefix(REPOSITORY))
        elif url.startswith(BASE):
            parsed = urlsplit(url)
            relative = unquote(parsed.path.removeprefix('/RecSys-Industrial-Book/'))
            path = root / relative
            if path.is_dir():
                path = path / 'index.html'
                if not path.is_file():
                    path = path.with_name('README.md')
            if not path.is_file() and path.suffix == '.html':
                path = path.with_suffix('.md')
        else:
            failures.append(f'URL is not an absolute project or repository route: {url}')
            continue
        if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
            failures.append(f'missing public destination: {url}')
            continue
        fragment = urlsplit(url).fragment
        if path.suffix == '.pdf':
            page = parse_qs(fragment).get('page', [])
            if len(page) != 1 or not page[0].isdigit():
                failures.append(f'PDF citation lacks a page: {url}')
                continue
            if path not in page_counts:
                page_counts[path] = pdf_page_count(path)
            if not 1 <= int(page[0]) <= page_counts[path]:
                failures.append(f'PDF page out of range: {url}')
        elif fragment and path.suffix == '.html':
            if path not in anchors:
                parser = Anchors(); parser.feed(path.read_text())
                anchors[path] = parser.ids
            if fragment not in anchors[path]:
                failures.append(f'missing HTML anchor: {url}')
    return failures


def main() -> None:
    failures = []
    for filename in ['llms.txt', 'llms-full.txt']:
        failures.extend(filename + ': ' + failure for failure in validate((ROOT / filename).read_text()))
    if failures:
        raise SystemExit('\n'.join(failures))
    print('GEO discovery links, chapter anchors and PDF page bounds passed')


if __name__ == '__main__':
    main()
