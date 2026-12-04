"""English PDF coordinates from curated cards and reviewed paper section pointers."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def concept_evidence(text: str, editions: dict) -> dict:
    # Only consume the English evidence, never the original edition's numbers.
    source = text
    match = re.search(r'`ch(\d+)\.pdf`, PDF pages? (\d+)(?:[–—-](\d+))?', source)
    if match:
        chapter, first, last = match.groups()
    else:
        match = re.search(r'English preface preview, PDF pages (\d+)[–—-](\d+)', source)
        if not match:
            raise ValueError('English concept lacks explicit English PDF coordinates')
        chapter, first, last = '0', *match.groups()
    chapter, first, last = int(chapter), int(first), int(last or first)
    edition = editions[chapter]
    if not edition['pdf'] or not 1 <= first <= last <= edition['pagination']['pdf_pages']:
        raise ValueError(f'Invalid English concept PDF pages: ch{chapter}: {first}–{last}')
    return {'chapter': chapter, 'pdf': edition['pdf'], 'pages': [first, last]}


def paper_evidence(papers: list, editions: dict, root: Path = ROOT) -> dict:
    metadata = json.loads((root / 'locales/en/paper-pages.json').read_text())
    pointers = {p['id']: p for p in metadata['papers']}
    if metadata['version'] != 1 or len(pointers) != len(metadata['papers']) or set(pointers) != {p['id'] for p in papers}:
        raise ValueError('English paper coordinates must cover every paper exactly once')
    for number, row in metadata['chapters'].items():
        edition = editions[int(number)]
        actual = hashlib.sha256((root / edition['pdf']).read_bytes()).hexdigest()
        if actual != row['pdf_sha256'] or edition['source_sha256'] != row['source_pdf_sha256']:
            raise ValueError(f'Stale English paper coordinates: chapter {number}')
    for paper in papers:
        row = pointers[paper['id']]
        first, last = row['pages']
        n = paper['chapter']
        if (row['chapter'] != n or str(n) not in metadata['chapters']
                or not 1 <= first <= last <= editions[n]['pagination']['pdf_pages']):
            raise ValueError(f'Invalid English paper coordinates: {paper["id"]}')
    return pointers
