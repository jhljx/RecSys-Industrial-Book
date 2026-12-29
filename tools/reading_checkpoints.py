"""Shared reading-map contract for staged and published chapters."""
import re
from pathlib import Path


def checkpoints(text, number, *, english=False):
    rows = []
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [s.strip() for s in line.strip().strip("|").split("|")]
        if number == 0:
            if len(cells) != 3 or not re.fullmatch(r"\d+(?:[–-]\d+)?", cells[0]):
                continue
            pages, title, question = cells
            check = "区分算法、架构、工程约束与业务权衡。"
            if english:
                question, check = "What should you take away from this part of the preface?", question
        else:
            if not re.match(rf"^{number}\.\d+", cells[0]) or len(cells) == 3:
                continue  # Separate concept navigation is not a checkpoint.
            if len(cells) not in ((4, 5) if english else (4,)):
                raise ValueError(f"ch{number}: malformed reading checkpoint: {line}")
            title, pages = cells[:2]
            question, check = cells[-2:]
        if not all((title, question, check)) or not re.search(r"\d", pages):
            raise ValueError(f"ch{number}: incomplete reading checkpoint: {line}")
        rows.append(dict(section=title, pages=pages, question=question, check=check))
    if not rows:
        raise ValueError(f"ch{number} {'English' if english else 'Chinese'}: no reading checkpoints; "
                         "provide section | PDF pages | question | check")
    return rows


def check_pair(number, zh, en):
    def keys(rows):
        return [r["section"].split()[0] for r in rows] if number else len(rows)
    if not zh or not en or keys(zh) != keys(en):
        raise ValueError(f"ch{number}: bilingual reading checkpoint mismatch: {keys(zh)} vs {keys(en)}")


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1])
    try:
        source = checkpoints(Path(sys.argv[2]).read_text(), n)
        if len(sys.argv) == 4:
            check_pair(n, source, checkpoints(Path(sys.argv[3]).read_text(), n, english=True))
    except ValueError as error:
        raise SystemExit(str(error))
