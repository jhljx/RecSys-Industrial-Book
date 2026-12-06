#!/usr/bin/env python3
"""Package public Chinese and English chapter PDFs for GitHub Releases."""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from pypdf import PdfReader, PdfWriter

from build_english_pages import load_editions

ROOT = Path(__file__).resolve().parents[1]


def build(root: Path, output: Path) -> list[Path]:
    # Validate the complete manifest, paths and source hashes before writing assets.
    rows = load_editions(root)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Release output directory must be empty")
    assets = []
    notes = [
        "# 推荐系统：工业架构与核心算法 / Industrial Recommender Systems",
        "",
        "## 下载 / Downloads",
        "",
        "- `RecSys-Industrial-Book-all-chapters.pdf` — 中文已发布章节合订本 / Chinese collected chapters.",
        "- `RecSys-Industrial-Book-all-chapters.en.pdf` — 英文已发布章节合订本 / English collected chapters.",
        "- `chNN.pdf` — 中文分章 / Chinese chapter; `chNN.en.pdf` — 英文分章 / English chapter.",
        "- `SHA256SUMS.txt` — PDF 校验和 / PDF checksums.",
        "",
        "英文译稿状态以各章标记为准；preview 尚待作者与技术审阅，中文为翻译核对参考版本。",
        "English chapters marked preview await author and technical review. The Chinese edition is the translation reference.",
        "Only published chapters are included, not planned chapters or private drafts.",
        "Collected editions concatenate chapter PDFs; cite the individual chapter PDF and its own page number.",
        "合订本按章节顺序拼接；引用请使用分章 PDF 文件名及该文件内页码。",
        "",
        "| Chapter | Title | Chinese PDF | English PDF | English status |",
        "|---|---|---|---|---|",
    ]
    writers = {"zh": PdfWriter(), "en": PdfWriter()}
    counts = {"zh": 0, "en": 0}
    try:
        for row in rows:
            names = {}
            for language, source in (("zh", row["source_pdf"]), ("en", row["pdf"])):
                if source is None:
                    continue
                name = f"ch{row['number']:02d}" + (".en.pdf" if language == "en" else ".pdf")
                path = output / name
                shutil.copyfile(root / source, path)
                reader = PdfReader(path)
                if not reader.pages:
                    raise ValueError(f"Empty PDF: {source}")
                title = row["title"] if language == "en" else Path(source).stem
                writers[language].append(reader, outline_item=f"{row['number']}. {title}")
                counts[language] += len(reader.pages)
                names[language] = f"`{name}`"
                assets.append(path)
            title = row["title"].replace("|", "\\|")
            notes.append(f"| {row['number']} | {title} | {names['zh']} | {names.get('en', 'Not available')} | {row['status']} |")
        for language, writer in writers.items():
            if not counts[language]:
                raise ValueError(f"No published {language} PDFs")
            name = "RecSys-Industrial-Book-all-chapters" + (".en.pdf" if language == "en" else ".pdf")
            path = output / name
            writer.write(path)
            if len(PdfReader(path).pages) != counts[language]:
                raise ValueError(f"Collected PDF page count mismatch: {language}")
            assets.append(path)
    finally:
        for writer in writers.values():
            writer.close()
    checksum = output / "SHA256SUMS.txt"
    checksum.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                                for p in sorted(assets)), encoding="utf-8")
    (output / "notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(f"Built {len(assets)} PDFs: Chinese {counts['zh']} pages; English {counts['en']} pages")
    return assets + [checksum]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Empty directory outside the public source tree")
    args = parser.parse_args()
    build(ROOT, args.output.resolve())
