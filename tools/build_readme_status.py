#!/usr/bin/env python3
"""Refresh the public README release summary from chapter maps and PDFs."""
from __future__ import annotations

import re
import json
from pathlib import Path

from build_knowledge_map import build
from check_knowledge import pdf_page_count
from urllib.parse import unquote
from recsys_code import catalog

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- released-status:start -->"
END = "<!-- released-status:end -->"


def compact(numbers: list[int]) -> str:
    groups = []
    start = end = numbers[0]
    for number in numbers[1:]:
        if number == end + 1:
            end = number
        else:
            groups.append(str(start) if start == end else f"{start}–{end}")
            start = end = number
    groups.append(str(start) if start == end else f"{start}–{end}")
    return "、".join(groups)


def render(root: Path = ROOT) -> str:
    chapters = build(root)["chapters"]
    numbers = sorted(chapter["number"] for chapter in chapters)
    pages = sum(pdf_page_count(root / unquote(chapter["pdf"].removeprefix("../"))) for chapter in chapters)
    return (f"{START}\n**公开发布快照**：{len(chapters)} 份章节 PDF（含前言），共 {pages} 个 PDF 页。"
            f"已发布章节编号：{compact(numbers)}。这里仅统计仓库公开 PDF，不推断未发布章节的写作进度。\n{END}")


def replace_table(text: str, section: str, rows: list[str]) -> str:
    start = text.index(section)
    end = text.find("\n## ", start + len(section))
    if end < 0:
        end = len(text)
    body = text[start:end]
    tables = list(re.finditer(r"(?m)^\|[^\n]+\|\n(?:\|[^\n]+\|\n)+", body))
    if len(tables) != 1:
        raise ValueError(f"{section}: expected exactly one Markdown table")
    match = tables[0]
    return text[:start + match.start()] + "\n".join(rows) + "\n" + text[start + match.end():]


def normalize_outline(text: str, chapters: list[dict], english: bool = False) -> str:
    """Keep curated titles; derive indentation and published chapter links."""
    titles = {row["number"]: row["title"] for row in chapters}
    root_pattern = (r"(?m)^[ \t]*- (?:\[)?\*\*Chapter (\d+)\. ([^*]+)\*\*[^\n]*"
                    if english else r"(?m)^[ \t]*- (?:\[)?\*\*第 (\d+) 章 ([^*]+)\*\*[^\n]*")
    def chapter(match: re.Match[str]) -> str:
        number = int(match[1])
        if number not in titles:
            return match[0].lstrip()
        label = f"Chapter {number}. {titles[number]}" if english else f"第 {number} 章 {titles[number]}"
        reader = "knowledge-map/en/reader.html" if english else "knowledge-map/reader.html"
        return f"- [**{label}**]({reader}#ch{number}&page=1)"
    text = re.sub(root_pattern, chapter, text)
    text = re.sub(r"(?m)^[ \t]+(?:- +)?(\d+\.\d+(?:\.\d+)*) +([^\n]+)",
                  lambda m: "    " * m[1].count(".") + f"- {m[1]} {m[2]}", text)
    # Chapter roots are sibling list items, never continuations of a prior leaf.
    return re.sub(r"(?m)([^\n])\n(?=- (?:\[)?\*\*(?:第 |Chapter ))", r"\1\n\n", text)


def refresh_progress(text: str, chapters: list[dict], english: bool = False) -> str:
    """Publication status follows PDFs, without inferring private writing progress."""
    titles = {row["number"]: row["title"] for row in chapters}
    pattern = (r"(?m)^\| \*\*(\d+)(?:[–~-](\d+))?\*\* \| ([^|]+)\|[^\n]*$" if english else
               r"(?m)^\| \*\*第 (\d+)(?: ~ (\d+))? 章\*\* \| ([^|]+)\|[^\n]*$")
    def row(match: re.Match[str]) -> str:
        first, last = int(match[1]), int(match[2] or match[1])
        groups: list[list[int]] = []
        for number in range(first, last + 1):
            if not groups or (groups[-1][-1] in titles) != (number in titles):
                groups.append([])
            groups[-1].append(number)
        rendered = []
        for group in groups:
            a, b = group[0], group[-1]
            published = a in titles
            span = str(a) if a == b else (f"{a}–{b}" if english else f"{a} ~ {b}")
            label = f"**{span}**" if english else f"**第 {span} 章**"
            coverage = match[3].strip()
            if published and a == b and (first != last or "尚未发布" in coverage or "No standalone" in coverage):
                coverage = titles[a]
            elif not published:
                coverage = "No standalone chapter PDFs released yet" if english else "尚未发布独立章节 PDF"
            status = ("✅ **Published**" if published else "📋 **Not released**") if english else (
                "✅ **已发布**" if published else "📋 **未发布**")
            rendered.append(f"| {label} | {coverage} | {status} |")
        return "\n".join(rendered)
    section = "## Current writing progress" if english else "## ✍️ 当前写作进度"
    start = text.index(section)
    end = text.find("\n## ", start + len(section))
    if end < 0:
        end = len(text)
    return text[:start] + re.sub(pattern, row, text[start:end]) + text[end:]


def update(root: Path = ROOT) -> None:
    data = build(root)
    chapters = sorted(data["chapters"], key=lambda row: row["number"])
    editions = sorted(json.loads((root / "editions/manifest.json").read_text())["chapters"], key=lambda row: row["number"])
    translated = {row["number"]: row for row in editions}
    registry = json.loads((root / "locales/en/documents.json").read_text())["documents"]
    n, cards, edges, papers = (len(data[key]) for key in ("chapters", "concepts", "edges", "papers"))
    pages = sum(pdf_page_count(root / unquote(row["pdf"].removeprefix("../"))) for row in chapters)
    translated_cards = sum(name.startswith("knowledge/concepts/") for name in registry)
    units = len(json.loads((root / "locales/en/course-updates.json").read_text())["updates"])
    english_pdfs = sum(bool(row.get("pdf")) for row in editions)
    path = root / "README.md"
    text = path.read_text(encoding="utf-8")
    match = re.search(re.escape(START) + r".*?" + re.escape(END), text, flags=re.S)
    if not match or text.count(START) != 1 or text.count(END) != 1:
        raise ValueError("README release status markers missing or duplicated")
    text = text[:match.start()] + render(root) + text[match.end():]
    rows = ["| 章节 | 章节名称 | 中文 / English |", "| :--- | :--- | :--- |"]
    for row in chapters:
        number = row["number"]
        links = f"[中文](knowledge-map/reader.html#ch{number}&page=1)"
        if translated.get(number, {}).get("pdf"):
            links += f" · [English](knowledge-map/en/reader.html#ch{number}&page=1)"
        else:
            links += " · 英文尚未翻译"
        rows.append(f"| **第 {number} 章** | {row['title']} | {links} |")
    text = replace_table(text, "## 📚 已发布章节 PDF 阅读入口", rows)
    text = refresh_progress(normalize_outline(text, chapters), chapters)
    text = re.sub(r"> 点击下方章节名称[^\n]+", "> 下表列出仓库中全部已发布章节（含前言），分别提供中英文阅读入口。", text)
    text = re.sub(r"> 以下按公开仓库[^\n]+", "> 以下仅按公开仓库中的独立章节 PDF 标注发布状态，不推断尚未发布章节的写作进度。英文 PDF 的翻译审阅状态见版本说明。", text)
    text = re.sub(r"\d+ chapter PDFs \(\d+ pages\), a \d+-card knowledge map", f"{n} chapter PDFs ({pages} pages), a {cards}-card knowledge map", text)
    text = re.sub(r"知识地图连接 \*\*\d+ 章、\d+ 张概念卡、\d+ 条前置依赖\*\*，并整理 \*\*\d+ 个代表论文方法\*\*", f"知识地图连接 **{n} 章、{cards} 张概念卡、{edges} 条前置依赖**，并整理 **{papers} 个代表论文方法**", text)
    text = re.sub(r"英文预览覆盖全部 \d+ 份已发布 PDF（含前言）、\d+ 张概念卡及 \d+ 个课程单元", f"英文预览覆盖全部 {english_pdfs} 份已发布 PDF（含前言）、{translated_cards} 张概念卡及 {units} 个课程单元", text)
    english_path = root / "README.en.md"
    english = english_path.read_text(encoding="utf-8")
    rows = ["| Chapter | Title | English reader | Reading map |", "|---|---|---|---|"]
    for row in editions:
        number = row["number"]
        reader = f"[Read PDF](knowledge-map/en/reader.html#ch{number}&page=1)" if row.get("pdf") else "Not yet translated"
        guide = registry.get(f"knowledge/chapters/ch{number:02d}.md")
        reading_map = f"[Reading map]({guide['path']})" if guide else "Not yet translated"
        rows.append(f"| {number} | {row['title']} | {reader} | {reading_map} |")
    english = replace_table(english, "## Released chapter PDFs", rows)
    english = refresh_progress(normalize_outline(english, editions, english=True), editions, english=True)
    english = re.sub(r"Status follows the Chinese README[^\n]+", "Status follows standalone chapter PDFs in this repository; it does not infer writing progress for unreleased chapters. Available English PDFs remain translation previews awaiting review, with their own pagination.", english)
    english = re.sub(r"all \d+ released chapter PDFs, including the preface, \d+ concept cards and \d+ course units", f"all {english_pdfs} released chapter PDFs, including the preface, {translated_cards} concept cards and {units} course units", english)
    english = re.sub(r"English explanations accompany \d+ public source examples", f"English explanations accompany {len(catalog(root))} public source examples", english)
    english = re.sub(r"The companion map connects \d+ chapters, \d+ concept cards, \d+ prerequisite edges and \d+ paper methods", f"The companion map connects {n} chapters, {cards} concept cards, {edges} prerequisite edges and {papers} paper methods", english)
    english = re.sub(r"with \d+ concept cards, \d+ prerequisite edges and a separate map of \d+ paper methods", f"with {cards} concept cards, {edges} prerequisite edges and a separate map of {papers} paper methods", english)
    path.write_text(text, encoding="utf-8")
    english_path.write_text(english, encoding="utf-8")
    retrieval = root / "evals/retrieval.jsonl"
    guide = root / "evals/README.md"
    if retrieval.is_file() and guide.is_file():
        count = sum(bool(line.strip()) for line in retrieval.read_text(encoding="utf-8").splitlines())
        body = guide.read_text(encoding="utf-8")
        body = re.sub(r"当前含 \d+ 条中英文高频查询", f"当前含 {count} 条中英文高频查询", body)
        guide.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    update()
    print("Bilingual README tables, release status and statistics match public metadata")
