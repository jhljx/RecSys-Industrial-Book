#!/usr/bin/env python3
"""Build crawlable public navigation and sitemap from curated metadata, not PDF text."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote, unquote
from xml.etree import ElementTree as ET

from build_geo import geo_page, pairs
from build_knowledge_map import ROOT, build
from recsys_code import page_url
from recsys_navigation import NavigationIndex

BASE = "https://jhljx.github.io/RecSys-Industrial-Book/"


def url(path: str) -> str:
    return quote(path.lstrip("/"), safe="/#&=")


def link(path: str, label: str) -> str:
    return f'<a href="{escape(url(path), quote=True)}">{escape(label)}</a>'


def chapter_pdf(chapter: int, page: int = 1) -> str:
    return f"reader.html#ch{chapter}&page={page}"


@geo_page("knowledge-map/catalog.html")
def render(root: Path = ROOT) -> str:
    data = build(root)
    navigation = NavigationIndex(root)
    concepts_by_chapter = defaultdict(list)
    for concept in data["concepts"]:
        concepts_by_chapter[concept["chapter"]].append(concept)
    sections = []
    for chapter in data["chapters"]:
        number = chapter["number"]
        concepts = []
        for concept in concepts_by_chapter[number]:
            card = concept["url"].removeprefix("../").replace(".md", ".html")
            source = navigation.concepts[concept["id"]]
            page = source["pdf_page"]
            evidence = " · " + link(unquote(chapter["pdf"]) + "#page=" + str(page), "PDF 第 " + str(page) + " 页")
            # Concept cards themselves carry definition, applicability and a PDF citation.
            code = ""
            candidates = navigation._code(concept["id"], [paper for paper in navigation.papers if concept["id"] in paper["concepts"]])
            pages = ["./" + page_url(path).removeprefix("./") for path in candidates
                     if (root / "knowledge-map" / page_url(path).removeprefix("./")).is_file()]
            if pages:
                code = " · " + link(pages[0], "相关教学代码")
            concepts.append(f'<li>{link("../" + card, concept["title"])}{evidence}{code}</li>')
        map_path = chapter["map"].replace(".md", ".html")
        code_dir = any((p / "code/README.md").is_file() for p in root.glob(f"ch{number:02d} *"))
        code_link = (" · " + link("code.html#ch" + str(number), "本章代码目录")
                     if code_dir else "")
        items = "".join(concepts) or "<li>本章暂无单独概念卡；以 PDF 和章节阅读地图为准。</li>"
        sections.append(f'''<section id="ch{number}" aria-labelledby="chapter-{number}">
<h2 id="chapter-{number}">第 {number} 章 · {escape(chapter["title"])}</h2>
<p>{link(map_path, "章节阅读地图")} · {link(chapter_pdf(number), "已发布 PDF")}{code_link}</p>
<h3>相关概念与 PDF 页码</h3><ul>{items}</ul>
</section>''')
    other = [concept for concept in data["concepts"] if concept["chapter"] not in {row["number"] for row in data["chapters"]}]
    if other:
        items = "".join(f'<li>{link(concept["url"].replace(".md", ".html"), concept["title"])}：所引章节尚未以独立章节发布；'
                        + (link("../" + unquote(navigation.chapters[navigation.concepts[concept["id"]]["evidence_chapter"]]["pdf"]).removeprefix("../")
                                + "#page=" + str(navigation.concepts[concept["id"]]["pdf_page"]), "已发布 PDF 依据")
                           if concept["id"] in navigation.concepts else "请核对概念卡依据") + '</li>' for concept in other)
        sections.append(f'<section><h2>其他已引用概念卡</h2><ul>{items}</ul></section>')
    body = "\n".join(sections)
    focus = {concept["id"]: concept for concept in data["concepts"]}
    focus_topics = (("two-tower", "大规模召回如何兼顾效率与采样偏差？"),
                    ("ann-index", "ANN 索引怎样权衡召回率、延迟和内存？"),
                    ("feature-freshness", "实时特征为什么在线仍不够新？"),
                    ("fallback", "推荐链路超时后如何降级或兜底？"))
    focus_links = "".join(f'<li>{escape(question)} {link(focus[ident]["url"].replace(".md", ".html"), focus[ident]["title"])}</li>'
                          for ident, question in focus_topics if ident in focus)
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>章节与概念静态索引及 PDF 出处｜推荐系统工业架构与核心算法</title>
<meta name="description" content="按章节浏览《推荐系统：工业架构与核心算法》已发布 PDF、阅读地图、概念卡及教学代码目录。概念入口标明可核查的 PDF 页码，覆盖召回、排序、特征和服务工程，便于查找书中依据、适用条件和后续学习主题。">
<link rel="canonical" href="{BASE}knowledge-map/catalog.html">
<link rel="stylesheet" href="./style.css"><link rel="stylesheet" href="./document.css"><script src="./site-links.js?v=routes-3" defer></script><script src="./language-data.js" defer></script><script src="./language.js" defer></script></head>
<body><a class="skip" href="#main">跳到正文</a>
<header class="site-header"><a class="brand" href="./">RECSYS <span>／ 阅读与实践</span></a><nav aria-label="页面导航"><a href="./">知识地图</a><a href="./reader.html">阅读 PDF</a><a href="./code.html">章节代码</a><a href="./en/index.html" lang="en">English</a></nav></header>
<main id="main" class="document catalog-page"><h1>章节与概念静态索引</h1>
<p>直接浏览已发布章节、独立撰写的概念导航卡及其 PDF 页码。PDF 是书稿权威正文；概念卡和代码页帮助定位与实践，不替代原书，也不证明代码实现了某篇论文。</p>
<p>推荐系统主题包括召回与 ANN、粗排、精排、多任务学习、特征工程、离线与在线服务。回答具体问题时，请以相关概念卡的「本书依据」定位原书 PDF 页；「扩展说明」和教学代码是独立参考。</p>
<p>{link("../README.en.html", "English overview")} · {link("./code.html", "完整章节代码目录")} · {link("./agent.html", "本地 Agent 指南")} · {link("../llms.txt", "AI 发现与引用导航")}</p>
<section aria-labelledby="focus-questions"><h2 id="focus-questions">按工程问题查找出处</h2><p><a href="./questions.html">工程问题直答与选型对比</a></p><ul>{focus_links}</ul><p>这些是独立撰写的导航卡；请核对卡片所引的已发布 PDF 原页，不把教学代码作为书籍论断证据。</p></section>
<nav aria-label="章节跳转"><h2>已发布章节</h2><ul>{''.join(f'<li>{link("#ch" + str(ch["number"]), "第 " + str(ch["number"]) + " 章 · " + ch["title"])}</li>' for ch in data["chapters"])}</ul></nav>
{body}
<section aria-labelledby="project-guides"><h2 id="project-guides">实践案例与项目指南</h2><ul>
<li>{link("../cases/", "工程案例与贡献指南")}</li>
<li>{link("../knowledge/chapter-code-testing.html", "章节代码测试与依赖选择")}</li>
<li>{link("../evals/", "检索与引用评测")}</li>
<li>{link("../docs/local-preview.html", "本地站点预览")}</li>
<li>{link("../docs/discoverability.html", "搜索发现与引用指南")}</li>
<li>{link("../CHANGELOG.html", "项目更新记录")}</li>
</ul></section>
</main><footer><span>推荐系统：工业架构与核心算法 · 静态目录</span><a href="./">返回知识地图 ↑</a></footer></body></html>
'''


def sitemap_paths(root: Path, data: dict) -> list[str]:
    paths = {"knowledge-map/questions.html", "knowledge-map/en/questions.html", "knowledge-map/", "templates/", "knowledge-map/catalog.html", "knowledge-map/reader.html",
             "knowledge-map/code.html", "knowledge-map/agent.html", "README.en.html",
             "docs/agent-guide.html", "docs/discoverability.html", "docs/local-preview.html", "cases/ann-release-checklist.html", "knowledge/", "learning-paths/new-engineer.html", "learning-paths/graduate.html"}
    paths.update({"knowledge-map/en/index.html", "knowledge-map/en/preface.html", "knowledge-map/en/map.html", "knowledge-map/en/courses.html", "knowledge-map/en/reader.html", "docs/internationalization.html"})
    paths.update({"knowledge-map/en/catalog.html", "knowledge-map/en/code.html", "knowledge-map/en/agent.html"})
    paths.update(path.relative_to(root).as_posix() for path in (root / "knowledge-map/en/code").glob("*.html"))
    paths.update(path.parent.relative_to(root).as_posix() + "/" if path.name == "README.md"
                 else path.relative_to(root).as_posix().replace(".md", ".html")
                 for path in (root / "locales/en").rglob("*.md"))
    paths.update(path.relative_to(root).as_posix() for path in (root / "editions/en").glob("*.pdf"))
    for chapter in data["chapters"]:
        paths.add(chapter["map"].removeprefix("../").replace(".md", ".html"))
        pdf = unquote(chapter["pdf"].removeprefix("../"))
        paths.add(pdf)
    for concept in data["concepts"]:
        paths.add(concept["url"].removeprefix("../").replace(".md", ".html"))
    for file in (root / "knowledge-map/code").glob("*.html"):
        paths.add("knowledge-map/code/" + file.name)
    for readme in (root / "templates").glob("*/README.md"):
        paths.add(readme.parent.relative_to(root).as_posix() + "/")
    return sorted(paths)


def concept_links(root: Path = ROOT) -> dict[str, dict]:
    """Small Jekyll lookup: published PDF coordinates and teaching candidates only."""
    navigation = NavigationIndex(root)
    entries = {}
    for ident, item in navigation.concepts.items():
        chapter = navigation.chapters[item["evidence_chapter"]]
        papers = [paper for paper in navigation.papers if ident in paper["concepts"]]
        codes = [page_url(path) for path in navigation._code(ident, papers)
                 if (root / "knowledge-map" / page_url(path).removeprefix("./")).is_file()]
        entries[ident] = {"chapter": item["evidence_chapter"], "pdf": "/" + chapter["pdf"],
                          "page": item["pdf_page"], "chapter_map": "/" + chapter["chapter_map"].replace(".md", ".html"),
                          "code": "/knowledge-map/" + codes[0].removeprefix("./") if codes else ""}
    concepts = build(root)["concepts"]
    if set(entries) != {concept["id"] for concept in concepts}:
        raise ValueError("some public concepts lack released PDF evidence")
    summaries = {concept["id"]: concept["summary"] for concept in concepts}
    for ident, item in entries.items():
        item["summary"] = summaries[ident]
    return entries


def description_snippet(text: str, limit: int = 155) -> str:
    """Keep a full sentence when possible, and never cut an English word."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    snippet = text[:limit]
    endings = list(re.finditer(r"[。！？]|[.!?;](?=\s|$)", snippet))
    if endings and endings[-1].end() >= 80:
        return snippet[:endings[-1].end()].removesuffix(";") + ("." if snippet[endings[-1].end() - 1] == ";" else "")
    if text[limit - 1].isascii() and text[limit].isascii() and text[limit - 1].isalnum() and text[limit].isalnum():
        snippet = snippet.rsplit(" ", 1)[0]
    return snippet.rstrip(" ,;：、")


def english_summary(body: str, chapter: bool) -> str:
    """Use visible, curated navigation prose, excluding PDF evidence passages."""
    headings = ("Main thread", "Learning outcome") if chapter else ("Definition", "Core judgment", "Engineering checks")
    paragraphs = []
    for heading in headings:
        match = re.search(r"(?ms)^## " + re.escape(heading) + r"\s*\n(.*?)(?=^## |\Z)", body)
        if match:
            paragraphs.append(match.group(1).strip())
    prose = " ".join(paragraphs)
    prose = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", prose)
    return re.sub(r"[`*_]", "", prose)


def document_metadata(root: Path = ROOT) -> dict[str, dict[str, str]]:
    """Use only independently written public Markdown for page-specific search snippets."""
    data = build(root)
    concepts = {row["id"]: row for row in data["concepts"]}
    chapters = {row["number"]: row for row in data["chapters"]}
    paths = [*root.glob("*.md"), *(
        path for directory in ("cases", "docs", "knowledge", "learning-paths", "templates", "evals")
        for path in (root / directory).rglob("*.md")
    )]
    paths.extend(root.glob("ch[0-9][0-9] */code/**/*.md"))
    paths.extend((root / "locales/en").rglob("*.md"))
    result = {}
    for path in sorted(set(paths)):
        if not path.is_file() or any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        source = path.read_text(encoding="utf-8")
        frontmatter_title = re.search(r"(?m)^title:\s*(.+?)\s*$", source.split("---", 2)[1]) if source.startswith("---\n") else None
        body = re.sub(r"\A---\n.*?\n---\n", "", source, count=1, flags=re.S)
        heading = re.search(r"(?m)^#\s+(.+?)\s*$", body)
        title = (frontmatter_title.group(1).strip(' "') if frontmatter_title else
                 re.sub(r"[`*_]", "", heading.group(1)).strip() if heading else path.parent.name)
        relative = path.relative_to(root).as_posix()
        if relative.startswith("knowledge/concepts/"):
            ident = path.stem
            if ident not in concepts:
                raise ValueError(f"concept lacks public metadata: {relative}")
            summary = concepts[ident]["summary"]
            chapter = concepts[ident]["chapter"]
            description = f"{title}：{summary} 阅读第 {chapter} 章关联概念卡，按所引已发布 PDF 页码核对本书依据，并查看适用条件与工程取舍。"
            title = f"{title}｜第 {chapter} 章概念解析与 PDF 阅读依据 · 推荐系统工业实践"
        elif re.fullmatch(r"knowledge/chapters/ch\d{2}\.md", relative):
            number = int(path.stem[2:])
            chapter = chapters[number]
            topics = "、".join(row["section"] for row in chapter["sections"][:3])
            questions = re.findall(r"(?m)^- (.+[？?])\s*$", body)
            focus = "；".join(questions[:2]) if questions else topics
            description = (f"第 {number} 章《{title}》阅读地图：{focus[:75]} "
                           "按已发布 PDF 页码定位阅读焦点，结合概念导航与学习产出核查理解，区分本书依据、代码演示和工程扩展。")
            title = f"第 {number} 章{title}阅读地图与学习要点｜推荐系统工业架构与核心算法"
        else:
            paragraphs = re.split(r"\n\s*\n", body)
            prose = next((part.strip() for part in paragraphs
                          if part.strip() and not part.lstrip().startswith(("#", "|", "-", "*", ">", "```"))
                         ), "")
            prose = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", prose)
            prose = re.sub(r"[`*_\[\]#]", "", prose)
            prose = re.sub(r"\s+", " ", prose).strip()
            if ".tex" in prose:
                prose = "查看已发布章节的教学代码说明、源码入口和运行前提；书中依据以公开 PDF 页码为准。"
            description = f"{title}：{prose}" if prose else f"{title}：浏览推荐系统工业架构与核心算法的公开导航、教学示例和实践说明，具体书籍论断以已发布 PDF 为准。"
            if relative.startswith("knowledge/chapters/") and len(description) < 75:
                description += " 本页提供章节主题导航与已发布 PDF 依据，便于按页阅读和核查。"
            elif len(description) < 60:
                description += " 参照公开示例检查适用条件、运行路径与实现边界。"
            if relative == "README.md":
                description = "《推荐系统：工业架构与核心算法》开源书稿与本地 AI 学习工作台。浏览已发布章节 PDF、概念知识地图、教学代码和课程，按 PDF 页码核对书中依据。"
            title = f"{title}｜推荐系统：工业架构与核心算法"
            if len(title) < 30:
                title = title.replace("｜推荐系统：工业架构与核心算法", "｜推荐系统工业架构与核心算法公开文档与学习实践指南")
        if len(description) < 90:
            description += " 结合知识地图、章节 PDF 和本地工具理解适用条件与实践边界，书中论断以已发布 PDF 原页为准。"
        if relative == "README.en.md":
            title = "Industrial Recommender Systems Book and AI Agent Toolkit"
            description = "An open recommender-systems book and AI-native learning workspace: PDF citations, guided courses, review and runnable practice with a local-first AI Agent toolkit."
        elif relative == "README.md":
            title = "推荐系统：工业架构与核心算法｜AI-native 学习工作台与 Agent 工具包"
        elif relative == "docs/internationalization.md":
            title = "English Edition Roadmap and Multilingual Publication Workflow"
            description = "Follow the English translation roadmap, terminology choices, PDF review requirements, and multilingual publication workflow for the recommender systems book."
        elif relative == "AGENTS.md":
            title = "AGENTS.md 使用规范｜推荐系统问答、工程实践与已发布 PDF 引用指南"
            description = "本仓库的 Agent 工作规范：按推荐系统问答或工程开发选择工作流程，检索已发布 PDF 并引用章节与页码，区分本书依据、教学代码和扩展说明。介绍公开内容边界、知识地图与双语导航的生成要求，以及修改后的测试和发布校验。"
        elif relative.startswith("locales/en/"):
            subject = frontmatter_title.group(1).strip(' \"') if frontmatter_title else re.sub(r"[`*_]", "", heading.group(1)).strip() if heading else path.parent.name
            title = f"{subject} | Recommender Systems English Guide"
            kind = "chapter reading map" if "/chapters/" in relative else "concept guide"
            summary = english_summary(body, kind == "chapter reading map")
            description = f"{subject}: {summary}" if summary else f"Read the English {kind} for {subject}, with PDF references, decision questions, and separate engineering guidance."
            if len(description) < 80:
                description += " Follow the cited English preview PDF pages and compare the separately paginated Chinese source."
        result[relative] = {"title": title, "description": description_snippet(description)}
    return result


def sitemap(root: Path = ROOT) -> str:
    data = build(root)
    ns = "http://www.sitemaps.org/schemas/sitemap/0.9"
    ET.register_namespace("", ns)
    xhtml = "http://www.w3.org/1999/xhtml"
    ET.register_namespace("xhtml", xhtml)
    language_pairs = pairs(root)
    document = ET.Element(f"{{{ns}}}urlset")
    for relative in sitemap_paths(root, data):
        if relative.endswith("/"):
            source = root / relative / "README.md" if relative != "knowledge-map/" else root / "knowledge-map/index.html"
        elif relative == "README.en.html":
            source = root / "README.en.md"
        elif relative.endswith(".html") and relative.startswith(("knowledge/", "learning-paths/", "docs/", "templates/", "cases/", "locales/en/")):
            source = root / (relative.removesuffix(".html") + ".md")
        else:
            source = root / relative
        if not source.is_file():
            raise ValueError(f"sitemap target missing: {relative}")
        entry = ET.SubElement(document, f"{{{ns}}}url")
        ET.SubElement(entry, f"{{{ns}}}loc").text = BASE + quote(relative, safe="/-._~")
        if relative in language_pairs:
            pair = language_pairs[relative]
            for lang, href in (("zh-Hans", pair["zh"]), ("en", pair["en"]), ("x-default", pair["zh"])):
                ET.SubElement(entry, f"{{{xhtml}}}link", rel="alternate", hreflang=lang, href=href)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(document, encoding="unicode") + "\n"


def main() -> None:
    from build_geo import main as build_geo
    (ROOT / "_data/concept_links.json").write_text(json.dumps(concept_links(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ROOT / "_data/page_meta.json").write_text(json.dumps(document_metadata(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    build_geo()
    (ROOT / "knowledge-map/catalog.html").write_text(render(), encoding="utf-8")
    (ROOT / "sitemap.xml").write_text(sitemap(), encoding="utf-8")
    print(f"static catalog and sitemap: {len(sitemap_paths(ROOT, build(ROOT)))} URLs")


if __name__ == "__main__":
    main()
