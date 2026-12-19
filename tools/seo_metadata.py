"""Shared search-description bounds for public navigation (not book text)."""
from __future__ import annotations
import re

MIN_DESCRIPTION = 150
MAX_DESCRIPTION = 160
MIN_TITLE = 50


def page_title(text: str) -> str:
    """Extend short titles with reader context, preserving the page subject."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) >= MIN_TITLE:
        return text
    chinese = bool(re.search(r"[\u4e00-\u9fff]", text))
    suffixes = (
        ("｜阅读指南", "｜章节阅读与学习指南", "｜已发布 PDF 与章节学习指南",
         "｜已发布 PDF 阅读依据、教学代码与学习指南",
         "｜推荐系统已发布 PDF、章节导航、教学代码与学习实践指南")
        if chinese else
        (" | Guide", " | PDF Guide", " | Reading and Practice Guide",
         " | PDF References and Learning Guide", " | Recommender Systems Reading and Practice Guide")
    )
    for suffix in suffixes:
        if MIN_TITLE <= len(text + suffix) <= 60:
            return text + suffix
    return text + suffixes[-1]


def description_snippet(text: str, limit: int = MAX_DESCRIPTION) -> str:
    """Keep the subject, extend short navigation prose and elide at word boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    english = not re.search(r"[\u4e00-\u9fff]", text)
    guidance = (" Check the cited PDF pages and the guide's prerequisites, examples and source links before applying its recommendations. Follow the source links to verify assumptions and record questions for review."
                if english else
                " 阅读时结合本页主题与相关章节导航，按所引已发布 PDF 页码核对本书依据；教学示例和工程扩展需分别检查输入输出、依赖条件与适用边界。通过知识地图查找关联概念，再根据学习目标选择阅读顺序，记录待核查的问题和实践结果。将引用页码与个人实践笔记分开整理，回到原始出处确认结论，再检查示例的运行前提和验证范围。")
    if len(text) < MIN_DESCRIPTION:
        text += guidance
    if len(text) <= limit:
        return text
    endings = list(re.finditer(r"[。！？]|[.!?;](?=\s|$)", text[:limit]))
    if endings and endings[-1].end() >= MIN_DESCRIPTION:
        return text[:endings[-1].end()].removesuffix(";") + ("." if text[endings[-1].end()-1] == ";" else "")
    if not english:
        return text[:limit-1].rstrip(" ,;：、") + "…"
    snippet = text[:limit-1]
    if text[limit-2].isalnum() and text[limit-1].isalnum():
        snippet = snippet.rsplit(" ", 1)[0]
    snippet = snippet.rstrip(" ,;:")
    if len(snippet) >= MIN_DESCRIPTION-1:
        return snippet + "…"
    # A long final word can leave a larger gap: keep it intact in the full page.
    snippet = text[:limit-13].rsplit(" ", 1)[0].rstrip(" ,;:.")
    return snippet + " See details."
