# AGENTS.md

## Purpose

This public repository is both the reader distribution for *推荐系统：工业架构与核心算法* and a local Agent toolkit for recommendation-system Q&A and engineering.

The released PDFs are the authoritative book content. This repository intentionally does not publish LaTeX, prose-equivalent Markdown, or extracted PDF text. Curated concept cards, decision guides, learning paths, experiment instructions, and case summaries are allowed when independently written, concise, source-cited, and non-substitutive for the PDFs.

## Select a mode

### Book Q&A mode

1. Use `.claude/skills/recsys-book-qa/SKILL.md` when available.
2. Build the ignored local PDF index if needed:
   `python3 tools/recsys_agent.py index`
3. Search before answering:
   `python3 tools/recsys_agent.py search "<query>"`
4. Treat search output as discovery evidence. Read the cited PDF pages for full context when precision matters.
5. Cite the released chapter PDF and PDF page. Label non-book material `扩展说明`.
6. If the released PDFs do not cover a topic, state that boundary.

### Development mode

1. Use `.claude/skills/recsys-engineering/SKILL.md` when available.
2. Determine requirements that materially affect the solution: objective, QPS, P99, data/feature scale, freshness, consistency, runtime, deployment, availability, privacy, and cost.
3. Search relevant book guidance and inspect repository code/templates.
4. Treat examples marked `[MOCK]` as teaching substitutes, not production integrations.
5. Produce a complete runnable vertical slice. Include timeout, overload/degradation, observability, version consistency, rollback, capacity, and offline/online parity when relevant.
6. Run the changed path and report exact evidence.

### Chapter code as teaching and implementation context

1. Run `python3 tools/recsys_agent.py code "<concept or method>"` (optionally `--chapter N`) to discover existing `ch*/code/` examples across published chapters. `navigate "<concept>"` links a known concept to its PDF, card, chapter and selected code.
2. Read the matched chapter `code/README.md`, actual source and imports before explaining it. Use `search` / `page` to verify the relevant released PDF pages; code and README are implementation examples, never proof of a book claim. Separate `本书依据` from `代码演示` and `扩展说明`.
3. When teaching, identify the example's input, core transformation, output, assumptions, one parameter experiment, and one failure or counterexample. Explain what the learner should observe; do not claim a run occurred unless it did.
4. When writing new code, use the relevant chapter source as an explicit reference, state what was reused and what changed, test the new normal and failure paths, and label teaching mocks. Do not run every chapter script automatically: dependency, model download, GPU and runtime costs vary; check the specific README first.

## Content boundary

Allowed committed artifacts:

- released PDFs;
- independently written concept cards, decision guides, glossaries, learning paths, experiment instructions, and case summaries with PDF citations;
- curated navigation and metadata;
- source code, tests, dependency manifests, and runnable templates;
- Agent instructions and standards-compliant Skills.

Forbidden committed artifacts:

- `.tex` or authoring sources;
- prose-equivalent chapter Markdown or systematic paragraph-by-paragraph summaries;
- copied passages, bulk PDF extraction output, or `.recsys-agent/`;
- private drafts, editing notes, LaTeX source maps, or authoring history;
- knowledge pages without released-PDF citations or with book material mislabeled as external guidance.

Knowledge pages MUST keep `本书依据` and `扩展说明` separate. PDF filename and PDF page are the only public source coordinates; private LaTeX paths and line numbers MUST NOT be published.

## Response contract

For book answers, distinguish `本书依据` and `扩展说明`. For engineering work, distinguish `本书依据`, `工程实现`, `验证`, and `待业务确认`. Never claim that a teaching example is production-ready without the missing integrations and operational controls.

## Public knowledge map

- Keep paper navigation as chapter → independent macro problem/decision concept → representative paper method. Curate macro parents before method cards; a method-specific title is not a chapter taxonomy. Missing `paper-hierarchy.json` selections must fail rather than create method-card parents automatically. Every reviewed parent must appear in the chapter overview and in its assigned papers' concept links.
- Render only paper methods at the leaf level. Supporting concepts stay in the concept graph/cards and paper details; never render `extraConcepts` as paper leaves. Preserve independent singleton macro branches when justified. Run the semantic taxonomy regression tests and inspect both language views after changes; matching counts alone does not prove correct grouping.

- `knowledge-map/index.html` is a dependency-free reader page for both local `file://` browsing and GitHub Pages under `/RecSys-Industrial-Book/knowledge-map/`.
- `knowledge-map/data.js` is generated from released chapter maps, concept cards, `knowledge/graph.json`, and `learning-paths/courses.json` by `python3 tools/build_knowledge_map.py`; never edit it by hand or include PDF extraction or private learning state.
- On Pages, directory `README.md` files resolve at the directory URL (for example `knowledge/`), not `README.html`. Individual Markdown documents resolve as `.html`. Shared `_layouts/default.html` and `knowledge-map/document.js` keep document navigation within the themed site.
- The embedded PDF reader requests `#page=N&view=FitH` (fit page width) from the browser viewer. Browser support varies; retain the direct PDF fallback. After changing `reader.js` or `app.js`, update their HTML cache keys and verify live navigation.
- After changing published knowledge, courses or chapter code, regenerate `data.js` and/or code pages, run `python3 -m unittest discover -s tools/tests -v` plus `python3 tools/check_public_boundary.py`. Keep URLs relative so the same page works locally and under the repository Pages subpath.
- Before a chapter release is accepted, run `python3 tools/check_chapter_site.py --chapter XX`. The gate compares both interactive maps with their source metadata; checks Chinese and English chapter maps, every concept card and both course paths; verifies paper hierarchy; compares every generated Chinese and English code page with its source; and checks crawlable catalog entries, GEO/search links, language routes, and sitemap coverage. CI runs `--all-released` from the current released-chapter metadata so a new chapter is picked up automatically.

- The chapter-code explorer `knowledge-map/code.html` and each `knowledge-map/code/*.html` page are generated by `python3 tools/build_code_pages.py` from existing public `ch*/code/` sources and README labels. `code.js` and `code.css` are shared; do not hand-edit generated pages. Rebuild and verify after chapter-code changes. Agent `code` results and `navigate` return matching page URLs. These pages contain code, never extracted PDF text or fabricated claims.

## Discoverability and source links

- `README.en.md` is a concise English project overview, not an English translation of the Chinese book; keep its links and language boundary accurate.
- `python3 tools/build_search_pages.py` regenerates the JS-free chapter/concept catalog and project-path sitemap from public curated metadata and generated code pages. Rebuild it after knowledge or chapter-code changes; do not publish extracted PDF text.
- Site navigation must resolve in both `file://` and Pages modes: `knowledge-map/site-links.js` maps Jekyll document `.html` URLs to local `.md`, and local directory links to existing entry files. Include it when adding static pages with document links; add new routes to `tools/tests/test_site_routes.py` and run the link tests after regeneration.

- Concept pages carry their existing PDF citations; `knowledge-map/catalog.html` adds crawlable links to the relevant chapter PDF page and teaching-code candidates. Candidate code is discovery only, not proof of a book claim.
- Pages is hosted under `/RecSys-Industrial-Book/`. A `robots.txt` inside this project path is not the domain-root robots policy. See `docs/discoverability.md` for external links and manual search-console submission; never claim a local change has been deployed or indexed.
- `page_build` 成功后由 `.github/workflows/indexnow.yml` 对比相邻成功构建的 sitemap/文件差异；仅在公开密钥与 sitemap 确认部署后通知 IndexNow。概念卡的简短 description 来自公开策划摘要，AI 引用以已发布 PDF 原页为准。不得把 IndexNow 接收当作收录或 Copilot 引用承诺。

- 课程单元 ID 与原 CLI 命令保持稳定；有 `practice` 的单元检查真实主路径和失败路径，方案单元用 `方案验证` 记录检验方法、反例和验收依据。`overview` 仅显示本地进度，不将单元完成推断为逐概念掌握。
- 知识地图的概念/章节详情提供可复制本地 `ask` 命令；静态网页不运行模型，不读写个人学习状态。修改 `app.js` 时更新 HTML 缓存键并核对本地及 Pages 路由。
- 工程 CLI 的 `--project` 只发现目标项目入口候选，`--domain` 与 `--evidence` 检查用户提供的本地 JSON 契约样本；不得将这些样本当作线上事实或将目标项目资料写入公开仓库。结论仍须追溯目标代码路径和实际运行证据。

## SEO regression checks

- Every public page must have exactly one title of at least 50 characters and one page-specific meta description of 150–160 characters. Aim for 50–60 characters when extending a short title; preserve its subject and use real reading context.
- Use `tools/seo_metadata.py` for generated titles and descriptions. Fix metadata in its generator or public source, never only in generated HTML. Independent pages must not reuse descriptions; changing capitalization or whitespace does not make a description unique.
- After changing public page content, templates or metadata generators, run `python3 tools/check_seo.py` and the SEO tests. Also audit the actual Jekyll output with `python3 tools/check_seo.py --site-dir .recsys-site`; source checks alone cannot detect template fallbacks or truncation.
- Keep the pre-generation, generated-source and rendered-HTML checks in `validate.yml`. The deployed audit must pass before IndexNow notification; scheduled and manual audits compare against the latest successfully published commit. Do not report local checks as deployed fixes or cleared webmaster warnings.

## GEO and bilingual discovery

- `knowledge/geo-questions.json` contains selective, independently written bilingual question navigation. Verify exact PDF pages before changing answers; keep book evidence separate from extended comparisons and engineering checks. Do not copy unverified model-generated claims or expand it into chapter-equivalent summaries.
- `python3 tools/build_geo.py` generates question pages, `_data/geo.json`, static JSON-LD / hreflang and selective links in `llms-full.txt`. Never hand-edit these generated blocks. `build_search_pages.py` and `build_english_pages.py` integrate this step; regenerate the sitemap and language routes after adding question pages or translations.
- JSON-LD and reciprocal hreflang describe actual public content and language pairs. Preserve preview status and independent English pagination. Do not fabricate dates, publishers, ISBNs or claim search indexing / AI citation from local validation. A project-path robots file is not the domain-root policy.
