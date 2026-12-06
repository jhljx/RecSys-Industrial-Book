# English edition and multilingual publication

Local English previews now cover all 24 released PDFs: the complete preface and chapters 1–12, 15–20, 22, 23, 24, 25, and 28, together with translated figure labels, reading maps, all 223 concept cards, and all 24 course units. These are preview translations awaiting author/technical review. Chinese chapter PDFs remain the reference edition. The English interactive knowledge map shows translated content and explicitly labels untranslated destinations. English code explanations and the Local Agent guide cover the public teaching examples and workflows; remaining toolkit documents may still lack translations. Chapter availability is recorded in `editions/manifest.json`; a language-switch destination does not imply that its content has been translated.

## Publication model

- Keep Chinese URLs and chapter IDs stable. English navigation lives under `knowledge-map/en/`; English PDFs live under `editions/en/`.
- `editions/manifest.json` records English titles, translation status, PDF availability, and the SHA-256 of the released Chinese source. Allowed statuses are `not_started`, `preview`, and `reviewed`. Only use `reviewed` after actual author/technical review.
- The website labels Chinese fallbacks explicitly. Do not equate an English title or interface with a translated chapter.
- Translation sources and extracted text stay in ignored local workspaces or the private authoring repository. Publish only translated PDFs and independently written navigation metadata. Do not publish chapter-equivalent Markdown or authoring history.
- English chapters are split from one compiled private volume, preserving continuous printed page numbers and PDF viewer page labels. Front matter uses Roman numerals; body pages start at 1. Chapter PDF physical page positions still start at 1: citations and `#page=N` links use those local positions, not printed volume numbers. English and Chinese pagination remain independent. `pagination` in the edition manifest records the volume PDF interval, printed page interval, and chapter PDF page count.
- A changed Chinese source hash requires deliberate baseline review, including the translation if present. Do not silently refresh the hash and call the translation current.

## Staged work

1. **Pilot:** complete preface translation, English catalog, language entry links, source hashes, and explicit preview status.
2. **Foundations:** chapters 1–3; agree on prose style and terminology before translating formula-heavy chapters.
3. **Recommendation pipeline:** chapters 4–9, with figure labels and cross-references translated and checked.
4. **Models and engineering:** remaining released chapters; verify formulas, notation, tables, citations, code listings, and diagram labels.
5. **Learning toolkit:** translate curated concept cards, courses, code explanations, and Agent help; keep concept and course IDs stable and distinguish book evidence from extended guidance.
6. **Edition release:** author review, bilingual navigation parity, per-language PDF page references, and a compiled English volume once its included chapters are reviewed.

The pilot translates every paragraph of the released preface and retains its copyright notice. Preview labeling and the translation note are editorial additions. This copyright notice and the repository license are not rewritten by the translation workflow.

## Initial terminology

| Chinese | English |
| --- | --- |
| 推荐系统 | recommender system |
| 召回 | candidate retrieval / retrieval |
| 粗排 | pre-ranking |
| 精排 | ranking |
| 重排 | re-ranking |
| 混排 | mixed ranking |
| 双塔模型 | two-tower model |
| 特征工程 | feature engineering |
| 时长预估 | watch-time prediction |
| 多任务融合 | multi-task fusion |
| 链路一致性 | consistency across the recommendation pipeline |

These choices are provisional. Preserve model names and mathematical notation; clarify context-dependent terminology rather than translating identifiers. In particular, watch time describes content consumption; service latency and session duration need different wording.

## GitHub Release downloads

The repository uses separate Chinese (`README.md`) and English (`README.en.md`) entry points with a language switch at the top. Both link to the same bilingual GitHub Release.

`.github/workflows/release-pdfs.yml` watches Chinese PDFs, English PDFs, the edition manifest and the packaging code. It waits for public validation of the exact commit before publication. `tools/build_release_pdfs.py` validates the manifest and source hashes, then packages only the listed public chapter PDFs:

- `chNN.pdf` and `RecSys-Industrial-Book-all-chapters.pdf`: existing Chinese asset names remain stable.
- `chNN.en.pdf` and `RecSys-Industrial-Book-all-chapters.en.pdf`: English chapters and their collected edition.
- `SHA256SUMS.txt`: SHA-256 checksums for every PDF asset.

Release notes include each chapter's translation status. Collected editions concatenate the published chapter files and add chapter bookmarks; they do not reproduce the private full-volume layout. Cite chapter files and their own page positions. Preview status remains unchanged by packaging or publication.

To build assets locally, install `pypdf` in a Python environment and run `python3 tools/build_release_pdfs.py --output /tmp/recsys-pdf-release` with an empty output directory. Building does not publish a release.

## Site verification

```bash
python3 tools/build_english_pages.py
python3 tools/build_search_pages.py
python3 -m unittest discover -s tools/tests -v
python3 tools/check_public_boundary.py
python3 tools/check_seo.py
```

Inspect translated PDFs visually and compare text, formulas, tables, illustrations, references, and copyright notices with the released source. Successful compilation alone does not establish translation accuracy. Local files do not imply a deployed site or a published English edition. Publishing additional English PDFs requires updating their manifest entries and rebuilding the English catalog and sitemap.

## Private authoring and automatic bilingual release

English LaTeX and translated figure sources live in the private Draft repository. The public site receives PDFs and independently curated English navigation documents. Its per-document source hashes detect stale translations.

The private chapter publisher defaults to bilingual preflight. A new chapter's `--prepare --publish` prepares Chinese knowledge, English LaTeX/PDF, its reading map, all concept cards, and both affected course units before public writes. English compilation or completeness failures stop the release. Existing staged chapters use `--prepare-english`; historical backfill supports `--all-released --prepare --compile --publish` through the private English release script. These commands require an available local translation Agent; generated previews still need semantic review.

Language destinations are generated for all current static pages and public Markdown documents. A missing translation opens an English availability page with its original Chinese link. This is route coverage, not completed English content. The interactive atlas and all released chapter PDFs, reading maps, concept cards, and course units have English previews available locally. English code explanations and the Local Agent guide are available. Untranslated supporting documents retain explicit availability routes.

When rebuilding, run `python3 tools/build_language_routes.py` after the English page generator and before the search-page generator. The private publisher performs this sequence automatically. It does not commit, push, or deploy.
