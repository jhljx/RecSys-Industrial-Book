# RecSys-Industrial-Book

[简体中文](README.md) · [English edition](knowledge-map/en/index.html) · [Knowledge map](knowledge-map/en/map.html) · [Chapter and concept index](knowledge-map/en/catalog.html) · [Read PDFs](knowledge-map/en/reader.html) · [Code](knowledge-map/en/code.html) · [Local Agent](knowledge-map/en/agent.html)

**Recommender Systems: Industrial Architecture and Core Algorithms — an open book and a local learning toolkit.** By Jingxin Liu. For graduate students, recommender-system engineers, architects and researchers with prior machine-learning or recommendation experience.

The English edition covers all 24 released chapter PDFs, including the preface, 223 concept cards and two twelve-week courses. English code explanations cover the 286 public source examples; the English Local Agent guide describes the repository workflows. PDFs remain translation previews awaiting author and technical review. The Chinese edition is the reference for translation review; English PDF citations use their own file page positions.

## AI Agent learning workspace

The released PDFs are authoritative book text. Chapter maps, concept cards and prerequisite graphs provide independently curated navigation. The local Agent connects reading evidence to explanations, exercises, assessment, feedback and delayed review. The static website provides reading and navigation; model calls and personal progress run locally.

| Capability | What you get | Entry |
|---|---|---|
| Book Q&A and follow-up | Answers with released-PDF evidence and scope boundaries; local topic sessions | `ask --session`, `navigate` |
| Search and citations | Discover relevant PDF pages and inspect the original evidence | `search`, `page`, `eval` |
| Learning coach | Questions and next tasks based on your submitted evidence | `coach` |
| Twelve-week courses | Engineering or research route, adjusted to time and feedback | `course start`, `today`, `feedback`, `status` |
| Evidence-based assessment | Deliverables, quiz scores and actual normal/failure-path outputs | `course submit`, `complete` |
| Delayed review | Recall, diagnose an incorrect design, predict a parameter change and transfer to a new setting | `course review`, `next` |
| Graphs and self-checks | Prerequisites and local retrieval, citation and progress checks | `graph`, `self-eval`, `overview` |
| Engineering workflows | Constraint-driven design, code review and evidence-based diagnosis | `design`, `review`, `debug` |
| Chapter-code discovery | Real chapter README/source references, separate from book evidence | `code`, `navigate` |
| Runnable practice | Retrieval merging, vector versions, feature timing and serving fallback | [Four projects](locales/en/templates/README.md) |
| Agent-client integration | Standard Skills for compatible clients | `tools/install_skills.py` |

### Start locally

Use Python 3.10+ and install `pdftotext`. Run from the repository root:

```bash
# Build the ignored local PDF index and check its readiness.
python3 tools/recsys_agent.py index
python3 tools/recsys_agent.py doctor
python3 tools/recsys_agent.py search "Embedding Server version consistency"

# Ask a question, continue the same session and inspect navigation.
python3 tools/recsys_agent.py ask "Why is negative sampling biased in two-tower retrieval?" --session two-tower
python3 tools/recsys_agent.py ask "When does the correction apply?" --session two-tower
python3 tools/recsys_agent.py navigate --session two-tower
python3 tools/recsys_agent.py code "two-tower" --chapter 10
python3 tools/recsys_agent.py code "HNSW"

# Choose a course and supply your time budget and feedback.
python3 tools/recsys_agent.py course list
python3 tools/recsys_agent.py course start new-engineer
python3 tools/recsys_agent.py course today --minutes 90
python3 tools/recsys_agent.py course feedback --message "I need another sampling-bias example; I have 45 minutes"

# Explore a topic, prerequisites and local verification.
python3 tools/recsys_agent.py learn "two-tower" --level beginner --minutes 45
python3 tools/recsys_agent.py graph --course new-engineer --output /tmp/recsys-course.mmd
python3 tools/recsys_agent.py self-eval

# Design, review and diagnose with actual business constraints and evidence.
python3 tools/recsys_agent.py design "online recommendation service" objective=watch_time qps=10000 p99=200ms items=1e8 freshness=5m availability=99.99% cost=bounded
python3 tools/recsys_agent.py review templates/recommendation-pipeline/app.py
python3 tools/recsys_agent.py debug "ranking CTR dropped"

# Install canonical Skills into a compatible client.
python3 tools/install_skills.py --client claude
```

`ask` and `coach` use the configured local model service; use `--model` when needed and `coach --no-model` for local structural checks. CLI command names, unit IDs and evidence schemas remain stable; some CLI output retains the original language. The English website does not change the local retrieval index's source edition. Always verify the cited PDF language and page rather than copying a Chinese page number into an English PDF.

See the [English Local Agent guide](knowledge-map/en/agent.html#start) for setup and commands, and [its learning workflow](knowledge-map/en/agent.html#learning) for assessment, feedback and review. Local indexes and progress are Git-ignored and are not published.

### Visual knowledge map and PDF reader

The [English knowledge map](knowledge-map/en/map.html) organizes the published chapters into five groups, with 223 concept cards, 249 prerequisite edges and a separate map of 134 paper methods. Choose an engineering question, follow prerequisites and open the relevant English chapter or concept evidence. The [static index](knowledge-map/en/catalog.html) supports navigation without JavaScript.

The [English reader](knowledge-map/en/reader.html) offers the same chapter sidebar, previous/next controls and page jump as the Chinese reader. For example, `reader.html#ch20&page=4` opens the English SimCLR discussion. The embedded viewer requests `view=FitH`; browser support varies, so direct PDF links remain available.

Both local `file://` browsing and GitHub Pages under `/RecSys-Industrial-Book/` are supported. Local Markdown links open the repository files; Pages links open themed document pages. The website does not execute models or read/write personal learning evidence.

Start with [two-tower retrieval](locales/en/knowledge/concepts/two-tower.md), [ANN index choice](locales/en/knowledge/concepts/ann-index.md), [feature freshness](locales/en/knowledge/concepts/feature-freshness.md) or [fallback](locales/en/knowledge/concepts/fallback.md). Cards distinguish book evidence from extended guidance.

## Chapter source code as learning context

The [English code explorer](knowledge-map/en/code.html) preserves complete original source and identifiers while adding English descriptions, source entry points and validation status. Locate an example with `code "<method>" --chapter N`, inspect its source/imports and dependency costs, and verify book claims separately against released PDF pages. Discovery does not run a script or prove a method's correctness. Model downloads, GPU requirements and execution costs vary across examples.

The [four runnable projects](locales/en/templates/README.md) connect topics across chapters. `[MOCK]` components are teaching substitutes. The vector-version exercise ranks fixed vectors exactly; it does not implement ANN indexing or train a two-tower model. Production use needs real dependencies, deadlines, overload handling, observability, version consistency, staged release, rollback and capacity checks.

## Learning paths and content updates

Choose the [New Engineer Path](knowledge-map/en/courses.html#new-engineer) for end-to-end engineering or the [Graduate Research Path](knowledge-map/en/courses.html#graduate) for controlled experiments and research comparisons. Each contains twelve stable units with chapter readings, concepts, deliverables, questions and acceptance criteria.

Run actual normal and failure paths for practice units. For design units, supply a comparison method, counterexample/failure condition and acceptance evidence. A submitted score or an existing file does not prove understanding; the Agent must read the evidence. Review is due seven days after completion, and unit completion does not imply mastery of every related concept.

Publication connects chapter PDFs with reading maps, curated concepts and updates to both courses. Builders reject stale translations and incomplete navigation. After public metadata changes, regenerate the map, code pages, English pages, language routes and search index, then run repository tests and the public-boundary check. See the [English translation workflow](docs/internationalization.md).

## Released chapters and current status

The table lists the same released chapter files as the Chinese overview. Chapters 13–14 and other planned chapters are not released separately. The available English PDFs are previews, not author-reviewed translations.

| Chapter | Title | English reader | Reading map |
|---|---|---|---|
| 0 | Preface | [Read PDF](knowledge-map/en/reader.html#ch0&page=1) | [Reading map](locales/en/knowledge/chapters/ch00.md) |
| 1 | Introduction to Recommender Systems | [Read PDF](knowledge-map/en/reader.html#ch1&page=1) | [Reading map](locales/en/knowledge/chapters/ch01.md) |
| 2 | Recommender System Architecture | [Read PDF](knowledge-map/en/reader.html#ch2&page=1) | [Reading map](locales/en/knowledge/chapters/ch02.md) |
| 3 | Evaluation of Recommender Systems | [Read PDF](knowledge-map/en/reader.html#ch3&page=1) | [Reading map](locales/en/knowledge/chapters/ch03.md) |
| 4 | Retrieval and Filtering | [Read PDF](knowledge-map/en/reader.html#ch4&page=1) | [Reading map](locales/en/knowledge/chapters/ch04.md) |
| 5 | Pre-Ranking | [Read PDF](knowledge-map/en/reader.html#ch5&page=1) | [Reading map](locales/en/knowledge/chapters/ch05.md) |
| 6 | Ranking | [Read PDF](knowledge-map/en/reader.html#ch6&page=1) | [Reading map](locales/en/knowledge/chapters/ch06.md) |
| 7 | Reranking | [Read PDF](knowledge-map/en/reader.html#ch7&page=1) | [Reading map](locales/en/knowledge/chapters/ch07.md) |
| 8 | Mixed Ranking | [Read PDF](knowledge-map/en/reader.html#ch8&page=1) | [Reading map](locales/en/knowledge/chapters/ch08.md) |
| 9 | Generative Recommendation | [Read PDF](knowledge-map/en/reader.html#ch9&page=1) | [Reading map](locales/en/knowledge/chapters/ch09.md) |
| 10 | Retrieval Models | [Read PDF](knowledge-map/en/reader.html#ch10&page=1) | [Reading map](locales/en/knowledge/chapters/ch10.md) |
| 11 | Pre-Ranking Models | [Read PDF](knowledge-map/en/reader.html#ch11&page=1) | [Reading map](locales/en/knowledge/chapters/ch11.md) |
| 12 | Ranking Models | [Read PDF](knowledge-map/en/reader.html#ch12&page=1) | [Reading map](locales/en/knowledge/chapters/ch12.md) |
| 15 | Feature Engineering | [Read PDF](knowledge-map/en/reader.html#ch15&page=1) | [Reading map](locales/en/knowledge/chapters/ch15.md) |
| 16 | Offline Services for Recommendation Systems | [Read PDF](knowledge-map/en/reader.html#ch16&page=1) | [Reading map](locales/en/knowledge/chapters/ch16.md) |
| 17 | Online Serving for Recommender Systems | [Read PDF](knowledge-map/en/reader.html#ch17&page=1) | [Reading map](locales/en/knowledge/chapters/ch17.md) |
| 18 | Vector Retrieval Systems | [Read PDF](knowledge-map/en/reader.html#ch18&page=1) | [Reading map](locales/en/knowledge/chapters/ch18.md) |
| 19 | Bias in Recommender Systems | [Read PDF](knowledge-map/en/reader.html#ch19&page=1) | [Reading map](locales/en/knowledge/chapters/ch19.md) |
| 20 | User Interest and Sequence Modeling | [Read PDF](knowledge-map/en/reader.html#ch20&page=1) | [Reading map](locales/en/knowledge/chapters/ch20.md) |
| 22 | Consistency Modeling across Recommendation Stages | [Read PDF](knowledge-map/en/reader.html#ch22&page=1) | [Reading map](locales/en/knowledge/chapters/ch22.md) |
| 23 | Watch-Time Prediction | [Read PDF](knowledge-map/en/reader.html#ch23&page=1) | [Reading map](locales/en/knowledge/chapters/ch23.md) |
| 24 | Personalized Network Parameters | [Read PDF](knowledge-map/en/reader.html#ch24&page=1) | [Reading map](locales/en/knowledge/chapters/ch24.md) |
| 25 | Multi-Task Fusion | [Read PDF](knowledge-map/en/reader.html#ch25&page=1) | [Reading map](locales/en/knowledge/chapters/ch25.md) |
| 28 | Reinforcement Learning Applications in Recommendation | [Read PDF](knowledge-map/en/reader.html#ch28&page=1) | [Reading map](locales/en/knowledge/chapters/ch28.md) |

The table is also the compact chapter outline: system foundations, the recommendation funnel, models, data/serving, bias and frontiers. Each reading map provides the chapter's section-level structure and PDF-page checkpoints. Unreleased chapter plans are not presented as available book content.

## Star history

[![Star History Chart](https://api.star-history.com/chart?repos=jhljx/RecSys-Industrial-Book&type=date&legend=top-left)](https://www.star-history.com/?repos=jhljx%2FRecSys-Industrial-Book&type=date&legend=top-left)

## Author, contribution and reuse

Author: Jingxin Liu. Report errata through [GitHub issues](https://github.com/jhljx/RecSys-Industrial-Book/issues), identifying the edition, PDF filename, PDF page and a reproducible correction. For citations, check [CITATION.cff](CITATION.cff) and the released PDF. The author's social account is shown below.

![Author's Xiaohongshu account](image/social_media.JPG)

The repository uses [CC BY-NC-SA 4.0](LICENSE); check the notice inside each PDF before reuse. Attribute the source and confirm the applicable license and implementation boundaries for code reuse. This public repository contains released PDFs, independently curated navigation, teaching code and Agent tooling; private LaTeX, extracted PDF text and a prose-equivalent Markdown book are not published.

For book claims, cite the relevant English PDF chapter and file page. For implementations, link to the specific code page and separate code demonstrations from book evidence and extended guidance. Model feedback and local learning statistics do not replace online experiments or business telemetry.

English project entry: https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/en/ · Repository: https://github.com/jhljx/RecSys-Industrial-Book
