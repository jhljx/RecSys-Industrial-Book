<div align="center" markdown="1">

![Recommender Systems: Industrial Architecture and Core Algorithms — an illustrated open book and AI-native learning workspace](image/readme-banner-comic-04.en.jpg)

# Recommender Systems: Industrial Architecture and Core Algorithms

**Open Book & Recommender System Tutorial · AI-Native Learning Workspace · AI Agent toolkit**


[简体中文](README.md) · **English**

[Read online](https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/en/reader.html) · [Download PDFs](https://github.com/jhljx/RecSys-Industrial-Book/releases/latest) · [Knowledge map](https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/en/map.html) · [Code](https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/en/code.html) · [Local Agent](https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/en/agent.html)

[![GitHub issues](https://badgen.net/github/issues/jhljx/RecSys-Industrial-Book)](https://github.com/jhljx/RecSys-Industrial-Book/issues)
[![GitHub stars](https://img.shields.io/github/stars/jhljx/RecSys-Industrial-Book?style=flat-square)](https://github.com/jhljx/RecSys-Industrial-Book/stargazers)
[![GitHub forks](https://badgen.net/github/forks/jhljx/RecSys-Industrial-Book)](https://github.com/jhljx/RecSys-Industrial-Book/network/members)
[![Clones](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fjhljx%2FRecSys-Industrial-Book%2Ftraffic-stats%2Fclones-badge.json&style=flat-square)](https://github.com/jhljx/RecSys-Industrial-Book/actions/workflows/traffic-stats.yml)
[![PDF downloads](https://img.shields.io/github/downloads/jhljx/RecSys-Industrial-Book/total?style=flat-square&label=PDF%20downloads)](https://github.com/jhljx/RecSys-Industrial-Book/releases)
[![Checks](https://github.com/jhljx/RecSys-Industrial-Book/actions/workflows/validate.yml/badge.svg)](https://github.com/jhljx/RecSys-Industrial-Book/actions/workflows/validate.yml)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey?style=flat-square)](LICENSE)

</div>

Recommender Systems: Industrial Architecture and Core Algorithms is an **open book and hands-on tutorial on industrial recommender systems (industrial recommendation system)**, by **Jingxin Liu (刘京欣)**.

The book starts with the overall architecture of an industrial recommender system and brings together core algorithms and engineering practice to explain how recommendation goals and evaluation translate into a working system. It follows the pipeline through retrieval and filtering, pre-ranking, ranking, reranking and mixed ranking, explaining both the methods used at each stage and how the stages work together. Feature engineering, offline computation, online serving and vector retrieval provide the infrastructure behind that pipeline.

Later chapters explore recommendation bias, user interests and sequence modeling, consistency across pipeline stages, watch-time prediction, personalized network parameters and multi-task fusion, as well as applications of generative recommendation and reinforcement learning. These topics are grounded in practical system problems, helping readers understand when different methods apply and how to balance recommendation quality, computational cost, serving latency and data freshness.

To help readers turn that understanding into practice, the repository also provides a local-first **AI Agent toolkit**, grounded in the released chapter PDFs as its authoritative knowledge source. Readers can use the knowledge map to find relevant material, ask the Agent to retrieve passages with PDF-page citations, explore concepts through follow-up questions, and work through course tasks and code examples. Learning submissions, feedback and scheduled review help consolidate what they have learned.

The book is intended for graduate students, recommendation and algorithm engineers, architects, and technical researchers with a foundation in machine learning or recommender systems. Readers new to the field are encouraged to study the basics of machine learning and deep learning first, then use the book to build their understanding of industrial recommendation systems.

> **Edition status:** English translation previews cover all 28 released chapter PDFs, including the preface, 351 concept cards and 24 course units across two twelve-week courses. English explanations accompany 367 public source examples. The PDFs await author and technical review; Chinese is the translation reference. English and Chinese PDFs have independent page numbers. Planned chapters are not included in downloads.

## Start here

| Your goal | Entry point |
|---|---|
| Read the book | [English reader](knowledge-map/en/reader.html) · [Edition catalog](knowledge-map/en/index.html) |
| Read offline | [PDF downloads](https://github.com/jhljx/RecSys-Industrial-Book/releases/latest) |
| Find a concept or paper | [Knowledge map](knowledge-map/en/map.html) · [Static index](knowledge-map/en/catalog.html) |
| Learn through implementation | [Code explorer](knowledge-map/en/code.html) · [Runnable projects](locales/en/templates/README.md) |
| Follow a learning plan | [Engineering course](knowledge-map/en/courses.html#new-engineer) · [Research course](knowledge-map/en/courses.html#graduate) |
| Ask questions and practice | [Local Agent guide](knowledge-map/en/agent.html#start) |

## Download the PDFs

Get collected editions and individual chapters from [GitHub Releases](https://github.com/jhljx/RecSys-Industrial-Book/releases/latest). `NN` is a two-digit chapter number.

| Format | English | Chinese reference |
|---|---|---|
| Collected released chapters | [Download PDF](https://github.com/jhljx/RecSys-Industrial-Book/releases/latest/download/RecSys-Industrial-Book-all-chapters.en.pdf) | [Download PDF](https://github.com/jhljx/RecSys-Industrial-Book/releases/latest/download/RecSys-Industrial-Book-all-chapters.pdf) |
| Individual chapter | `chNN.en.pdf` | `chNN.pdf` |
| Browse repository PDFs | [English catalog](knowledge-map/en/index.html) | <a href="knowledge-map/reader.html" lang="zh-CN">中文目录</a> |

Collected editions concatenate the released chapters in order and include chapter bookmarks. For citations, use the **language, individual chapter filename and page within that PDF**. Collected-edition page numbers differ. `SHA256SUMS.txt` contains checksums for all PDF assets.

## What the book covers

| Area | Published topics |
|---|---|
| Foundations | System architecture, evaluation and the recommendation pipeline |
| Pipeline stages | Retrieval and filtering, pre-ranking, ranking, reranking, mixed ranking and generative recommendation |
| Models | Retrieval, pre-ranking and ranking models |
| Data and infrastructure | Features, offline services, online serving and vector retrieval |
| Advanced topics | Bias, user interests and sequences, pipeline consistency, watch-time prediction, personalized parameters, multi-objective and multi-scenario modeling, multi-task fusion and reinforcement learning |

The companion map connects 28 chapters, 351 concept cards, 387 prerequisite edges and 192 paper methods. Cards guide reading and cite the PDFs; the chapter PDFs contain the book itself.

## AI Agent toolkit: search, learn, review and practice

The AI-native workflow brings PDFs, independently curated chapter maps, concept dependencies, courses and teaching code into one local Agent toolkit. Use `ask` for evidence-grounded questions and follow-ups, `coach` for learning support, course commands for tasks and review, and `design`, `review` and `debug` for engineering exercises. Standard Agent Skills connect these workflows to compatible clients. The static website provides reading and navigation; the local CLI manages model calls and personal progress. Data handling for model calls depends on your configured provider.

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

### Quick start

Use Python 3.10+ and Poppler (`brew install poppler` on macOS or `sudo apt-get install poppler-utils` on Ubuntu). Reading the website needs no installation. For local tools:

```bash
git clone https://github.com/jhljx/RecSys-Industrial-Book.git
cd RecSys-Industrial-Book

# Build the ignored local PDF index and check its readiness.
python3 tools/recsys_agent.py index
python3 tools/recsys_agent.py doctor
python3 tools/recsys_agent.py search "Embedding Server version consistency"

```

<details>
<summary><strong>More workflows: Q&A, courses and engineering</strong></summary>

```bash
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

</details>

`ask` and `coach` use the configured model service; use `--model` when needed and `coach --no-model` for local structural checks. CLI command names, unit IDs and evidence schemas remain stable; some CLI output retains the original language. The English website does not change the local retrieval index's source edition. Always verify the cited PDF language and page rather than copying a Chinese page number into an English PDF.

See the [English Local Agent guide](knowledge-map/en/agent.html#start) for setup and commands, and [its learning workflow](knowledge-map/en/agent.html#learning) for assessment, feedback and review. Local indexes and progress are Git-ignored and are not published.

### Visual knowledge map and PDF reader

The [English knowledge map](knowledge-map/en/map.html) organizes the published chapters into five groups, with 351 concept cards, 387 prerequisite edges and a separate map of 192 paper methods. Choose an engineering question, follow prerequisites and open the relevant English chapter or concept evidence. The [static index](knowledge-map/en/catalog.html) supports navigation without JavaScript.

The [English reader](knowledge-map/en/reader.html) offers the same chapter sidebar, previous/next controls and page jump as the Chinese reader. For example, `reader.html#ch20&page=4` opens the English SimCLR discussion. The embedded viewer requests `view=FitH`; browser support varies, so direct PDF links remain available.

Both local `file://` browsing and GitHub Pages under `/RecSys-Industrial-Book/` are supported. Local Markdown links open the repository files; Pages links open themed document pages. The website does not execute models or read/write personal learning evidence.

Start with [two-tower retrieval](locales/en/knowledge/concepts/two-tower.md), [ANN index choice](locales/en/knowledge/concepts/ann-index.md), [feature freshness](locales/en/knowledge/concepts/feature-freshness.md) or [fallback](locales/en/knowledge/concepts/fallback.md). Cards distinguish book evidence from extended guidance.

## Chapter source code as learning context

The [English code explorer](knowledge-map/en/code.html) preserves complete original source and identifiers while adding English descriptions, source entry points and validation status. Locate an example with `code "<method>" --chapter N`, inspect its source/imports and dependency costs, and verify book claims separately against released PDF pages. Discovery does not run a script or prove a method's correctness. Model downloads, GPU requirements and execution costs vary across examples.

The [four runnable projects](locales/en/templates/README.md) connect topics across chapters. `[MOCK]` components are teaching substitutes. The vector-version exercise ranks fixed vectors exactly; it does not implement ANN indexing or train a two-tower model. Production use needs real dependencies, deadlines, overload handling, observability, version consistency, staged release, rollback and capacity checks.

## Learning paths and content updates

Choose the [New Engineer Path](knowledge-map/en/courses.html#new-engineer) for end-to-end engineering or the [Graduate Research Path](knowledge-map/en/courses.html#graduate) for controlled experiments and research comparisons. Each contains twelve stable units with chapter readings, concepts, deliverables, questions and acceptance criteria.

Run actual normal and failure paths for practice units. For design units, supply a comparison method, counterexample/failure condition and acceptance evidence. A submitted score or an existing file does not prove understanding; the Agent must read the evidence. Review is due seven days after completion, and unit completion does not imply mastery of every related concept.

Publication connects chapter PDFs with reading maps, curated concepts and updates to both courses. Chapter 21 adds task relationships, scenario adaptation and gradient optimization, together with 30 independent method scripts in five section directories, 36 runnable variants, [CPU teaching examples](knowledge-map/en/code.html#ch21) and [source reading pages](knowledge-map/en/code.html#ch21); its English PDF remains a translation preview. Builders reject stale translations and incomplete navigation. After public metadata changes, regenerate the map, code pages, English pages, language routes and search index, then run repository tests and the public-boundary check. See the [English translation workflow](docs/internationalization.md).

## Released chapter PDFs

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
| 21 | Multi-Objective and Multi-Scenario Modeling | [Read PDF](knowledge-map/en/reader.html#ch21&page=1) | [Reading map](locales/en/knowledge/chapters/ch21.md) |
| 22 | Consistency Modeling across Recommendation Stages | [Read PDF](knowledge-map/en/reader.html#ch22&page=1) | [Reading map](locales/en/knowledge/chapters/ch22.md) |
| 23 | Watch-Time Prediction | [Read PDF](knowledge-map/en/reader.html#ch23&page=1) | [Reading map](locales/en/knowledge/chapters/ch23.md) |
| 24 | Personalized Network Parameters | [Read PDF](knowledge-map/en/reader.html#ch24&page=1) | [Reading map](locales/en/knowledge/chapters/ch24.md) |
| 25 | Multi-Task Fusion | [Read PDF](knowledge-map/en/reader.html#ch25&page=1) | [Reading map](locales/en/knowledge/chapters/ch25.md) |
| 28 | Reinforcement Learning Applications in Recommendation | [Read PDF](knowledge-map/en/reader.html#ch28&page=1) | [Reading map](locales/en/knowledge/chapters/ch28.md) |
| 30 | Reinforcement Learning for Multi-Task Fusion | [Read PDF](knowledge-map/en/reader.html#ch30&page=1) | [Reading map](locales/en/knowledge/chapters/ch30.md) |
| 31 | Session-Level Reinforcement Learning and Hierarchical Decision Making | [Read PDF](knowledge-map/en/reader.html#ch31&page=1) | [Reading map](locales/en/knowledge/chapters/ch31.md) |
| 33 | Exploration and Exploitation | [Read PDF](knowledge-map/en/reader.html#ch33&page=1) | [Reading map](locales/en/knowledge/chapters/ch33.md) |

Each reading map provides the released chapter's section-level structure and PDF-page checkpoints. The publication status and full chapter plan are listed below.

## Current writing progress

<details>
<summary>Show the status of published and planned chapters</summary>

Status follows standalone chapter PDFs in this repository; it does not infer writing progress for unreleased chapters. Available English PDFs remain translation previews awaiting review, with their own pagination.

| Chapters | Coverage | Status |
|---|---|---|
| **1–9** | Overview, architecture, evaluation, retrieval and filtering, pre-ranking, ranking, reranking, mixed ranking and generative recommendation modules | ✅ **Published** |
| **10** | Retrieval models: collaborative filtering, graph retrieval, vector retrieval and two-tower models; 99 PDF pages of detailed coverage | ✅ **Published** |
| **11** | Pre-ranking models: two-tower, multi-tower, distillation and DNN models; 40 PDF pages of detailed coverage | ✅ **Published** |
| **12** | Ranking models: traditional models, deep architectures, loss functions and practice; [released PDF](editions/en/ch12.pdf) | ✅ **Published** |
| **13–14** | No standalone chapter PDFs released yet | 📋 **Not released** |
| **15–18** | Remaining topics in the first volume: feature engineering, offline services, online serving and vector retrieval systems | ✅ **Published** |
| **19** | Recommendation bias: sample selection, user groups, confounding, exposure position and duration | ✅ **Published** |
| **20** | User interests and sequence modeling; [released PDF](editions/en/ch20.pdf) | ✅ **Published** |
| **21** | Multi-Objective and Multi-Scenario Modeling | ✅ **Published** |
| **22** | Consistency modeling across recommendation stages | ✅ **Published** |
| **23** | Watch-time prediction: weighted binary classification, discretized buckets, established methods and generative modeling | ✅ **Published** |
| **24** | Personalized network parameters | ✅ **Published** |
| **25** | Multi-task fusion | ✅ **Published** |
| **26–27** | No standalone chapter PDFs released yet | 📋 **Not released** |
| **28** | Reinforcement learning applications in recommendation | ✅ **Published** |
| **29** | No standalone chapter PDFs released yet | 📋 **Not released** |
| **30** | Reinforcement Learning for Multi-Task Fusion | ✅ **Published** |
| **31** | Session-Level Reinforcement Learning and Hierarchical Decision Making | ✅ **Published** |
| **32** | No standalone chapter PDFs released yet | 📋 **Not released** |
| **33** | Exploration and Exploitation | ✅ **Published** |
| **34–38** | No standalone chapter PDFs released yet | 📋 **Not released** |

</details>

## Full book chapter outline

The outline below matches the Chinese README at chapter, section and subsection level. It includes planned material: chapters 13–14, 26–27 and 29–38 do not yet have standalone public PDFs. Final titles and volume organization are subject to publication. Links on published chapters open the English reader; the preface (chapter 0) is listed in the PDF table above.

### Part 1. Foundations of Recommender Systems

- [**Chapter 1. Introduction to Recommender Systems**](knowledge-map/en/reader.html#ch1&page=1)

    - 1.1 What Is a Recommender System?
    - 1.2 Evolution of Recommender Systems
        - 1.2.1 The Era of Manual Recommendation
        - 1.2.2 The Machine Learning Era
        - 1.2.3 The Deep Learning Era
        - 1.2.4 The Large Model Era
        - 1.2.5 Key Drivers of Recommender System Development
    - 1.3 Core Objectives of Recommender Systems
        - 1.3.1 User Value
        - 1.3.2 Platform Value
        - 1.3.3 Content Ecosystem Value
        - 1.3.4 Core Objectives across Business Scenarios
        - 1.3.5 North Star Metrics
    - 1.4 How Recommender Systems Work
    - 1.5 Challenges in Recommender Systems
        - 1.5.1 Massive Data Volumes
        - 1.5.2 Real-Time Response
        - 1.5.3 Multi-Objective Optimization
        - 1.5.4 Cold Start
    - 1.6 Chapter Summary

- [**Chapter 2. Recommender System Architecture**](knowledge-map/en/reader.html#ch2&page=1)

    - 2.1 Hybrid Recommender System Architectures
    - 2.2 Cascaded Recommender Systems
    - 2.3 Offline and Online Architectures
        - 2.3.1 Offline Architecture
        - 2.3.2 Online Architecture
    - 2.4 Fallback Recommendation Systems
    - 2.5 Creator-Side Recommender Systems
    - 2.6 System Logs and Data
        - 2.6.1 Streaming and Offline Data
        - 2.6.2 Hive and Recommendation Data Warehouses
        - 2.6.3 Core Logs in Recommender Systems
        - 2.6.4 Content Understanding Data from Large Models
    - 2.7 Chapter Summary
    - 2.8 References

- [**Chapter 3. Evaluation of Recommender Systems**](knowledge-map/en/reader.html#ch3&page=1)

    - 3.1 Offline Evaluation Metrics
        - 3.1.1 Classification Metrics
        - 3.1.2 Ranking Metrics
        - 3.1.3 Probability Calibration Metrics
    - 3.2 Online Evaluation Metrics
    - 3.3 A/B Experimentation
        - 3.3.1 Fundamentals of A/B Testing
        - 3.3.2 A/B Testing Platforms
        - 3.3.3 Logging and Data Quality Assurance
        - 3.3.4 A/B Experiment Iteration Workflow
    - 3.4 Monitoring Recommender Systems
    - 3.5 Chapter Summary

### Part 2. Recommendation Pipeline Modules

- [**Chapter 4. Retrieval and Filtering**](knowledge-map/en/reader.html#ch4&page=1)

    - 4.1 Why Retrieval Is Needed
    - 4.2 Multi-Source Retrieval Architecture
    - 4.3 Types of Retrieval Techniques
        - 4.3.1 Collaborative Filtering Retrieval
        - 4.3.2 Content- and Rule-Based Retrieval
        - 4.3.3 Vector Retrieval
        - 4.3.4 Graph-Based Retrieval

    - 4.4 Merging Retrieval Results
    - 4.5 Filtering and Rate Limiting
        - 4.5.1 Where Filtering Fits in the Pipeline
        - 4.5.2 Common Filtering and Rate-Limiting Strategies
        - 4.5.3 Negative Penalties
        - 4.5.4 Evolution of Risk-Control Algorithms
        - 4.5.5 Challenges in Filtering
    - 4.6 Chapter Summary
    - 4.7 References

- [**Chapter 5. Pre-Ranking**](knowledge-map/en/reader.html#ch5&page=1)

    - 5.1 Why Pre-Ranking Is Needed
    - 5.2 Pre-Ranking Models
    - 5.3 Pipeline Consistency Models
    - 5.4 Multi-Objective Fusion in Pre-Ranking
        - 5.4.1 Value-Based Fusion
            - 5.4.1.1 Linear Fusion
            - 5.4.1.2 Multiplicative Fusion
        - 5.4.2 Order-Based Fusion
        - 5.4.3 Combining Values and Order
        - 5.4.4 Automated Fusion and Bayesian Optimization
    - 5.5 Analysis of Multi-Objective Fusion Mechanisms
    - 5.6 Quota Control and Truncation in Pre-Ranking
        - 5.6.1 Quota Control in Pre-Ranking
        - 5.6.2 Volume Guarantees in Pre-Ranking
        - 5.6.3 Truncation in Pre-Ranking
    - 5.7 Candidate Set Optimization in Pre-Ranking
    - 5.8 Chapter Summary
    - 5.9 References

- [**Chapter 6. Ranking**](knowledge-map/en/reader.html#ch6&page=1)

    - 6.1 Ranking Module Architecture
    - 6.2 Ranking Models and LTR Models
    - 6.3 Common Prediction Tasks in Ranking
        - 6.3.1 Watch-Time Prediction
        - 6.3.2 Modeling Sparse Interaction Signals
        - 6.3.3 Sample Weighting
        - 6.3.4 Using Dense Objectives to Support Sparse-Target Learning
        - 6.3.5 Modeling Relationships between Behaviors
    - 6.4 Multi-Objective Fusion in Ranking
        - 6.4.1 Multiplicative Formulas and Shape Analysis
        - 6.4.2 Order Transformations and Shape Analysis
        - 6.4.3 Hyperparameter Optimization for Ranking Formulas
    - 6.5 Traffic Control in Ranking
        - 6.5.1 Cascaded Multi-Objective Fusion and Traffic Control
        - 6.5.2 Multi-Channel Traffic Control
        - 6.5.3 Business Value of Traffic Control
        - 6.5.4 Traffic Control as an Optimization Problem
        - 6.5.5 Volume Guarantees and Forced Insertion in Ranking
    - 6.6 Chapter Summary
    - 6.7 References

- [**Chapter 7. Reranking**](knowledge-map/en/reader.html#ch7&page=1)

    - 7.1 Why Reranking Is Needed
    - 7.2 Reranking Module Architecture
    - 7.3 Sequence Generation
    - 7.4 Sequence Evaluation and Ranking
    - 7.5 Diversity Reranking
        - 7.5.1 MMR Algorithm
        - 7.5.2 DPP Algorithm
        - 7.5.3 SSD Algorithm
    - 7.6 Reranking Postprocessing
    - 7.7 Chapter Summary
    - 7.8 References

- [**Chapter 8. Mixed Ranking**](knowledge-map/en/reader.html#ch8&page=1)

    - 8.1 Mixed Ranking across Business Verticals
    - 8.2 Mixed-Ranking Preprocessing
        - 8.2.1 Score Calibration Methods
        - 8.2.2 Score Normalization
    - 8.3 Sequence Generation
        - 8.3.1 Constraints on Sequence Generation
        - 8.3.2 Pre-Auction and Full-Auction Architectures
    - 8.4 Sequence Ranking
    - 8.5 Sequence Value Evaluation
    - 8.6 Mixed-Ranking Postprocessing and Traffic Control
        - 8.6.1 Load Control
        - 8.6.2 PID Control
        - 8.6.3 Forced Insertion Strategies
        - 8.6.4 Volume Guarantees and Downweighting
    - 8.7 Chapter Summary
    - 8.8 References

- [**Chapter 9. Generative Recommendation**](knowledge-map/en/reader.html#ch9&page=1)

    - 9.1 Overview of Generative Recommendation
    - 9.2 Generative Recommendation Architecture
    - 9.3 Semantic ID Generation
        - 9.3.1 RQ-VAE Algorithm
        - 9.3.2 Practical Engineering Issues with RQ-VAE
        - 9.3.3 RQ-KMeans Algorithm
        - 9.3.4 Other Discrete Tokenization Methods
    - 9.4 Generative Recommendation Models
        - 9.4.1 Transformer Model
        - 9.4.2 Training Objectives for Generative Recommendation
    - 9.5 Item ID Retrieval
    - 9.6 Single-Stage Generative Recommendation Algorithms
        - 9.6.1 DIGER Algorithm
        - 9.6.2 ETEGRec Algorithm
            - 9.6.2.1 Core Framework of ETEGRec
            - 9.6.2.2 Alignment Mechanism in ETEGRec
            - 9.6.2.3 Alternating Optimization in ETEGRec
        - 9.6.3 UniSID Algorithm
    - 9.7 Deployment Issues in Generative Recommendation
    - 9.8 Discussion of Generative Recommendation
    - 9.9 Chapter Summary
    - 9.10 References

### Part 3. Core Recommendation Algorithms

- [**Chapter 10. Retrieval Models**](knowledge-map/en/reader.html#ch10&page=1)

    - 10.1 Collaborative Filtering Retrieval
        - 10.1.1 ItemCF Retrieval
        - 10.1.2 UserCF Retrieval
        - 10.1.3 Online CF Retrieval
            - 10.1.3.1 Overall Engineering Architecture
            - 10.1.3.2 Real-Time Update Workflow
            - 10.1.3.3 Analysis of Online CF Retrieval
        - 10.1.4 Swing Retrieval
            - 10.1.4.1 Swing Similarity Computation
            - 10.1.4.2 Offline Swing Retrieval
            - 10.1.4.3 Online Swing Retrieval
            - 10.1.4.4 Analysis of the Swing Retrieval Model
        - 10.1.5 Matrix Factorization Retrieval
            - 10.1.5.1 Singular Value Decomposition (SVD)
            - 10.1.5.2 Matrix Factorization
        - 10.1.6 Neural CF Retrieval
            - 10.1.6.1 GMF and MLP Models
            - 10.1.6.2 NeuMF Model
            - 10.1.6.3 Training Neural CF Models
        - 10.1.7 Heterogeneous CF Retrieval
    - 10.2 Graph-Based Retrieval
        - 10.2.1 Graph Embedding Retrieval
            - 10.2.1.1 DeepWalk Retrieval
            - 10.2.1.2 Node2Vec Retrieval
            - 10.2.1.3 EGES Retrieval
        - 10.2.2 Graph Neural Network Retrieval
            - 10.2.2.1 GCN Retrieval
            - 10.2.2.2 GAT Retrieval
            - 10.2.2.3 GraphSAGE Retrieval
            - 10.2.2.4 LightGCN Retrieval
            - 10.2.2.5 PinSage Retrieval
            - 10.2.2.6 HybridGNN Retrieval
    - 10.3 Vector Retrieval
        - 10.3.1 YoutubeDNN Retrieval
            - 10.3.1.1 Principles of YouTubeDNN Retrieval
            - 10.3.1.2 Deploying and Applying YouTubeDNN Retrieval
        - 10.3.2 Two-Tower Retrieval
            - 10.3.2.1 Principles of Two-Tower Retrieval
            - 10.3.2.2 Addressing Negative Sampling Bias in Two-Tower Retrieval
            - 10.3.2.3 Trends in Two-Tower Retrieval Models
        - 10.3.3 Vector Retrieval with Pretrained Semantic Models
            - 10.3.3.1 FastText Model
            - 10.3.3.2 BERT Model
            - 10.3.3.3 Sentence-BERT Model
            - 10.3.3.4 SimCSE Model
            - 10.3.3.5 E5 Model
            - 10.3.3.6 The Sentence Transformers Library
    - 10.4 Sequential Retrieval
        - 10.4.1 List2Vec Retrieval
            - 10.4.1.1 Item2Vec Model
            - 10.4.1.2 Principles of List2Vec Retrieval
            - 10.4.1.3 Engineering Implementation of List2Vec Retrieval
        - 10.4.2 RNN-Based Sequential Retrieval
            - 10.4.2.1 GRU4Rec Model
            - 10.4.2.2 Engineering Implementation of RNN Sequential Retrieval
        - 10.4.3 Transformer-Based Sequential Retrieval
            - 10.4.3.1 SASRec Model
            - 10.4.3.2 BERT4Rec Model
            - 10.4.3.3 Engineering Implementation of Transformer Sequential Retrieval
        - 10.4.4 SDM Retrieval
            - 10.4.4.1 Principles of SDM Retrieval
            - 10.4.4.2 Training and Deploying SDM Retrieval
        - 10.4.5 Contrastive Learning for Sequential Retrieval
            - 10.4.5.1 CL4SRec Retrieval
            - 10.4.5.2 ICSRec Retrieval
            - 10.4.5.3 Practical Deployment of Contrastive Sequential Retrieval
    - 10.5 Multi-Interest Retrieval
        - 10.5.1 MIND Retrieval
            - 10.5.1.1 Dynamic Routing
            - 10.5.1.2 Label-Aware Attention
            - 10.5.1.3 Deploying MIND Retrieval
        - 10.5.2 ComiRec Retrieval
        - 10.5.3 REMI Retrieval
    - 10.6 Other Retrieval Models
        - 10.6.1 PDN Retrieval
            - 10.6.1.1 Principles of PDN Retrieval
            - 10.6.1.2 Deploying PDN Retrieval
        - 10.6.2 TDM Retrieval
            - 10.6.2.1 Limitations of Hierarchical Softmax
            - 10.6.2.2 Tree Models in TDM Retrieval
            - 10.6.2.3 Deep Models in TDM Retrieval
            - 10.6.2.4 Tree Construction and Learning in TDM
            - 10.6.2.5 Deploying TDM Retrieval
    - 10.7 Practical Deployment of Retrieval Models
    - 10.8 Chapter Summary
    - 10.9 References

- [**Chapter 11. Pre-Ranking Models**](knowledge-map/en/reader.html#ch11&page=1)

    - 11.1 Two-Tower Models
        - 11.1.1 DSSM Model
        - 11.1.2 TDSSM Model
        - 11.1.3 DSSM + Transformer Model
        - 11.1.4 DAT Model
            - 11.1.4.1 Enhanced Two-Tower Architecture
            - 11.1.4.2 Adaptive Imitation Mechanism
            - 11.1.4.3 Category Alignment Loss
            - 11.1.4.4 Training Objectives of DAT
            - 11.1.4.5 Industrial Value of DAT
    - 11.2 Multi-Tower Models
        - 11.2.1 MV-DSSM Model
        - 11.2.2 DSSM + FM Model
        - 11.2.3 Multi-Tower Models for Delayed Feedback
            - 11.2.3.1 Delayed Feedback Modeling with Real-Time Data Streams
            - 11.2.3.2 Delayed Feedback Modeling with Offline Data Streams
            - 11.2.3.3 Comparing Real-Time and Offline Training
        - 11.2.4 Multi-Tower Models with Cross Features
    - 11.3 Distillation Models for Pre-Ranking
        - 11.3.1 Teacher-Student Model
            - 11.3.1.1 Explicit Knowledge Distillation
            - 11.3.1.2 Implicit Knowledge Distillation
        - 11.3.2 Rocket Launching Model
        - 11.3.3 PFD Model
    - 11.4 DNN Models for Pre-Ranking
        - 11.4.1 Two-Tower DNN Models
        - 11.4.2 COLD Model
        - 11.4.3 FSCD Model
        - 11.4.4 IntTower Model
            - 11.4.4.1 Light-SE Module
            - 11.4.4.2 FE-Block Model
            - 11.4.4.3 CIR Module
            - 11.4.4.4 Training IntTower
    - 11.5 Multi-Interest Modeling for Pre-Ranking
        - 11.5.1 MVKE Model
        - 11.5.2 HIT Model
            - 11.5.2.1 Coarse-Grained Generation Module
            - 11.5.2.2 Fine-Grained Matching Module
            - 11.5.2.3 Optimization Objectives of HIT
    - 11.6 Practical Case Studies of Pre-Ranking Models
    - 11.7 Discussion of Pre-Ranking Practice
    - 11.8 Chapter Summary
    - 11.9 References

- [**Chapter 12. Ranking Models**](knowledge-map/en/reader.html#ch12&page=1)

    - 12.1 Evolution of Ranking Models
        - 12.1.1 The Machine Learning Era
        - 12.1.2 The Deep Learning Era
        - 12.1.3 The Multi-Task and Multi-Objective Optimization Era
        - 12.1.4 The Era of Large Recommendation Models
    - 12.2 Core Technical Challenges in Ranking Models
        - 12.2.1 Feature Selection and Representation
        - 12.2.2 Model Architecture Design
        - 12.2.3 Training and Optimization
    - 12.3 Traditional Ranking Models
        - 12.3.1 Logistic Regression (LR)
        - 12.3.2 Gradient-Boosted Decision Trees (GBDT)
        - 12.3.3 Factorization Machines (FM)
        - 12.3.4 Field-Aware Factorization Machines (FFM)
    - 12.4 Fundamental Architectures of Deep Ranking Models
        - 12.4.1 Combining Explicit Feature Interactions and Deep Representations
            - 12.4.1.1 Wide & Deep Model
            - 12.4.1.2 PNN Model
            - 12.4.1.3 DeepFM Model
            - 12.4.1.4 xDeepFM Model
            - 12.4.1.5 DLRM Model
            - 12.4.1.6 DeepMCP Model
            - 12.4.1.7 DFN Model
        - 12.4.2 Architectures for Multi-Task Learning
            - 12.4.2.1 MMoE Model
            - 12.4.2.2 CGC and PLE Models
            - 12.4.2.3 Summary and Discussion of Multi-Task Learning Architectures
                - 12.4.2.3.1 Gating Network Training Issues and Expert Degeneration
                - 12.4.2.3.2 Redesigning MMoE Gating
                - 12.4.2.3.3 Further Improvements to MMoE
        - 12.4.3 Unified Transformer-Based Architectures
            - 12.4.3.1 Basic Transformer Architecture
            - 12.4.3.2 Self-Attention, Multi-Head Attention and Target Attention
            - 12.4.3.3 Masked Self-Attention, Transformer Encoders and Decoders
            - 12.4.3.4 Positional Encoding and RoPE
            - 12.4.3.5 Attention Improvements: Sparse Attention and FlashAttention
            - 12.4.3.6 Transformers for Feature Interaction in Ranking
            - 12.4.3.7 Combining Transformers and MoE
            - 12.4.3.8 DeepSeekMoE: Fine-Grained and Shared Experts
            - 12.4.3.9 Design and Discussion of Unified Transformer Ranking Architectures
    - 12.5 Prediction Objectives and Loss Functions for Ranking
        - 12.5.1 Pointwise Loss
        - 12.5.2 Pairwise Loss
        - 12.5.3 Listwise Loss
        - 12.5.4 Combining Loss Functions and Comparing Them in Practice
    - 12.6 Practical Case Studies of Ranking Models
    - 12.7 Discussion of Ranking Practice
    - 12.8 Chapter Summary
    - 12.9 References

- **Chapter 13. Learning-to-Rank Models** — In progress

    - 13.1 Overview of LTR Models
        - 13.1.1 Definition of LTR Models
    - 13.2 Set Optimization Modeling
        - 13.2.1 Deep Set Model
        - 13.2.2 Set Transformer Model
    - 13.3 Chapter Summary

- **Chapter 14. Reranking and Mixed-Ranking Models** — In progress

    - 14.1 Sequence Generation Models
        - 14.1.1 PointerNet Model
        - 14.1.2 Seq2Slate Model
        - 14.1.3 PRM Model
    - 14.2 Sequence Evaluation Models
    - 14.3 Chapter Summary
    - 14.4 References

### Part 4. Engineering Practice

- [**Chapter 15. Feature Engineering**](knowledge-map/en/reader.html#ch15&page=1)

    - 15.1 Feature Taxonomy
        - 15.1.1 User Features
        - 15.1.2 Item Features
        - 15.1.3 Context Features
        - 15.1.4 Behavioral Features
        - 15.1.5 Multimodal Features
    - 15.2 Feature Representation
        - 15.2.1 Forms of Feature Representation
        - 15.2.2 Industrial Design of Feature Systems
        - 15.2.3 The Role of Embedding Representations
        - 15.2.4 From Feature Engineering to Representation Learning
    - 15.3 Behavioral Statistics and User Profiles
    - 15.4 Real-Time Features
    - 15.5 Feature Interaction Modeling
        - 15.5.1 DCN
        - 15.5.2 DCN-V2
        - 15.5.3 AutoInt
        - 15.5.4 FiBiNet
        - 15.5.5 AFN
        - 15.5.6 FED
        - 15.5.7 CAN
        - 15.5.8 FINT
        - 15.5.9 GDCN
        - 15.5.10 IPA
        - 15.5.11 Discussion of Feature Interaction Modeling
    - 15.6 Feature Selection Modeling
        - 15.6.1 Feature Importance
        - 15.6.2 Feature Redundancy
        - 15.6.3 Feature Cost
        - 15.6.4 Feature Quality
        - 15.6.5 Data Drift
        - 15.6.6 Feature Leakage
        - 15.6.7 Feature Governance
    - 15.7 Chapter Summary
    - 15.8 References

- [**Chapter 16. Offline Services for Recommendation Systems**](knowledge-map/en/reader.html#ch16&page=1)

    - 16.1 Training Sample Stream Services
        - 16.1.1 Sample Streams for Standard Tasks
            - 16.1.1.1 Feature Preprocessing Consumers
            - 16.1.1.2 Label Update Rules
            - 16.1.1.3 Waiting Windows and Duplicate Delivery
            - 16.1.1.4 Per-Item Joining, Filtering and Cleanup
            - 16.1.1.5 Optimizing Conventional Sample Streams with Flink
        - 16.1.2 Cascaded Sample Streams across the Full Pipeline
        - 16.1.3 Session Sample Streams
        - 16.1.4 Non-Real-Time Sample Streams
    - 16.2 Reinforcement Learning Sample Streams
        - 16.2.1 Joining RL Samples with Redis
            - 16.2.1.1 Storing and Retrieving User Feedback
            - 16.2.1.2 Adaptive Waiting Windows
            - 16.2.1.3 Joining State Transitions
            - 16.2.1.4 Filtering and Producing Samples
        - 16.2.2 Optimizing RL Sample Streams with Flink
            - 16.2.2.1 From Manual State Handling to Framework-Managed State
            - 16.2.2.2 Event Time and Watermarks
            - 16.2.2.3 Implementing RL Sample Joins in Flink
        - 16.2.3 Extending RL Data Streams for Long-Sequence Models
    - 16.3 User Behavior Log Parsing Services
        - 16.3.1 Short-Term Interest Sequence Services
        - 16.3.2 Long-Term Interest Sequence Services
    - 16.4 Statistical Feature Production Services
        - 16.4.1 Producing User-Side Count Features
        - 16.4.2 Producing Item-Side Count Features
        - 16.4.3 Index Updates Triggered by Count Changes
    - 16.5 Item Content Understanding Services
        - 16.5.1 Content Embedding Consumers
        - 16.5.2 Multimodal Model Inference RPC Services
    - 16.6 Item Index Feature Services
        - 16.6.1 Offline Runner Services
        - 16.6.2 Batch Forward Index Updates
        - 16.6.3 Batch Inverted Index Updates
        - 16.6.4 Real-Time Index Updates
    - 16.7 Graph Storage Services
        - 16.7.1 Graph Construction and Online Queries
        - 16.7.2 Selecting a Graph Database
        - 16.7.3 Exposing a Graph Database as an Online Service
    - 16.8 Offline Training Jobs
        - 16.8.1 Kafka Sample Streams and Data Processing
        - 16.8.2 Distributed Training Frameworks and Job Execution
        - 16.8.3 Synchronous Data Parallelism and Gradient Communication
        - 16.8.4 Parameter Servers and Sparse Parameters
        - 16.8.5 Streaming Model Checkpoints, Evaluation and Online Updates
        - 16.8.6 Mixed Precision, Anomalous Metrics and Failure Rollback
    - 16.9 Chapter Summary
    - 16.10 References

- [**Chapter 17. Online Serving for Recommender Systems**](knowledge-map/en/reader.html#ch17&page=1)

    - 17.1 Online Inference Architecture
        - 17.1.1 Request Processing across the Full Pipeline
        - 17.1.2 RPC Calls, Rate Limiting, Circuit Breakers and Fallbacks
        - 17.1.3 Allocating Timeout Budgets
        - 17.1.4 Service Versioning and Canary Releases
        - 17.1.5 Performance and Capacity Planning
    - 17.2 Service Monitoring and Reliability Management
    - 17.3 User-Side Services
        - 17.3.1 User Info Service
        - 17.3.2 Online Services for Long-Term User Interests
        - 17.3.3 Nearline Services
    - 17.4 Recommendation Cache Services
        - 17.4.1 Recommendation Result Caching
        - 17.4.2 Preload Caching
        - 17.4.3 Browse Set Caching
        - 17.4.4 Cache Invalidation
    - 17.5 Online Index Services
        - 17.5.1 Online Forward Index Services
        - 17.5.2 Online Inverted Index Services
    - 17.6 Online Model Services
        - 17.6.1 Embedding Server Service
            - 17.6.1.1 Aligning Model Weight and Embedding Versions
            - 17.6.1.2 Fallback Handling for Cold-Start IDs
            - 17.6.1.3 Batch Query Optimization and Hot Updates
        - 17.6.2 Feature Extraction Services
        - 17.6.3 TensorRT Online Inference Services
        - 17.6.4 General Inference Optimization Techniques
            - 17.6.4.1 Dynamic Batching
            - 17.6.4.2 Operator Fusion, Graph Optimization and FlashAttention
            - 17.6.4.3 Quantization and Knowledge Distillation
            - 17.6.4.4 Co-Locating Multiple Models
        - 17.6.5 Integrated Online and Offline Architecture for Two-Tower Models
        - 17.6.6 Integrated Online and Offline Architecture for DNN Ranking Models
        - 17.6.7 Consistency between Training and Online Serving
    - 17.7 Chapter Summary

- [**Chapter 18. Vector Retrieval Systems**](knowledge-map/en/reader.html#ch18&page=1)

    - 18.1 Overview of ANN
    - 18.2 Tree-Based ANN
        - 18.2.1 KD Trees
        - 18.2.2 Ball Trees
        - 18.2.3 Random Projection Trees
    - 18.3 Locality-Sensitive Hashing (LSH)
        - 18.3.1 MinHash
        - 18.3.2 SimHash
        - 18.3.3 LSH Banding
    - 18.4 Product Quantization (PQ)
        - 18.4.1 Distance Computation: SDC and ADC
        - 18.4.2 The IVFADC Framework
        - 18.4.3 PQ Implementation in Faiss
    - 18.5 HNSW
        - 18.5.1 HNSW Graph Construction
        - 18.5.2 HNSW Query Processing
        - 18.5.3 HNSW Complexity and Hyperparameter Analysis
        - 18.5.4 HNSW Implementation in Faiss
    - 18.6 Vector Retrieval Tools
    - 18.7 Vector Retrieval System Architecture
    - 18.8 Chapter Summary
    - 18.9 References

### Part 5. Advanced Topics in Recommendation

- [**Chapter 19. Bias in Recommender Systems**](knowledge-map/en/reader.html#ch19&page=1)

    - 19.1 Overview of Bias in Recommendation
    - 19.2 Sample Selection Bias
    - 19.3 User Group Bias
    - 19.4 Confounding Bias
    - 19.5 Exposure Position Bias
    - 19.6 Duration Bias
    - 19.7 Popularity Bias
    - 19.8 Sample Joining Bias
    - 19.9 Industrial Practice
    - 19.10 Comprehensive Management of Recommendation Bias
    - 19.11 Chapter Summary
    - 19.12 References

- [**Chapter 20. User Interest and Sequence Modeling**](knowledge-map/en/reader.html#ch20&page=1)

    - 20.1 Contrastive Learning for User Behavior Sequences
        - 20.1.1 InfoNCE Contrastive Learning
        - 20.1.2 SimCLR Contrastive Learning
        - 20.1.3 MoCo Contrastive Learning
        - 20.1.4 SimSiam Contrastive Learning
        - 20.1.5 Contrastive Modeling with Positive and Negative Feedback Sequences
        - 20.1.6 Contrastive Modeling with Augmented Behavior Sequences
    - 20.2 Attention-Based User Behavior Sequence Modeling
        - 20.2.1 DIN Model
        - 20.2.2 DIEN Model
        - 20.2.3 DSIN Model
        - 20.2.4 BST Model
        - 20.2.5 TIN Model
        - 20.2.6 Challenges and Solutions in Attention-Based Sequence Modeling
    - 20.3 Memory-Based User Behavior Sequence Modeling
        - 20.3.1 MIMN Model
        - 20.3.2 LMN Model
    - 20.4 Retrieval-Based User Behavior Sequence Modeling
        - 20.4.1 SIM Model
        - 20.4.2 TWIN Model
        - 20.4.3 TWIN-V2 Model
        - 20.4.4 MIRRN Model
        - 20.4.5 FIM Model
        - 20.4.6 LCN Model
        - 20.4.7 Further Applications of LCN
    - 20.5 Hash-Based User Behavior Sequence Modeling
        - 20.5.1 Reformer Model
        - 20.5.2 ETA and ETA-NET Models
            - 20.5.2.1 The Computational Bottleneck of Standard Target Attention
            - 20.5.2.2 ETA: SimHash-Based Target-Aware Behavior Retrieval
            - 20.5.2.3 ETA-Net: Long-Sequence Modeling for Industrial Deployment
        - 20.5.3 SDIM Model
    - 20.6 Multimodal User Behavior Sequence Modeling
        - 20.6.1 Multimodal SIM Model
        - 20.6.2 PSRQ Model
        - 20.6.3 MISS Model
        - 20.6.4 MUSE Model
    - 20.7 Temporal Graph-Based User Behavior Sequence Modeling
        - 20.7.1 DisenCTR Model
        - 20.7.2 CoFARS Model
    - 20.8 Chapter Summary
    - 20.9 References

- [**Chapter 21. Multi-Objective and Multi-Scenario Modeling**](knowledge-map/en/reader.html#ch21&page=1)

    - 21.1 Multi-Objective Modeling
        - 21.1.1 SNR Model
        - 21.1.2 ESMM Model
        - 21.1.3 ESCM$^2$ Model
        - 21.1.4 DCMT Model
        - 21.1.5 AdaTT Model
        - 21.1.6 STEM Model
        - 21.1.7 HoME Model
    - 21.2 Multi-Objective Awareness and Task Relationship Modeling
        - 21.2.1 DMT Model
        - 21.2.2 AITM Model
        - 21.2.3 ResFlow Model
        - 21.2.4 Multi-Objective-Aware Attention Modeling
    - 21.3 Multi-Scenario Modeling
        - 21.3.1 HMoE Model
        - 21.3.2 STAR Model
        - 21.3.3 AFT Model
        - 21.3.4 SASS Model
        - 21.3.5 HierRec Model
        - 21.3.6 MLoRA Model
        - 21.3.7 MultiLoRA Model
        - 21.3.8 ADS Model
            - 21.3.8.1 Personalized Sequence Representation Generation (PSRG)
            - 21.3.8.2 Personalized Candidate Representation Generation (PCRG)
            - 21.3.8.3 Target-Aware Attention and CTR Prediction
    - 21.4 Joint Multi-Scenario and Multi-Task Modeling
        - 21.4.1 M2M Model
        - 21.4.2 AESM$^2$ Model
        - 21.4.3 HiNet Model
        - 21.4.4 M$^3$oE Model
        - 21.4.5 MMFI Model
    - 21.5 Multi-Task Optimization and Gradient Conflicts
        - 21.5.1 Balancing Task Loss Weights
            - 21.5.1.1 Uncertainty Weighting Algorithm
            - 21.5.1.2 GradNorm Algorithm
            - 21.5.1.3 FAMO Algorithm
        - 21.5.2 Optimizing Multi-Task Gradient Conflicts
            - 21.5.2.1 MGDA Algorithm
            - 21.5.2.2 PCGrad Algorithm
            - 21.5.2.3 CAGrad Algorithm
    - 21.6 Chapter Summary
    - 21.7 References

- [**Chapter 22. Consistency Modeling across Recommendation Stages**](knowledge-map/en/reader.html#ch22&page=1)

    - 22.1 Pipeline Consistency Models for Pre-Ranking
        - 22.1.1 Sample Selection Bias in Pre-Ranking Models
        - 22.1.2 Reconstructing Pre-Ranking Objectives and Modeling Cross-Stage Samples
            - 22.1.2.1 ECMM Model
            - 22.1.2.2 ASMOL Model
        - 22.1.3 Preference Consistency Optimization for Downstream Ranking
            - 22.1.3.1 COPR Model
            - 22.1.3.2 GRACE Model
        - 22.1.4 Cross-Stage Coordination of Models and Samples
            - 22.1.4.1 RankTower Model
            - 22.1.4.2 HCCP Model
        - 22.1.5 Coordinating Online Capabilities and Joint Multi-Stage Optimization
            - 22.1.5.1 CS3 Model
            - 22.1.5.2 UniRec Model
    - 22.2 Industrial Practice of Pre-Ranking Pipeline Consistency Models
    - 22.3 Industrial Practice of Retrieval Pipeline Consistency Models
    - 22.4 Chapter Summary
    - 22.5 References

- [**Chapter 23. Watch-Time Prediction**](knowledge-map/en/reader.html#ch23&page=1)

    - 23.1 Threshold-Based Watch-Time Modeling
        - 23.1.1 Duration-Aware Watch-Time Thresholds
        - 23.1.2 Ratio-Based Duration-Aware Watch-Time Thresholds
        - 23.1.3 Empirical Thresholds Based on Content-Duration Buckets
        - 23.1.4 Joint Modeling of Multiple Watch-Time Thresholds
        - 23.1.5 Implementation Examples of Threshold-Based Watch-Time Prediction
        - 23.1.6 Summary of Threshold-Based Watch-Time Modeling
    - 23.2 Watch-Time Modeling with Weighted Binary Classification
        - 23.2.1 Principles of Weighted LR and Recovering Watch Time
        - 23.2.2 Comparing Weighted LR with Direct Watch-Time Regression
    - 23.3 Watch-Time Modeling with Discrete Buckets
        - 23.3.1 One-Hot and Gaussian Soft-Label Watch-Time Modeling
        - 23.3.2 Adaptive Watch-Time Buckets and Quantile Soft Labels
    - 23.4 Established Methods for Watch-Time Prediction
        - 23.4.1 D2Q Algorithm
        - 23.4.2 DVR Algorithm
        - 23.4.3 D2CO Algorithm
        - 23.4.4 OR Algorithm
        - 23.4.5 CREAD Algorithm
        - 23.4.6 TPM Algorithm
        - 23.4.7 EGMN Algorithm
    - 23.5 Generative Watch-Time Prediction
        - 23.5.1 GR Algorithm
        - 23.5.2 FlowTime Algorithm
    - 23.6 Industrial Practice in Watch-Time Prediction
        - 23.6.1 Threshold-Based Watch-Time Labels
        - 23.6.2 Progressive Bucketing and Distributional Watch-Time Labels
        - 23.6.3 Data Analysis for Watch-Time Label Design
        - 23.6.4 Long-Tailed Distributions and Anomalous Watch Times
        - 23.6.5 Joint Modeling of Multiple Watch-Time Signals
        - 23.6.6 From Point Predictions to Distributional Modeling
        - 23.6.7 Continuous Iteration and Practical Lessons in Watch-Time Prediction
    - 23.7 Chapter Summary
    - 23.8 References

- [**Chapter 24. Personalized Network Parameters**](knowledge-map/en/reader.html#ch24&page=1)

    - 24.1 POSO Model
        - 24.1.1 Problem Background and Core Idea
        - 24.1.2 POSO Module Design
            - 24.1.2.1 POSO (MLP) Module
            - 24.1.2.2 POSO (MHA) Module
            - 24.1.2.3 POSO (MMoE) Module
        - 24.1.3 Applying POSO to Cold-Start Scenarios
    - 24.2 APG Model
        - 24.2.1 Original APG and Conditioning Design
        - 24.2.2 Efficient APG Architecture and Complexity Optimization
    - 24.3 PEPNet Model
        - 24.3.1 Gated Neural Units
        - 24.3.2 Embedding Personalized Network (EPNet)
        - 24.3.3 Parameter Personalized Network (PPNet)
        - 24.3.4 Industrial Deployment and Engineering Optimization
    - 24.4 APPNet Model
        - 24.4.1 Automatic Feature Partitioning (AFP)
            - 24.4.1.1 Feature-Wise AFP Module
            - 24.4.1.2 Bit-Wise AFP Module
        - 24.4.2 Parameter Personalized Network (PPNet)
        - 24.4.3 Entire-Space Multi-Task Learning Objective
    - 24.5 Chapter Summary
    - 24.6 References

- [**Chapter 25. Multi-Task Fusion**](knowledge-map/en/reader.html#ch25&page=1)

    - 25.1 Overview of Multi-Task Fusion
    - 25.2 Hand-Designed Fusion Methods
        - 25.2.1 Weighted Fusion of Predicted Values
        - 25.2.2 Rank-Position-Based Fusion
        - 25.2.3 Hybrid Value-and-Rank Fusion
    - 25.3 Automated Parameter Optimization
        - 25.3.1 Grid Search and Random Search
        - 25.3.2 Bayesian Optimization with Surrogate Models
        - 25.3.3 Cross-Entropy Methods with Sampling Distribution Updates
        - 25.3.4 Scope and Limitations of Automated Optimization
    - 25.4 Learning Fusion Weights
        - 25.4.1 Making Global Fusion Parameters Learnable
        - 25.4.2 Context-Dependent Dynamic Weight Generation
        - 25.4.3 Constraints and Training Strategies for Dynamic Weights
    - 25.5 Learning-to-Rank Model Fusion
        - 25.5.1 Constructing Inputs and Supervision for Fusion Models
    - 25.6 End-to-End Multi-Objective Fusion Models
        - 25.6.1 IntEL Model
        - 25.6.2 UMRE Model
        - 25.6.3 EMER Model
        - 25.6.4 HarmonRank Model
    - 25.7 Industrial Practice and Future Directions in Multi-Task Fusion
    - 25.8 Chapter Summary
    - 25.9 References

- **Chapter 26. Long-Term Value Modeling** — Not released

    - 26.1 Defining Long-Term Value
        - 26.1.1 Delayed Reward
        - 26.1.2 Lifetime Value
    - 26.2 Methods for Long-Term Value Modeling
    - 26.3 User Retention Optimization
    - 26.4 Chapter Summary

- **Chapter 27. Causal Recommendation** — Not released

    - 27.1 Motivation for Causal Modeling
    - 27.2 Recommendation Bias and Causality
    - 27.3 Causal Graphs
    - 27.4 IPW
    - 27.5 Doubly Robust
    - 27.6 Counterfactual Learning
    - 27.7 OPE
    - 27.8 Correcting Popularity Bias
        - 27.8.1 DICE
        - 27.8.2 MACR
    - 27.9 Uplift Model
    - 27.10 Chapter Summary

### Part 6. Reinforcement Learning for Recommendation

- [**Chapter 28. Reinforcement Learning Applications in Recommendation**](knowledge-map/en/reader.html#ch28&page=1)

    - 28.1 Traffic Allocation and Control
    - 28.2 Optimizing Traffic Degradation
    - 28.3 Multi-Task Fusion
    - 28.4 Session-Level Recommendation Optimization
    - 28.5 Hierarchical Decision-Making
    - 28.6 Sequence Generation Optimization
    - 28.7 Personalized Exploration
    - 28.8 Discussion of Reinforcement Learning for Recommendation
    - 28.9 Challenges in Reinforcement Learning for Recommendation
    - 28.10 Chapter Summary

- **Chapter 29. Reinforcement Learning for Traffic Control** — Not released

    - 29.1 Load Control
    - 29.2 Advertising Traffic Control
    - 29.3 Live-Streaming Traffic Control
    - 29.4 Optimizing Degraded Traffic
    - 29.5 Chapter Summary

- [**Chapter 30. Reinforcement Learning for Multi-Task Fusion**](knowledge-map/en/reader.html#ch30&page=1)

    - 30.1 Modeling RL-Based Multi-Objective Fusion
        - 30.1.1 MDP Modeling of Multi-Task Fusion
        - 30.1.2 Designing State and Action Spaces
    - 30.2 Multi-Objective Reward Design
        - 30.2.1 Rewards for Immediate Feedback and Long-Term Value
        - 30.2.2 Multi-Objective Reward Scalarization
        - 30.2.3 Sparse Feedback and Reward Credit Assignment
    - 30.3 Reinforcement Learning Methods for Multi-Task Fusion
        - 30.3.1 The BatchRL-MTF Model
        - 30.3.2 The RMTL Model
        - 30.3.3 The RLUR Model
        - 30.3.4 The TSCAC Model
        - 30.3.5 The xMTF Model
    - 30.4 Multi-Objective Pareto Optimization
        - 30.4.1 Multi-Objective Optimization and Pareto Optimality
        - 30.4.2 The PAPERec Model
        - 30.4.3 The Pantheon Model
    - 30.5 Personalized Fusion through Policy Optimization
        - 30.5.1 The SMORL Model
        - 30.5.2 The GRADE Model
    - 30.6 Extending Fusion to Multi-Stage Reinforcement Learning
        - 30.6.1 The UNEX-RL Model
    - 30.7 Industrial Practice and Future Directions
    - 30.8 Chapter Summary
    - 30.9 Bibliography

- [**Chapter 31. Session-Level Reinforcement Learning and Hierarchical Decision Making**](knowledge-map/en/reader.html#ch31&page=1)

    - 31.1 Modeling Decisions Within a Session
        - 31.1.1 Session Interactions and Decision Objectives
        - 31.1.2 Modeling Session Decisions as an MDP
        - 31.1.3 Action Granularity and User Feedback
    - 31.2 Optimizing Reinforcement Learning Policies Within a Session
        - 31.2.1 DEERS
        - 31.2.2 LIRD
        - 31.2.3 DeepPage
        - 31.2.4 SlateQ
        - 31.2.5 BCD4Rec
        - 31.2.6 GeMS
        - 31.2.7 SlateWolpertinger
        - 31.2.8 RecoMind
    - 31.3 Optimizing Long-Term Returns and Retention Across Sessions
        - 31.3.1 SHPI
        - 31.3.2 HAC
        - 31.3.3 DT4IER
        - 31.3.4 UOEP
    - 31.4 Hierarchical Reinforcement Learning and Decisions Across Time Scales
        - 31.4.1 Modeling Hierarchical Decisions
        - 31.4.2 MOOC-HRL
        - 31.4.3 MaHRL
        - 31.4.4 HRL-Rec
        - 31.4.5 NSI-HRL
        - 31.4.6 HRL-PRP
        - 31.4.7 HiFI
    - 31.5 Industrial Practice
    - 31.6 Chapter Summary
    - 31.7 Bibliography

- **Chapter 32. Reinforcement Learning for Reranking and Mixed Ranking** — Not released

    - 32.1 DPO, GRPO, DAPO, GSPO
    - 32.2 RL Re-ranking
    - 32.3 RL Mixed Ranking
    - 32.4 Sequence Generation Optimization
    - 32.5 Optimizing Mixed Ranking across Business Verticals
    - 32.6 Chapter Summary

- [**Chapter 33. Exploration and Exploitation**](knowledge-map/en/reader.html#ch33&page=1)

    - 33.1 The Exploration–Exploitation Trade-off
        - 33.1.1 Problem Definition and Recommendation Settings
        - 33.1.2 What Actions and Feedback Can Tell Us
    - 33.2 ε-Greedy
    - 33.3 UCB
    - 33.4 Thompson Sampling
    - 33.5 Contextual Bandit
        - 33.5.1 Linear Models for Personalized Exploration
        - 33.5.2 Logging Policies and Off-Policy Evaluation
        - 33.5.3 Off-Policy Learning in Two-Stage Recommender Systems
    - 33.6 Exploration in Production
        - 33.6.1 Random Retrieval and Exploration Channels
        - 33.6.2 Exploration Quotas in Pre-Ranking
        - 33.6.3 Exploration Bonuses in Pre-Ranking and Ranking
        - 33.6.4 Blending and Decisions Across Requests
        - 33.6.5 Traffic Limits, Feedback and Rollout
    - 33.7 Summary
    - 33.8 Bibliography

- **Chapter 34. Multimodal Recommendation** — Not released

    - 34.1 Overview of Multimodal Recommendation
    - 34.2 CLIP, BLIP and SigLIP
    - 34.3 LXMERT
    - 34.4 Multimodal Auxiliary Networks
    - 34.5 GIFT
    - 34.6 MMBee
    - 34.7 QARM
    - 34.8 Chapter Summary

- **Chapter 35. Generative Recommendation** — Not released

    - 35.1 Generative Retrieval
        - 35.1.1 Diffusion Retrieval
        - 35.1.2 FlowCF Retrieval
        - 35.1.3 TIGER Retrieval
    - 35.2 Integrated Retrieval and Ranking
        - 35.2.1 HSTU
        - 35.2.2 OneRec
    - 35.3 Generative Reranking
    - 35.4 Generative Watch-Time Prediction
    - 35.5 Chapter Summary
    - 35.6 References

### Part 8. Emerging Directions in Recommender Systems

- **Chapter 36. Large Models for Recommendation** — Not released

    - 36.1 MARM
    - 36.2 TokenMixer
    - 36.3 RankMixer
    - 36.4 UniMixer
    - 36.5 LONGER
    - 36.6 Chapter Summary
    - 36.7 References

- **Chapter 37. LLMs and Agents for Recommendation** — Not released

    - 37.1 Overview of LLMs and Agents for Recommendation
    - 37.2 LLM4Rec
    - 37.3 RecGPT
    - 37.4 TALLRec
    - 37.5 Agent4Rec
    - 37.6 Agents for Recommendation Parameter Tuning
    - 37.7 Retrieval-Augmented Generation and AI Search
    - 37.8 Chapter Summary

- **Chapter 38. Summary and Outlook** — Not released

    - 38.1 Review of the Book
    - 38.2 Core Research Directions
    - 38.3 Future Outlook

## Contribution and reuse

Report errata through [GitHub issues](https://github.com/jhljx/RecSys-Industrial-Book/issues), identifying the edition, PDF filename, PDF page and a reproducible correction. For citations, check [CITATION.cff](CITATION.cff) and the released PDF.

The repository uses [CC BY-NC-SA 4.0](LICENSE); check the notice inside each PDF before reuse. Attribute the source and confirm the applicable license and implementation boundaries for code reuse. This public repository contains released PDFs, independently curated navigation, teaching code and Agent tooling; private LaTeX, extracted PDF text and a prose-equivalent Markdown book are not published.

For book claims, cite the relevant English PDF chapter and file page. For implementations, link to the specific code page and separate code demonstrations from book evidence and extended guidance. Model feedback and local learning statistics do not replace online experiments or business telemetry.

English project entry: https://jhljx.github.io/RecSys-Industrial-Book/knowledge-map/en/ · Repository: https://github.com/jhljx/RecSys-Industrial-Book

## Author and contact

Author: **Jingxin Liu (刘京欣)**. Follow the author on Xiaohongshu using the account below, or report book issues through [GitHub Issues](https://github.com/jhljx/RecSys-Industrial-Book/issues).

![Author's Xiaohongshu account](image/social_media.JPG)

## Star history

[![Star History Chart](https://api.star-history.com/chart?repos=jhljx/RecSys-Industrial-Book&type=date&legend=top-left)](https://www.star-history.com/?repos=jhljx%2FRecSys-Industrial-Book&type=date&legend=top-left)
