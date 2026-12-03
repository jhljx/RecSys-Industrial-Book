---
lang: en
title: Graduate Learning Path for Modeling and Credible Experiments
---
# Graduate Learning Path for Modeling and Credible Experiments

This is a twelve-week research course. The released PDFs remain the authoritative book text. The complete course, reading pages, research deliverables, questions, and acceptance criteria are available in the [English course browser](../../../knowledge-map/en/courses.html#graduate). Stable IDs and runnable commands are also recorded under `graduate` in [`courses.json`](../../../learning-paths/courses.json).

## Objective

Build a research cycle around falsifiability, reproducibility, and deployability: problem definition → data-generation mechanisms → strong baselines → models and ablations → bias and uncertainty → system constraints → safe experiments → transfer reproduction.

The course continuously covers all released chapters in `knowledge/chapters/`. Every new chapter must enter both this course and the engineer course and pass concept-reference and PDF-page checks. Generative recommendation, distillation, bias correction, watch-time distribution modeling, and reinforcement learning must be compared with strong traditional baselines under the same data and budget.

## Usage

```bash
python3 tools/recsys_agent.py course start graduate
python3 tools/recsys_agent.py course today --minutes 120
python3 tools/recsys_agent.py course feedback --message "Experimental data requires chronological splitting; the GPU budget is one card"
```

Submissions must include configuration, versions, actual output, failure cases, and answers:

```bash
python3 tools/recsys_agent.py course submit \
  --course graduate --unit gr-01 \
  --evidence /tmp/gr-01.md --score 0.9 \
  --practice-passed --failure-path
python3 tools/recsys_agent.py course status
```

A score below 0.8 or incomplete evidence does not complete the unit. Distinguish book evidence, experimental observations, and inference in conclusions. See the [learning-agent guide](../../../docs/learning-agent-guide.md) for the full workflow. That guide's English translation is still pending.
