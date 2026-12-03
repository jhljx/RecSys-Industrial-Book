---
lang: en
title: End-to-End Learning Path for Recommendation Engineers
---
# End-to-End Learning Path for Recommendation Engineers

This is a twelve-week course. The released PDFs remain the authoritative book text. The complete course, reading pages, deliverables, questions, and acceptance criteria are available in the [English course browser](../../../knowledge-map/en/courses.html#new-engineer). Stable IDs and runnable commands are also recorded under `new-engineer` in [`courses.json`](../../../learning-paths/courses.json).

## Objective

Connect knowledge into a runnable pipeline: objectives and feedback → architecture and evaluation → retrieval → pre-ranking and fine ranking → reranking and mixed ranking → generative recommendation → features and offline production → online serving → ANN → bias → watch time and exploration → capstone project.

The course continuously covers all released chapters in `knowledge/chapters/`. New chapters enter the public repository only after their reading maps, concept cards, and corresponding course units pass publication checks together.

## Usage

```bash
python3 tools/recsys_agent.py course start new-engineer
python3 tools/recsys_agent.py course today --minutes 90
python3 tools/recsys_agent.py course feedback --message "Two-tower negative-sampling correction is still unclear; I only have 45 minutes this week"
python3 tools/recsys_agent.py course today --minutes 45
```

After completing today's task, record commands, output, your design, and answers in a local file, then submit:

```bash
python3 tools/recsys_agent.py course submit \
  --course new-engineer --unit ne-01 \
  --evidence /tmp/ne-01.md --score 0.85 \
  --practice-passed --failure-path
python3 tools/recsys_agent.py course status
```

A score below 0.8, missing deliverables, or an unexecuted normal or failure path leaves the unit at `assessed`, rather than completing it. See the [learning-agent guide](../../../docs/learning-agent-guide.md) for the complete workflow and evidence template. That guide's English translation is still pending.
