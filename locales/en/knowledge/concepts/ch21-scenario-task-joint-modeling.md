---
id: ch21-scenario-task-joint-modeling
title: Joint multi-scenario and multi-task modeling
chapter: 21
prerequisites: [ch21-multi-task-modeling, ch21-multi-scenario-modeling]
---

## Definition
Handle scenario distribution differences and task objective differences jointly, choosing shared, dedicated, and conditioned information across the scenario-by-task grid.

## Core judgment
M2M, AESM², HiNet, M³oE, and MMFI use meta-parameters, automatic expert selection, hierarchical extraction, multi-view experts, and feature interaction. Supplying scenario and task IDs does not replace comparing sharing structures and conditioning mechanisms.

## Engineering checks
Build a scenario-by-task evaluation matrix. Compare task-only, scenario-only, and joint modeling; inspect sparse combinations, expert loads, and conditioned parameter counts.

## Book evidence
English edition: `ch21.pdf`, PDF pages 79–104 (Section 21.4); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 73–94 (Section 21.4). These are Chinese physical pages, not English citations.

## Extended guidance
This card provides a cross-method selection entry; method-specific cards retain individual mechanisms. Business tasks, scenario definitions, and runtime budgets depend on the application.
