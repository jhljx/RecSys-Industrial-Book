---
id: ch21-hinet-hierarchical-extraction
title: HiNet information extraction across scenarios before tasks
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

First use SEI to extract scenario-shared and scenario-specific information and SAN to aggregate representations from other scenarios. Then use CGC within each scenario to extract task-shared and task-specific knowledge.

## Core judgment

Cross-scenario interaction and within-scenario multitask learning occur at different layers. Sharing task experts directly across all scenarios changes the original isolation boundary.

## Engineering checks

Map the inputs, outputs, and parameter ownership of SEI, SAN, and CGC; check fusion weights for other scenarios' representations. Remove SAN, scenario-specific branches, and task-specific experts separately. Report gains by scenario×task together with parameter and serving costs.

## Book evidence

English edition: `ch21.pdf`, PDF pages 91–95 (Section 21.4.3); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 83–87 (Section 21.4.3). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

The hierarchy order is a model assumption; compare it with parallel expert architectures under the same budget. Version the towers and gates for newly added scenarios.
