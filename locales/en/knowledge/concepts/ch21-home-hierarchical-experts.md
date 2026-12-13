---
id: ch21-home-hierarchical-experts
title: HoME task hierarchies and effective expert training
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

Organize multigated experts into global, task-category, and task-specific levels. Combine expert normalization, Swish, Feature-gate, and Self-gate to improve expert learning.

## Core judgment

Task grouping determines accessible knowledge, while expert-output stability determines whether these paths are effectively trained. Test hierarchical masks and the two gates separately rather than attributing gains from multiple modules to one structure.

## Engineering checks

Check task categories and the mask matrix. Observe activation distributions, gate saturation, and gradient norms for each expert. Ablate normalization, Swish, hierarchical grouping, and both gate types separately, with particular attention to sparse-task gains and results under the same parameter budget.

## Book evidence

English edition: `ch21.pdf`, PDF pages 24–28 (Section 21.1.7); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 24–27 (Section 21.1.7). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Support task categories with both business relationships and validation data. Reassess grouping when adding objectives rather than mechanically reusing old masks.
