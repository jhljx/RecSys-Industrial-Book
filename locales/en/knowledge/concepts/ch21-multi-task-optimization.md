---
id: ch21-multi-task-optimization
title: Multi-task optimization and gradient conflict
chapter: 21
prerequisites: [ch21-multi-task-modeling]
---

## Definition
Coordinate loss weights, training rates, and gradient directions when multiple tasks update shared parameters, reducing dominance and interference.

## Core judgment
Uncertainty Weighting, GradNorm, and FAMO primarily balance task weights and training; MGDA, PCGrad, and CAGrad coordinate multi-objective directions on shared parameters. Diagnose loss-scale imbalance separately from directional conflict.

## Engineering checks
Record per-task losses, gradient norms, gradient angles, and training rates. Compare weighting and gradient methods with a fixed shared backbone, reporting per-task gains and additional training cost.

## Book evidence
English edition: `ch21.pdf`, PDF pages 104–120 (Section 21.5); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 94–108 (Section 21.5). These are Chinese physical pages, not English citations.

## Extended guidance
This card provides a cross-method selection entry; method-specific cards retain individual mechanisms. Business tasks, scenario definitions, and runtime budgets depend on the application.
