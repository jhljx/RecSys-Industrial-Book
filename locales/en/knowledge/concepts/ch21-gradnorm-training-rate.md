---
id: ch21-gradnorm-training-rate
title: GradNorm gradient magnitude and training-rate balancing
chapter: 21
prerequisites: [multi-objective]
---

## Definition

Measure weighted task-gradient norms on designated shared parameters, set target norms using training rates relative to initial losses, and update task weights separately.

## Core judgment

The measurement layer and initial-loss baseline affect weight interpretation. Treat target norms as constants; the weight-balancing loss should not arbitrarily reshape network parameters in return.

## Engineering checks

Check the shared-layer choice, initial-loss snapshot, stopped gradients through target norms, and weight normalization. Compare training rates, final per-task gains, and extra backpropagation cost across balancing strengths; check nonnegative weights and missing tasks.

## Book evidence

English edition: `ch21.pdf`, PDF pages 107–109 (Section 21.5.1.2); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 97–99 (Section 21.5.1; focus: Section 21.5.1.2). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Training recovery must preserve the initial baseline and weight state. Balancing gradient norms does not guarantee compatible task directions.
