---
id: ch21-pcgrad-pairwise-projection
title: PCGrad projection of gradients with negative inner products
chapter: 21
prerequisites: [multi-objective]
---

## Definition

When two task gradients have a negative inner product, project the current gradient onto the normal plane of the reference task gradient to reduce its conflicting component on shared parameters.

## Core judgment

Projection order and the choice of reference gradients affect the result. Handling negative inner products does not guarantee eventual descent for multiple tasks and does not replace loss-scale diagnosis.

## Engineering checks

Check negative-inner-product triggers, projection denominators, and randomized order. Preserve original reference gradients to avoid accidental overwriting. Test zero, aligned, and opposing gradients; compare conflict rates, per-task gains, and additional backpropagation cost. Update task-specific parameters from their own losses.

## Book evidence

English edition: `ch21.pdf`, PDF pages 116–118 (Section 21.5.2.2); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 106–107 (Section 21.5.2; focus: Section 21.5.2.2). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Numerical epsilon and distributed gradient-reduction order are implementation decisions. Record them and compare against the same baseline.
