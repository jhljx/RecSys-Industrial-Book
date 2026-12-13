---
id: ch21-cagrad-average-trust-region
title: CAGrad conflict avoidance around the average gradient
chapter: 21
prerequisites: [ch21-mgda-common-descent]
---

## Definition

Centered on the average task gradient, choose a direction within a relative-norm constraint that improves the worst task's first-order improvement, balancing the average-loss objective and conflict avoidance.

## Core judgment

The constraint radius controls deviation from the average gradient. Optimizing the worst first-order improvement does not guarantee that every task improves at every step; the parameter range affects convergence conclusions.

## Engineering checks

Check the average gradient, constraint radius, and solver output. Sweep the conflict-avoidance coefficient and compare with the average gradient, MGDA, and PCGrad. Report average loss, worst-task gains, solver residuals, and training cost; evaluate errors of sampling variants separately.

## Book evidence

English edition: `ch21.pdf`, PDF pages 118–120 (Section 21.5.2.3); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 107–108 (Section 21.5.2; focus: Section 21.5.2.3). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Apply theoretical conditions only within the paper's scope. Confirm the relationship between serving metrics and average training loss through real business experiments.
