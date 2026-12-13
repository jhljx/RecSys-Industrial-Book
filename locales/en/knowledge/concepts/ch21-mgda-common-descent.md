---
id: ch21-mgda-common-descent
title: MGDA minimum-norm gradient combination
chapter: 21
prerequisites: [multi-objective]
---

## Definition

Find the minimum-norm point in the convex hull of task gradients and combine shared-parameter updates using nonnegative coefficients that sum to one. Task-specific parameters retain their own update paths.

## Core judgment

A zero combination corresponds to a Pareto-stationarity condition, not a global optimum for every business metric. MGDA-UB solves for weights in shared-representation space; check the assumptions for mapping them back to parameter updates.

## Engineering checks

Check simplex constraints, solver residuals, zero gradients, and task-specific parameter paths. Compare full gradients with the UB version; record per-task gradient inner products, objective decreases, and solver time. Check whether the shared representation satisfies the structural prerequisites of the approximation used.

## Book evidence

English edition: `ch21.pdf`, PDF pages 113–116 (Section 21.5.2.1); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 102–106 (Section 21.5.2; focus: Section 21.5.2.1). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

In nonconvex models with finite step sizes and noisy gradients, theoretical stationarity cannot directly be equated with online gains.
