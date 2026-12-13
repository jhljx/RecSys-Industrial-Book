---
id: ch21-task-token-attention
title: Task-token attention and prediction residuals
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

Stack high-level representations from each task tower for the same sample as task tokens. Compute multihead attention along the task axis, then map it to task-specific prediction residuals.

## Core judgment

The attention axis is tasks rather than historical positions. Weights can be asymmetric and do not prove task causality. Residual mappings must preserve each task's score space and output type.

## Engineering checks

Check token order, common dimensions, the Softmax axis, and label masks. Ablate attention and residual branches separately. Record per-task calibration, memory for the T×T matrix as task count grows, and P99 latency; check compatibility when tasks are missing or added.

## Book evidence

English edition: `ch21.pdf`, PDF pages 39–41 (Section 21.2.4); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 37–38 (Section 21.2.4). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

The roughly O(T²d) interaction cost covers only part of the computation. Include linear projections and task-output mappings in capacity budgets.
