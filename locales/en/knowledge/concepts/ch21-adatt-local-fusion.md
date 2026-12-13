---
id: ch21-adatt-local-fusion
title: AdaTT cross-task fusion and local expert paths
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

At each layer, the current task representation gates experts from all tasks, while local linear fusion retains information from its own experts. The general architecture can also include shared fusion units.

## Core judgment

The local expert path preserves an independent information source for each task, but cross-task forward computation and joint gradients can still introduce interference. Adding gated fusion weights to local linear weights does not yield a single normalized probability distribution.

## Engineering checks

Compare AdaTT-sp with the version containing shared units. For each task, ablate the local path, cross-task path, and fusion depth. Record expert utilization, task gains, parameter count, and P99 latency; verify that merged computation matches computation through the two separate paths.

## Book evidence

English edition: `ch21.pdf`, PDF pages 19–21 (Section 21.1.5); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 18–21 (Section 21.1.5). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

A local path does not guarantee the elimination of negative transfer. Compare architectural capacity and task relatedness under the same budget.
