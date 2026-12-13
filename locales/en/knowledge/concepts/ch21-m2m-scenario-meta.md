---
id: ch21-m2m-scenario-meta
title: M2M scenario meta-parameters and advertiser objectives
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

Extract expert views and task anchors from advertiser behavior and performance sequences. Use scenario knowledge to generate meta-attention and meta-residual-tower parameters, and jointly predict business performance.

## Core judgment

Advertiser metrics over a future window and per-impression CTR have different data semantics. Meta-parameter generation addresses scenario adaptation, while the suitability of a Poisson loss still requires validation against each target distribution.

## Engineering checks

Specify sample keys for advertiser, scenario, and future window, and fix the sequence cutoff. Check meta-parameter generation and task anchors; compare fixed towers with meta-towers. For each metric, check nonnegative outputs, the fraction of zeros, distributional fit, and gains in weak scenarios.

## Book evidence

English edition: `ch21.pdf`, PDF pages 80–85 (Section 21.4.1); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 73–78 (Section 21.4.1). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Noncount or substantially overdispersed targets require additional distributional justification. Do not transplant the paper's unified objective as the likelihood for every business metric.
