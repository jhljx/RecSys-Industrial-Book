---
id: fusion-cross-entropy-search
title: Cross-Entropy Search for Fusion Parameters
chapter: 25
prerequisites: [fusion-grid-random-search]
lang: en
---

## Definition
Sample parameter configurations, evaluate them, retain high-reward elites, and update the sampling distribution.

## Key judgment
CEM updates a distribution directly without a surrogate; elite share and variance govern premature concentration.

## Engineering checks
Fix iteration budgets and track means, variances, elite thresholds, and failed configurations. Re-evaluate the final result to rule out noisy winners.

## Book evidence
English preview: `ch25.pdf`, PDF pages 4–5. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 5. [English PDF](../../../../editions/en/ch25.pdf#page=4); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=5).

## Extended guidance
Delayed online feedback and high-dimensional search require coordination with the experiment system.
