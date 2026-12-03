---
id: harmonrank-rank-consistency
title: HarmonRank Rank Consistency
chapter: 25
prerequisites: [ltr-fusion-supervision, dynamic-fusion-constraints]
lang: en
---

## Definition
Differentiable sorting optimizes an approximation to multi-objective AUC, with parallel relationship modeling, distinctive contributions, and a linear path.

## Key judgment
Classification and ranking objectives may differ. Relation-aware attention and relation-agnostic gates preserve shared and distinctive information respectively; the linear path adds baseline capacity.

## Engineering checks
With fixed candidates and task labels, verify projection gradients and constraints; compare AUC, task gains, branch ablations, costs, and online Top-K behavior.

## Book evidence
English preview: `ch25.pdf`, PDF pages 20–24. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 24–29. [English PDF](../../../../editions/en/ch25.pdf#page=20); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=24).

## Extended guidance
Differentiable objectives still differ from real online utility. Judge gains against experiment guardrails.
