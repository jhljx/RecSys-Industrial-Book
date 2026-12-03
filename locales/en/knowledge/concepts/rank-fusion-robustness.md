---
id: rank-fusion-robustness
title: Distribution Robustness of Rank Fusion
chapter: 25
prerequisites: [value-fusion-compensation]
lang: en
---

## Definition
Sort request candidates by each task prediction, then map their relative positions to a common fusion score.

## Key judgment
Ranks reduce absolute-scale drift when ordering is stable, but discard score gaps between adjacent items.

## Engineering checks
Fix candidates and tie handling; recompute task ranks within requests and compare monotonic score transformations, sorting cost, and lost gap information.

## Book evidence
English preview: `ch25.pdf`, PDF pages 3. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 3. [English PDF](../../../../editions/en/ch25.pdf#page=3); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=3).

## Extended guidance
Candidate-set changes alter ranks and fusion even if an item prediction is unchanged.
