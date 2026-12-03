---
id: umre-monotonic-ensemble
title: UMRE Monotonic Transformation and Personalized Fusion
chapter: 25
prerequisites: [contextual-fusion-weights, dynamic-fusion-constraints]
lang: en
---

## Definition
Learn personalized monotonic score transforms and history/candidate-conditioned weights while coordinating multiple objectives.

## Key judgment
Transforms adjust scales and are monotonic for fixed personalized features. They do not remove conflicting preferences or guarantee cross-item order when those features differ.

## Engineering checks
Test each transform on score grids with conditioning features fixed; ablate transforms, cross-attention, and objective coordination; inspect tails, weights, and task results.

## Book evidence
English preview: `ch25.pdf`, PDF pages 13–17. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 16–20. [English PDF](../../../../editions/en/ch25.pdf#page=13); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=16).

## Extended guidance
Test out-of-distribution intervals. Judge Pareto improvement under identical evaluation; UAUC feedback does not guarantee strict Pareto optimality.
