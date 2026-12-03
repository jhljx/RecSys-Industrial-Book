---
id: ranktower-cross-tower-interaction
title: RankTower Bidirectional Cross-Tower Interaction
chapter: 22
prerequisites: [pre-ranking-two-tower, cascade-selection-bias]
lang: en
---

## Definition
Multi-head gating creates multiple user and item views; bidirectional gated cross-attention models tower relationships, combined with all-stage samples and hybrid ranking losses.

## Key judgment
Cross-tower attention adds capacity, but only one-sided representations can be precomputed. Pairwise online computation and candidate scale determine feasibility.

## Engineering checks
Check both user-query/item and item-query/user directions, cached-score parity, stage sample coverage, and hybrid loss components. Measure P99 across candidate counts.

## Book evidence
English preview: `ch22.pdf`, PDF pages 11–14. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 14–18. [English PDF](../../../../editions/en/ch22.pdf#page=11); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=14).

## Extended guidance
Chapter code explicitly stabilizes the zero-violation case of the paper’s AM-Rankmax and labels its data [MOCK].
