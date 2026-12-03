---
id: grace-topk-generalization
title: GRACE Multi-Threshold Consistency and Long-Tail Generalization
chapter: 22
prerequisites: [pre-ranking-chain-consistency]
lang: en
---

## Definition
GRACE learns several downstream Top-K membership objectives and uses item-representation contrastive learning to improve long-tail generalization.

## Key judgment
One cutoff cannot fully describe downstream preferences. Evaluate auxiliary contrastive objectives using actually available representations and valid positives.

## Engineering checks
Check retention by cutoff and gains for head/tail items. Verify contrastive-positive provenance, in-batch negatives, and added representation cost.

## Book evidence
English preview: `ch22.pdf`, PDF pages 9–11. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 12–14. [English PDF](../../../../editions/en/ch22.pdf#page=9); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=12).

## Extended guidance
Chapter code uses smaller expert networks and [MOCK] item representations rather than the original paper’s scale.
