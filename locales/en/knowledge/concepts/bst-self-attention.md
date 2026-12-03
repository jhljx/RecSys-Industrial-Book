---
id: bst-self-attention
title: BST Behavior Self-Attention
chapter: 20
prerequisites: [din-local-activation]
lang: en
---

## Definition
Behavior-to-behavior attention builds contextual history, unlike target-to-history weighting.

## Key judgment
Measure long-sequence pairwise interaction costs separately.

## Engineering checks
Check masks, positions, maximum length, and truncation; measure memory and tail latency by length.

## Book evidence
English preview: `ch20.pdf`, PDF pages 15–16. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 19–21. [English PDF](../../../../editions/en/ch20.pdf#page=15); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=19).

## Extended guidance
Pairwise self-attention costs differ from single-query target attention.
