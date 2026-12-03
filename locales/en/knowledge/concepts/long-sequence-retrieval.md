---
id: long-sequence-retrieval
title: Target Retrieval from Long Histories
chapter: 20
prerequisites: [target-attention-ranking]
lang: en
---

## Definition
Retrieve candidate-relevant events before precise aggregation.

## Key judgment
Selection controls per-candidate computation, but lost events can offset longer-history benefits.

## Engineering checks
Fix history and candidate counts; compare full, truncated, and retrieved sequences on recall, ranking, P99, and index lag.

## Book evidence
English preview: `ch20.pdf`, PDF pages 23–41. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 31–54. [English PDF](../../../../editions/en/ch20.pdf#page=23); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=31).

## Extended guidance
Evaluate actual workloads and objectives rather than a single offline metric.
