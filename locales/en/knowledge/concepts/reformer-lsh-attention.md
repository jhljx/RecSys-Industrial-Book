---
id: reformer-lsh-attention
title: Reformer LSH Attention
chapter: 20
prerequisites: [sequence-hash-aggregation]
lang: en
---

## Definition
LSH restricts pairwise attention to similar buckets, with reversible layers reducing memory.

## Key judgment
Reformer is not directly a CTR model.

## Engineering checks
Measure bucket count, rounds, missed collisions, long-sequence memory, and quality against exact attention.

## Book evidence
English preview: `ch20.pdf`, PDF pages 42–44. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 56–59. [English PDF](../../../../editions/en/ch20.pdf#page=42); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=56).

## Extended guidance
Applying this general sequence method to CTR requires an appropriate prediction architecture.
