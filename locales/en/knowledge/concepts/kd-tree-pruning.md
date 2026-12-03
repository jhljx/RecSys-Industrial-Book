---
id: kd-tree-pruning
title: KD-Tree Spatial Pruning
chapter: 18
prerequisites: [ann-index]
lang: en
---

## Definition
Recursively partition vectors along coordinate axes and prune branches using boundary distances.

## Key judgment
Pruning deteriorates with dimensionality; spatial partitioning outperforms scanning only for suitable dimensions and data sizes.

## Engineering checks
Measure visited nodes and P99 across dimensions and target recall, and record rebuild time.

## Book evidence
English preview: `ch18.pdf`, PDF pages 3–5. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 5–9. [English PDF](../../../../editions/en/ch18.pdf#page=3); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=5).

## Extended guidance
High-dimensional degradation is an applicability limit; its threshold depends on the distribution.
