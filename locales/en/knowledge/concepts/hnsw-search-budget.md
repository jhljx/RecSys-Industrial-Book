---
id: hnsw-search-budget
title: HNSW Hierarchical Search Budget
chapter: 18
prerequisites: [hnsw]
lang: en
---

## Definition
Navigate from sparse upper layers to dense bottom layers, then expand bottom-layer candidates.

## Key judgment
Increasing efSearch generally improves recall and increases distance computations; accept graph quality and search budget together.

## Engineering checks
Fix construction settings and sweep efSearch; measure recall and P99 after incremental insertions and full rebuilds.

## Book evidence
English preview: `ch18.pdf`, PDF pages 35–38. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 40–45. [English PDF](../../../../editions/en/ch18.pdf#page=35); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=40).

## Extended guidance
Deletion-heavy item pools also need old-node cleanup and release policies.
