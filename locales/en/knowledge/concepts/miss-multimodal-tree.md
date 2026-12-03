---
id: miss-multimodal-tree
title: MISS Multimodal Tree Retrieval
chapter: 20
prerequisites: [multimodal-sim-search]
lang: en
---

## Definition
Collaborative and content long-history searches operate over multimodal index nodes.

## Key judgment
User--node interactions affect candidate coverage and hierarchical search costs.

## Engineering checks
Check tree versions, retention per level, cold-start content, index updates, and latency.

## Book evidence
English preview: `ch20.pdf`, PDF pages 54–56. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 71–74. [English PDF](../../../../editions/en/ch20.pdf#page=54); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=71).

## Extended guidance
Early tree pruning losses cannot be recovered by later precise attention.
