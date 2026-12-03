---
id: eta-simhash-retrieval
title: ETA SimHash Behavior Retrieval
chapter: 20
prerequisites: [sequence-hash-aggregation]
lang: en
---

## Definition
Hash distances select target-related history before precise attention.

## Key judgment
Include approximate retrieval misses in overall ranking assessment.

## Engineering checks
Compare exact similarity; sweep bits and Top-K, measuring recall, P99, and hot/cold transitions.

## Book evidence
English preview: `ch20.pdf`, PDF pages 44–47. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 59–62. [English PDF](../../../../editions/en/ch20.pdf#page=44); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=59).

## Extended guidance
Retrieval errors belong in end-to-end metrics.
