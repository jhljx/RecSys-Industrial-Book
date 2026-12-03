---
id: sdim-collision-aggregation
title: SDIM Collision Aggregation
chapter: 20
prerequisites: [eta-simhash-retrieval]
lang: en
---

## Definition
Multiround hash collisions approximate target weights; history encoding can move to a separate service.

## Key judgment
It replaces standard target attention over individual matched events with collision aggregation.

## Engineering checks
Measure bucket bias, rounds, encoding freshness, reuse, and fallback.

## Book evidence
English preview: `ch20.pdf`, PDF pages 48–50. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 64–66. [English PDF](../../../../editions/en/ch20.pdf#page=48); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=64).

## Extended guidance
Hash aggregation does not run conventional target attention on each match.
