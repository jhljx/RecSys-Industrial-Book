---
id: can-coaction
title: Feature Co-Action in CAN
chapter: 15
prerequisites: [feature-crossing-deep-ranking]
lang: en
---

## Definition
CAN models candidate-conditioned transformations of behavior representations through feature co-action networks.

## Key judgment
Dynamic parameters increase flexibility but may add storage and lookup pressure.

## Engineering checks
Compare against static interactions and measure co-action parameter caching, online lookups, and per-candidate latency.

## Book evidence
English preview: `ch15.pdf`, PDF pages 17–19. Original Chinese edition: `第十五章-特征工程.pdf`, PDF pages 22–25. [English PDF](../../../../editions/en/ch15.pdf#page=17); [Chinese PDF](../../../../ch15%20特征工程/第十五章-特征工程.pdf#page=22).

## Extended guidance
Validate gains at equal candidate budgets, with actual feature availability and online resource costs.
