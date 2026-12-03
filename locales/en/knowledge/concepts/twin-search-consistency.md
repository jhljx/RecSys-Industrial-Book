---
id: twin-search-consistency
title: TWIN Two-Stage Consistency
chapter: 20
prerequisites: [sim-two-stage-search]
lang: en
---

## Definition
CP-GSU uses relevance consistent with precise target attention.

## Key judgment
Consistent first-stage and exact-stage target relevance reduces mismatch-related misses.

## Engineering checks
Compare score overlap, initial Top-K recall, online feature availability, and batched candidate costs.

## Book evidence
English preview: `ch20.pdf`, PDF pages 26–28. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 35–38. [English PDF](../../../../editions/en/ch20.pdf#page=26); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=35).

## Extended guidance
Both stages can share the same bias and still miss meaningful history.
