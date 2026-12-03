---
id: sim-two-stage-search
title: SIM Two-Stage Behavior Retrieval
chapter: 20
prerequisites: [long-sequence-retrieval]
lang: en
---

## Definition
GSU narrows lifelong history before ESU performs target-aware modeling.

## Key judgment
First-stage retrieval coverage constrains downstream modeling.

## Engineering checks
With identical histories and candidates, report initial recall, ESU latency, index freshness, and cohort effects after truncation.

## Book evidence
English preview: `ch20.pdf`, PDF pages 24–26. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 32–35. [English PDF](../../../../editions/en/ch20.pdf#page=24); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=32).

## Extended guidance
The second stage cannot recover events discarded by the first.
