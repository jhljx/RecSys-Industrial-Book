---
id: mirrn-multigranularity
title: MIRRN Multi-Granularity Retrieval
chapter: 20
prerequisites: [sim-two-stage-search]
lang: en
---

## Definition
Target, recent, and global queries retrieve complementary histories for refinement and fusion.

## Key judgment
Target-only retrieval can overlook stable and local preferences.

## Engineering checks
Ablate all three queries, refinement, and fusion; check duplicate events, costs, and interest-shift cohorts.

## Book evidence
English preview: `ch20.pdf`, PDF pages 30–34. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 41–45. [English PDF](../../../../editions/en/ch20.pdf#page=30); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=41).

## Extended guidance
Broader retrieval can duplicate events and add serving overhead.
