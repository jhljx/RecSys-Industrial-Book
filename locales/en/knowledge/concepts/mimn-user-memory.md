---
id: mimn-user-memory
title: MIMN User Interest Memory
chapter: 20
prerequisites: [dien-interest-evolution]
lang: en
---

## Definition
MIMN retains long history in multichannel user memory, updated outside requests by a user-interest center.

## Key judgment
Independent interest updates decouple behavior writes from serving requests.

## Engineering checks
Define slots, write order, event lag, and stale-state fallback; measure update throughput, freshness, and request P99.

## Book evidence
English preview: `ch20.pdf`, PDF pages 19–21. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 24–28. [English PDF](../../../../editions/en/ch20.pdf#page=19); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=24).

## Extended guidance
Nearline writes reduce request computation, but delayed updates lag immediate feedback.
