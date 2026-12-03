---
id: feature-freshness
title: Feature Freshness
chapter: 15
prerequisites: [feature-engineering]
lang: en
---

## Definition
Feature freshness describes when a new fact becomes usable by recommendation requests after collection, processing, and distribution: the gap between event time and online availability.

## Key judgment
End-to-end event-to-availability delay determines freshness; stale inputs make models respond late.

## Engineering checks
Break down collection, computation, writes, caching, and reads, and set a freshness SLO.

## Applicability and trade-offs
Real-time behavior is more likely to capture changing short-term interests and trends than long-window aggregates, but higher update frequencies increase streaming, storage, and read costs. Tier freshness targets by use rather than refreshing everything at one rate.

## Validation
Record collection, computation, write, cache, and read times from the event through online availability. Confirm that historical training reads only values available at that time, rather than replaying later updates. Compare feature delay, request latency, and business metrics to distinguish faster updates from better recommendations.

## Common misjudgments
Fresh-looking online features can coexist with leaked future information in training and inflated offline metrics. Conversely, fast production does not help if consumers continue reading stale caches.

## Book evidence
English preview: `ch15.pdf`, PDF pages 8–9. Original Chinese edition: `第十五章-特征工程.pdf`, PDF pages 12. [English PDF](../../../../editions/en/ch15.pdf#page=8); [Chinese PDF](../../../../ch15%20特征工程/第十五章-特征工程.pdf#page=12).

## Extended guidance
Stage-level instrumentation and point-in-time availability checks are engineering diagnostics. The cited page does not prescribe a fixed business SLO; choose thresholds from real pipeline behavior and cost.
