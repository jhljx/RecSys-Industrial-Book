---
id: point-in-time-join
title: Point-in-Time Join
chapter: 16
prerequisites: [data-leakage]
lang: en
---

## Definition
Join historical samples to feature records available at their prediction time rather than backfilling current values.

## Key judgment
Use only versions visible at the sample label time; later events and records unavailable then cause leakage.

## Engineering checks
Record event time, available time, label time, backfill versions, and join rules; enforce a future-feature rejection gate.

## Book evidence
English preview: `ch16.pdf`, PDF pages 1–19. Original Chinese edition: `第十六章-推荐系统离线服务.pdf`, PDF pages 1–20. [English PDF](../../../../editions/en/ch16.pdf#page=1); [Chinese PDF](../../../../ch16%20推荐系统离线服务/第十六章-推荐系统离线服务.pdf#page=1).

## Extended guidance
Streaming and batch pipelines should share temporal semantics rather than merely compare final field values.
