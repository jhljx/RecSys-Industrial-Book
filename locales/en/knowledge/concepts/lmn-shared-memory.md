---
id: lmn-shared-memory
title: LMN Cross-User Shared Memory
chapter: 20
prerequisites: [mimn-user-memory]
lang: en
---

## Definition
Shared memory extracts reusable long-term interaction knowledge across users.

## Key judgment
Global slots differ in capacity and update boundaries from per-user states.

## Engineering checks
Check Top-K, hot slots, long-tail quality, training/serving versions, and cross-user contamination.

## Book evidence
English preview: `ch20.pdf`, PDF pages 21–23. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 28–31. [English PDF](../../../../editions/en/ch20.pdf#page=21); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=28).

## Extended guidance
Frequent users may dominate shared slots and dilute long-tail interests.
