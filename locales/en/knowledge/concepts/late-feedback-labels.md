---
id: late-feedback-labels
title: Merging Late Labels and Waiting for Samples
chapter: 16
prerequisites: [offline-pipeline]
lang: en
---

## Definition
Join requests with asynchronous feedback and collect labels within a bounded observation period before finalizing samples.

## Key judgment
Immediate output can mistake pending positive feedback for negatives; waiting must still be bounded. Define per-label merging and preserve fuller results across redelivery.

## Engineering checks
Join by Request ID and Item ID; distinguish occurrence deduplication from cumulative updates. Monitor delays, timeout outputs, retries, and drops, and replay disorder, duplicates, late events, and missing feedback.

## Book evidence
English preview: `ch16.pdf`, PDF pages 4–7; 9–13. Original Chinese edition: `第十六章-推荐系统离线服务.pdf`, PDF pages 5–9; 11–14. [English PDF](../../../../editions/en/ch16.pdf#page=4); [Chinese PDF](../../../../ch16%20推荐系统离线服务/第十六章-推荐系统离线服务.pdf#page=5).

## Extended guidance
Business delay distributions and training-freshness constraints determine waits, late backfills, and positive/negative definitions.
