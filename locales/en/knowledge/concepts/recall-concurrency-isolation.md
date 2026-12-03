---
lang: en
id: recall-concurrency-isolation
title: Timeout and Empty-Channel Isolation in Parallel Retrieval
chapter: 4
prerequisites: [multi-recall]
---

## Definition

This request-orchestration mechanism handles each channel's execution deadline and empty-result state independently.

## Core judgment

Parallel retrieval reduces total waiting time, but a slow channel should not prevent candidate formation. Define responsibilities for timeouts and empty channels across preprocessing, asynchronous execution, and postprocessing.

## Engineering checks

Give each channel a deadline, concurrency budget, and timeout reason code. Record latency, returned counts, failure rates, and postprocessing selection counts. Verify sufficient candidates remain when some channels fail.

## Book evidence

English preview: `ch04.pdf`, PDF pages 2–3, section 4.2. Original Chinese edition: `第四章-召回与过滤模块.pdf`, PDF pages 3–5. [English PDF](../../../../editions/en/ch04.pdf#page=2).

## Extended guidance

Set tail-latency budgets and circuit-breaker thresholds using load tests. This card concerns execution isolation; quota decisions belong to retrieval fusion.
