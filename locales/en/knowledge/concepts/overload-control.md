---
id: overload-control
title: Overload Control
chapter: 17
prerequisites: [latency-budget]
lang: en
---

## Definition
Admission limits, rejection, or circuit breaking constrain work when traffic or dependency load exceeds capacity, preventing queues and failure propagation.

## Key judgment
Rate limiting and circuit breaking must act before resources are completely exhausted.

## Engineering checks
Specify entry admission limits, dependency breakers, recovery windows, and metrics for each rejection reason.

## Book evidence
English preview: `ch17.pdf`, PDF pages 2–3. Original Chinese edition: `第十七章-推荐系统在线服务.pdf`, PDF pages 3. [English PDF](../../../../editions/en/ch17.pdf#page=2); [Chinese PDF](../../../../ch17%20推荐系统在线服务/第十七章-推荐系统在线服务.pdf#page=3).

## Extended guidance
Queues amplify tail latency and cannot provide unlimited buffering.
