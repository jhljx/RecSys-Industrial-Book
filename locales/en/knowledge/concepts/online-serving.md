---
id: online-serving
title: Online Recommendation Serving
chapter: 17
prerequisites: [recsys-funnel]
lang: en
---

## Definition
The request-processing pipeline that retrieves candidates, computes ranking, applies policies, and returns recommendations when a user request arrives.

## Key judgment
Retrieval, ranking, and policies form a pipeline constrained by an end-to-end deadline.

## Engineering checks
Specify deadlines, capacity, overload behavior, monitoring, versions, and rollback for every layer.

## Book evidence
English preview: `ch17.pdf`, PDF pages 1–2. Original Chinese edition: `第十七章-推荐系统在线服务.pdf`, PDF pages 1. [English PDF](../../../../editions/en/ch17.pdf#page=1); [Chinese PDF](../../../../ch17%20推荐系统在线服务/第十七章-推荐系统在线服务.pdf#page=1).

## Extended guidance
Design for tail latency; average latency does not capture P99 risk.
