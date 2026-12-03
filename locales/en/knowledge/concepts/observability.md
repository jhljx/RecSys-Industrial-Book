---
id: observability
title: Recommendation Observability
chapter: 17
prerequisites: [online-serving]
lang: en
---

## Definition
Pipeline records, metrics, and request traces describe candidate flow, model outputs, and service state to diagnose changes in recommendations.

## Key judgment
Cover the business funnel, model distributions, and service health to distinguish supply, policy, model, and system failures.

## Engineering checks
Record stage candidate counts, scores, missingness, latency, errors, degradation, and versions.

## Book evidence
English preview: `ch17.pdf`, PDF pages 5–6, 16. Original Chinese edition: `第十七章-推荐系统在线服务.pdf`, PDF pages 7–8, 25. [English PDF](../../../../editions/en/ch17.pdf#page=5); [Chinese PDF](../../../../ch17%20推荐系统在线服务/第十七章-推荐系统在线服务.pdf#page=7). Also see `第三章-推荐系统评价体系.pdf`, PDF pages 1–5 ([Chinese PDF](../../../../ch03%20推荐系统评价体系/第三章-推荐系统评价体系.pdf#page=1)).

## Extended guidance
Control the cost and privacy implications of high-cardinality labels.
