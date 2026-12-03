---
id: embedding-server
title: Embedding Server
chapter: 17
prerequisites: [two-tower]
lang: en
---

## Definition
A separate service provides entity vectors or sparse parameters to recommendation models, decoupling storage from computation.

## Key judgment
Large sparse parameter or vector tables require explicit versioning, caching, and batch access.

## Engineering checks
Carry versions in requests and cache keys; switch model and vector sets atomically with rollback.

## Book evidence
English preview: `ch17.pdf`, PDF pages 10–11. Original Chinese edition: `第十七章-推荐系统在线服务.pdf`, PDF pages 17. [English PDF](../../../../editions/en/ch17.pdf#page=10); [Chinese PDF](../../../../ch17%20推荐系统在线服务/第十七章-推荐系统在线服务.pdf#page=17).

## Extended guidance
Storage choices depend on vector scale, update frequency, and disaster-recovery requirements.
