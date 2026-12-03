---
id: offline-pipeline
title: Offline Recommendation Pipeline
chapter: 16
prerequisites: [feature-engineering]
lang: en
---

## Definition
Produce training samples, features, evaluated models, and release artifacts from logs and snapshots outside request-time execution.

## Key judgment
Preserve versions and temporal semantics throughout the conversion of logs to samples, features, models, and release artifacts.

## Engineering checks
Record data snapshots, code, configuration, model, and evaluation versions; support reruns and rollback.

## Book evidence
English preview: `ch16.pdf`, PDF pages 1–69. Original Chinese edition: `第十六章-推荐系统离线服务.pdf`, PDF pages 1 onward. [English PDF](../../../../editions/en/ch16.pdf#page=1); [Chinese PDF](../../../../ch16%20推荐系统离线服务/第十六章-推荐系统离线服务.pdf#page=1).

## Extended guidance
Production scheduling also needs retry, idempotency, and data-quality gates.
