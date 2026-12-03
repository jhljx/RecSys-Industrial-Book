---
id: lightweight-dnn-pre-ranking
title: Lightweight Pre-Ranking DNNs and Feature Budgets
chapter: 11
prerequisites: [pre-ranking-two-tower]
lang: en
---

## Definition
A bounded deep network quickly scores user, candidate, and interaction features.

## Core judgment
Use lightweight interactions when inner products miss necessary relationships, provided gains justify per-candidate inference and feature-access costs. Parameter counts alone are insufficient.

## Engineering checks
At equal candidate volumes and P99, compare retention, throughput, and feature-access costs; measure importance and cost by feature group, verify training/serving selection parity, and define budget-overrun fallbacks.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 29–34. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=29). English preview: `ch11.pdf`, PDF pages 24–28. [English PDF](../../../../editions/en/ch11.pdf#page=24).

## Extended guidance
Feature-access paths and overload thresholds require measurements at business traffic levels. The model architecture alone does not guarantee a specific service SLO.
