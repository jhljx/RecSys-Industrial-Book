---
id: inttower-interaction
title: IntTower Interaction Efficiency
chapter: 11
prerequisites: [pre-ranking-two-tower]
lang: en
---

## Definition
IntTower enhances user–item interactions while retaining an efficient two-tower framework.

## Core judgment
Richer interaction can constrain reuse of candidate precomputation; identify the actual cacheable serving components.

## Engineering checks
Measure incremental interaction gains, per-candidate latency, and throughput as candidate volume grows.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 35–38. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=35). English preview: `ch11.pdf`, PDF pages 28–31. [English PDF](../../../../editions/en/ch11.pdf#page=28).

## Extended guidance
Evaluate gains with equal candidate budgets, available features, and measured online resource costs.
