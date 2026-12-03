---
id: fscd-feature-cost
title: FSCD Learnable Feature Selection
chapter: 11
prerequisites: [pre-ranking-two-tower]
lang: en
---

## Definition
FSCD learns which features justify online access by balancing pre-ranking quality against computation.

## Core judgment
Highly predictive but expensive features can reduce total throughput; assess end-to-end latency.

## Engineering checks
Measure feature access, embedding lookup, and model computation separately; check quality losses after pruning.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 33–35. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=33). English preview: `ch11.pdf`, PDF pages 27–28. [English PDF](../../../../editions/en/ch11.pdf#page=27).

## Extended guidance
Evaluate gains with equal candidate budgets, available features, and measured online resource costs.
