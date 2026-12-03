---
id: tdssm-temporal-tower
title: TDSSM Long- and Short-Term Interests
chapter: 11
prerequisites: [pre-ranking-two-tower]
lang: en
---

## Definition
TDSSM adds a recent-behavior temporal network to the user tower while retaining static long-term interests.

## Core judgment
Short-term refresh rates affect both gains and freshness requirements for cached user vectors and retrieval indexes.

## Engineering checks
Evaluate users by recent interest drift; check user-vector update intervals and query P99.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 3–5. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=3). English preview: `ch11.pdf`, PDF pages 3–4. [English PDF](../../../../editions/en/ch11.pdf#page=3).

## Extended guidance
Evaluate gains with equal candidate budgets, available features, and measured online resource costs.
