---
id: dat-dual-augmentation
title: DAT Dual Augmentation
chapter: 11
prerequisites: [pre-ranking-two-tower]
lang: en
---

## Definition
DAT augments two-tower representations and training signals to use user and candidate information more fully.

## Core judgment
Augmentation is constrained by precomputation boundaries; measure gains together with repeated online computation.

## Engineering checks
Record candidate retention, tower-vector cache hits, and per-candidate CPU time before and after augmentation.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 7–9. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=7). English preview: `ch11.pdf`, PDF pages 6–8. [English PDF](../../../../editions/en/ch11.pdf#page=6).

## Extended guidance
Evaluate gains with equal candidate budgets, available features, and measured online resource costs.
