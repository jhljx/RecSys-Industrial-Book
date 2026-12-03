---
id: multi-tower-pre-ranking
title: Multi-Tower Pre-Ranking
chapter: 11
prerequisites: [pre-ranking-two-tower]
lang: en
---

## Definition
Separate branches encode feature groups or matching paths and combine their information into candidate scores.

## Core judgment
Each additional tower should address a verifiable representation gap, beyond increased capacity alone.

## Engineering checks
Ablate towers with fixed data, parameter counts, and latency; verify delayed/cross-feature availability and missing-feature fallbacks.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 10–21. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=10). English preview: `ch11.pdf`, PDF pages 8–18. [English PDF](../../../../editions/en/ch11.pdf#page=8).

## Extended guidance
Design sharing and caching together with the actual serving topology; these are engineering recommendations, not additional book claims.
