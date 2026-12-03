---
id: multi-interest-pre-ranking
title: Multi-Interest Representations for Pre-Ranking
chapter: 11
prerequisites: [pre-ranking-two-tower]
lang: en
---

## Definition
Retain several user-interest representations and match candidates with relevant interests.

## Core judgment
When content or behavioral preferences diverge, one vector can suppress intent relevant to the current item. Select interests by target item or label rather than indiscriminately adding slots.

## Engineering checks
Compare single-vector and multi-interest retention across content, sparse interests, and tail candidates; record interest counts, per-candidate aggregation, and caching costs at equal latency.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 38–43. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=38). English preview: `ch11.pdf`, PDF pages 31–36. [English PDF](../../../../editions/en/ch11.pdf#page=31).

## Extended guidance
Validate stable interest slots and cold-start fallbacks on business data. Do not assume automatically learned interests are fixed, interpretable categories.
