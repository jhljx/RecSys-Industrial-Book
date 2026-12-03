---
id: pre-ranking-two-tower
title: Two-Tower Pre-Ranking and Interaction Trade-offs
chapter: 11
prerequisites: [pre-ranking, two-tower]
lang: en
---

## Definition
Encode users and candidates separately, then use their match to score pre-ranking candidates.

## Core judgment
Independent encoding controls cost but limits interactions. At a fixed serving budget, measure retention of candidates favored by ranking.

## Engineering checks
Compare independent towers, enhanced interactions, and lightweight DNNs by retention, subgroup quality, P99, and throughput; record feature freshness and model versions.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 1–9 and 29–37. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=1). English preview: `ch11.pdf`, PDF pages 1–8 and 24–31. [English PDF](../../../../editions/en/ch11.pdf#page=1).

## Extended guidance
Fix candidate sets and report the quality–cost Pareto frontier rather than only one offline metric.
