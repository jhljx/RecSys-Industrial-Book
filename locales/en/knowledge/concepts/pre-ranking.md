---
lang: en
id: pre-ranking
title: Pre-Ranking
chapter: 5
prerequisites: [recsys-funnel]
---

## Definition

Pre-ranking is the candidate-selection stage after retrieval and before ranking. Relatively lightweight computation reduces the set of items requiring detailed ranking.

## Core judgment

Under large candidate counts and limited latency, pre-ranking approximates downstream preferences to retain good candidates rather than independently optimize the final ordering.

## Engineering checks

Evaluate Top-K fidelity, throughput, P99, and agreement with ranking together.

## Book evidence

English preview: `ch05.pdf`, PDF pages 1–3. Original Chinese edition: `第五章-粗排模块.pdf`, PDF pages 2. [English PDF](../../../../editions/en/ch05.pdf).

## Extended guidance

Derive model complexity from candidate size and the serving budget.
