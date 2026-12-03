---
lang: en
id: pre-ranking-chain-consistency
title: Consistency Between Pre-Ranking and Ranking
chapter: 5
prerequisites: [pre-ranking]
---

## Definition

Pipeline consistency measures agreement between upstream selection and downstream ranking preferences, especially whether good candidates survive to ranking.

## Core judgment

Preserve downstream-preferred candidates, but avoid making pre-ranking merely a copy. Balance fidelity, incremental information, and per-request computation.

## Engineering checks

Measure downstream Top-K recall, rank correlation, scenario-specific false rejections, QPS, and P99. Compare pure imitation with new-signal approaches in online experiments.

## Book evidence

English preview: `ch05.pdf`, PDF pages 1–3. Original Chinese edition: `第五章-粗排模块.pdf`, PDF pages 2–4. [English PDF](../../../../editions/en/ch05.pdf).

## Extended guidance

Offline agreement is not the final business goal. Stratify false-rejection analysis by request and supply group.
