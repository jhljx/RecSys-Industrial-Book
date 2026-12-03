---
lang: en
id: one-stage-generative-alignment
title: Alignment in Single-Stage Generative Recommendation
chapter: 9
prerequisites: [semantic-id, generative-token-objective]
---

## Definition
Alignment establishes joint or alternating optimization between discrete item coding and generative learning of user behavior.

## Core judgment
Quantizing items before generator training may misalign objectives. Judge whether alignment gains outweigh training and serving complexity.

## Engineering checks
Compare recommendation gains, utilization, collisions, stability, and update cost against a frozen-tokenizer baseline. Distinguish each method's differentiability and alignment mechanisms; paper methods are not ready-made production integrations.

## Book evidence
English preview: `ch09.pdf`, PDF pages 14–22. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 14–22. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
Compare with cascaded systems under equal latency and index-maintenance budgets. Single-stage training does not remove online validity checks.
