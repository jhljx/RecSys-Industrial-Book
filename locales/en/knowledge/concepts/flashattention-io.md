---
id: flashattention-io
title: FlashAttention I/O Optimization
chapter: 12
prerequisites: [feature-crossing-deep-ranking]
lang: en
---

## Definition
FlashAttention reduces high-bandwidth memory reads and writes by computing exact attention in tiles, without changing the attention objective.

## Key judgment
Its throughput advantage depends on sequence lengths and hardware conditions that make memory traffic a bottleneck.

## Engineering checks
Compare numerical error, peak device memory, and measured training and inference throughput at the target sequence lengths.

## Book evidence
English preview: `ch12.pdf`, PDF pages 37–38. Original Chinese edition: `第十二章-精排模型.pdf`, PDF pages 50–51. [English PDF](../../../../editions/en/ch12.pdf#page=37); [Chinese PDF](../../../../ch12%20精排模型/第十二章-精排模型.pdf#page=50).

## Extended guidance
Validate gains at the same candidate budget, with actual feature availability and online resource costs.
