---
id: ple-progressive-separation
title: Progressive Shared and Private Experts in PLE
chapter: 12
prerequisites: [feature-crossing-deep-ranking]
lang: en
---

## Definition
PLE places shared and task-specific experts in multiple layers to progressively extract commonalities and differences among tasks.

## Key judgment
Too little private capacity cannot resolve conflicts; too much sacrifices transfer and increases serving costs.

## Engineering checks
Inspect shared gates and private-expert utilization at each layer, and compare multi-objective gains and P99 with MMoE.

## Book evidence
English preview: `ch12.pdf`, PDF pages 24–27. Original Chinese edition: `第十二章-精排模型.pdf`, PDF pages 33–36. [English PDF](../../../../editions/en/ch12.pdf#page=24); [Chinese PDF](../../../../ch12%20精排模型/第十二章-精排模型.pdf#page=33).

## Extended guidance
Validate gains at the same candidate budget, with actual feature availability and online resource costs.
