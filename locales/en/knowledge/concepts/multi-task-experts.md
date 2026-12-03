---
id: multi-task-experts
title: Multi-Task Expert Models
chapter: 12
prerequisites: [multi-objective]
lang: en
---

## Definition
Multi-task expert models extract features through multiple shared or task-specific network branches, then combine them separately for each prediction target.

## Key judgment
MMoE combines shared experts with task-specific gates. CGC and PLE further distinguish shared and private experts and adjust sharing through multiple layers. All trade off transfer against task conflict; more tasks or experts do not guarantee better results.

## Engineering checks
With identical labels and sample windows, compare single-task models, Shared-Bottom, MMoE, and CGC/PLE. Inspect each task’s prediction metrics, sample coverage, loss scale, and gradient conflicts. Record gate distributions, expert utilization, parameter count, and online P99 to distinguish useful sharing from capacity alone.

## Book evidence
English preview: `ch12.pdf`, PDF pages 22–29. Original Chinese edition: `第十二章-精排模型.pdf`, PDF pages 30–40. [English PDF](../../../../editions/en/ch12.pdf#page=22); [Chinese PDF](../../../../ch12%20精排模型/第十二章-精排模型.pdf#page=30).

## Extended guidance
Additional experts do not automatically disentangle tasks; establish this through ablations and task-specific diagnostics.
