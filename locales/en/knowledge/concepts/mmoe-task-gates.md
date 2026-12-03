---
id: mmoe-task-gates
title: Task-Specific Expert Gates in MMoE
chapter: 12
prerequisites: [feature-crossing-deep-ranking]
lang: en
---

## Definition
MMoE learns a separate expert-mixture gate for each prediction task, reorganizing shared representations for that task.

## Key judgment
Tasks have different correlations, so a fixed shared bottom may cause negative transfer. Assess gate effectiveness separately for each target.

## Engineering checks
Inspect each task’s expert-use distribution, gradient conflicts, and performance on long-tail targets.

## Book evidence
English preview: `ch12.pdf`, PDF pages 23–24. Original Chinese edition: `第十二章-精排模型.pdf`, PDF pages 30–33. [English PDF](../../../../editions/en/ch12.pdf#page=23); [Chinese PDF](../../../../ch12%20精排模型/第十二章-精排模型.pdf#page=30).

## Extended guidance
Validate gains at the same candidate budget, with actual feature availability and online resource costs.
