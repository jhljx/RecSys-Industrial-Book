---
id: asmol-all-scenario-learning
title: ASMOL All-Scenario Objectives and Selective Distillation
chapter: 22
prerequisites: [cascade-selection-bias]
lang: en
---

## Definition
ASMOL shifts pre-ranking toward hit rate on high-quality candidate sets, using multi-scenario samples, multi-objective supervision, and selective distillation.

## Key judgment
Pre-ranking need not reproduce the complete ranking order. All-scenario hit rate better matches filtering responsibilities, and teacher signals should apply only to meaningful samples.

## Engineering checks
Compare retention of ranking Top-K and request-level coverage; verify exposure, click, and purchase label relationships and distillation masks.

## Book evidence
English preview: `ch22.pdf`, PDF pages 4–6. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 5–8. [English PDF](../../../../editions/en/ch22.pdf#page=4); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=5).

## Extended guidance
ASH does not replace final business metrics; teaching teacher probabilities are [MOCK].
