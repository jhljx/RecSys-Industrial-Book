---
id: unirec-cross-stage-preference
title: UniRec Cross-Stage Multi-Task Preference Optimization
chapter: 22
prerequisites: [pre-ranking-chain-consistency, multi-objective]
lang: en
---

## Definition
UniRec connects pre-ranking and ranking fusion towers and jointly optimizes within-stage and cross-stage preferences while preserving different inputs and online budgets.

## Key judgment
Downstream-score distillation alone cannot directly coordinate both fusion modules. Preference pairs, task weights, and attribute-group rewards determine alignment direction.

## Engineering checks
Verify pre-ranking never reads ranking-only features. Check CPPA task weights, CAPP Top-K pairs, AGRR within-group rewards, and Adapter stop-gradients; measure P99 by stage.

## Book evidence
English preview: `ch22.pdf`, PDF pages 19–23. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 25–30. [English PDF](../../../../editions/en/ch22.pdf#page=19); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=25).

## Extended guidance
Chapter code uses [MOCK] pXTR and feedback. Verify paper-version differences against the version cited by the current book.
