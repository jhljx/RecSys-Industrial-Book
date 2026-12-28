---
id: ch22-cross-stage-targets
title: Cross-Stage Objectives and Sample Modeling
chapter: 22
prerequisites: [cascade-selection-bias]
lang: en
---

## Definition
Design pre-ranking objectives and sample coverage across the full cascade to reduce bias from feedback selected by one stage.

## Key judgment
ECMM uses entire-chain domain supervision and ASMOL unifies scenario samples; both address which samples and objectives should train pre-ranking.

## Engineering checks
Fix inputs, training samples, and serving budgets. Compare cohort gains, objective trade-offs, training-serving consistency, and inference cost.

## Book evidence
English preview: `ch22.pdf`, PDF pages 3–6. [English PDF](../../../../editions/en/ch22.pdf#page=3).

Corresponding sections: 22.1.2.

## Extended guidance
This grouping explains a common problem and decision; it does not imply identical architectures or experimental results.
