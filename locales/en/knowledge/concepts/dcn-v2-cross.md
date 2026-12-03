---
id: dcn-v2-cross
title: Explicit Cross Matrices in DCN-V2
chapter: 15
prerequisites: [feature-crossing-deep-ranking]
lang: en
---

## Definition
DCN-V2 expands cross-network transformations to capture higher-order combinations through multiple explicit cross layers.

## Key judgment
Assess gains together with extra parameters and input dimensions; offline AUC alone cannot decide adoption.

## Engineering checks
Compare DCN and DCN-V2 layer contributions and gains on frequent versus long-tail combinations.

## Book evidence
English preview: `ch15.pdf`, PDF pages 10. Original Chinese edition: `第十五章-特征工程.pdf`, PDF pages 14–15. [English PDF](../../../../editions/en/ch15.pdf#page=10); [Chinese PDF](../../../../ch15%20特征工程/第十五章-特征工程.pdf#page=14).

## Extended guidance
Validate gains at equal candidate budgets, with actual feature availability and online resource costs.
