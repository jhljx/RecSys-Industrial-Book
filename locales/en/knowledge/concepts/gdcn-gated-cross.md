---
id: gdcn-gated-cross
title: Gated Deep Crosses in GDCN
chapter: 15
prerequisites: [feature-crossing-deep-ranking]
lang: en
---

## Definition
GDCN adds gates to a deep cross network to select useful interaction information and control noise.

## Key judgment
Deeper crossing is not necessarily better. Establish layer-level evidence that gates suppress ineffective higher-order terms.

## Engineering checks
Compare depths and enabled versus disabled gates by data slice; monitor gradients and inference overhead.

## Book evidence
English preview: `ch15.pdf`, PDF pages 20–21. Original Chinese edition: `第十五章-特征工程.pdf`, PDF pages 26–28. [English PDF](../../../../editions/en/ch15.pdf#page=20); [Chinese PDF](../../../../ch15%20特征工程/第十五章-特征工程.pdf#page=26).

## Extended guidance
Validate gains at equal candidate budgets, with actual feature availability and online resource costs.
