---
id: afn-adaptive-order
title: Adaptive Interaction Orders in AFN
chapter: 15
prerequisites: [feature-crossing-deep-ranking]
lang: en
---

## Definition
AFN combines features through learnable logarithmic transforms to adapt interaction orders.

## Key judgment
Learnable order does not eliminate input-quality problems; higher-order terms can still amplify noise.

## Engineering checks
Check contributions by order, numerical stability at extreme values, and generalization across time windows.

## Book evidence
English preview: `ch15.pdf`, PDF pages 13–15. Original Chinese edition: `第十五章-特征工程.pdf`, PDF pages 18–20. [English PDF](../../../../editions/en/ch15.pdf#page=13); [Chinese PDF](../../../../ch15%20特征工程/第十五章-特征工程.pdf#page=18).

## Extended guidance
Validate gains at equal candidate budgets, with actual feature availability and online resource costs.
