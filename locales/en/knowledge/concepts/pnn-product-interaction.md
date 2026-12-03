---
id: pnn-product-interaction
title: Explicit Product Interactions in PNN
chapter: 12
prerequisites: [feature-crossing-deep-ranking]
lang: en
---

## Definition
PNN computes product signals between feature fields before the deep network, explicitly introducing second-order interactions.

## Key judgment
The number of product combinations grows rapidly with the number of fields. First test whether a small set of important crosses explains the gain.

## Engineering checks
Ablate the product layer by field pairs, checking parameter and inference costs and stability for sparse fields.

## Book evidence
English preview: `ch12.pdf`, PDF pages 9–11. Original Chinese edition: `第十二章-精排模型.pdf`, PDF pages 10–14. [English PDF](../../../../editions/en/ch12.pdf#page=9); [Chinese PDF](../../../../ch12%20精排模型/第十二章-精排模型.pdf#page=10).

## Extended guidance
Validate gains at the same candidate budget, with actual feature availability and online resource costs.
