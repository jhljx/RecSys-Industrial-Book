---
id: dlrm-dot-interaction
title: Dot-Product Interactions in DLRM
chapter: 12
prerequisites: [feature-crossing-deep-ranking]
lang: en
---

## Definition
DLRM maps sparse features to vectors, computes dot-product interactions, and passes those interactions to its top network.

## Key judgment
Embedding lookups may dominate online costs more than the interaction layer itself; assess memory access and model computation together.

## Engineering checks
Record access frequencies for each embedding table, batched lookup throughput, and the incremental benefit of the interaction layer.

## Book evidence
English preview: `ch12.pdf`, PDF pages 15–17. Original Chinese edition: `第十二章-精排模型.pdf`, PDF pages 19–22. [English PDF](../../../../editions/en/ch12.pdf#page=15); [Chinese PDF](../../../../ch12%20精排模型/第十二章-精排模型.pdf#page=19).

## Extended guidance
Validate gains at the same candidate budget, with actual feature availability and online resource costs.
