---
id: cascade-recall-serving
title: Cascade Retrieval: Tower Reuse and Version Constraints
chapter: 22
prerequisites: [cascade-rank-final-training, vector-retrieval, version-consistency]
lang: en
---

## Definition
Index item vectors from a pre-ranking consistency two-tower model in ANN. Use live user vectors for retrieval and reuse them in subsequent pre-ranking; alternatively train retrieval towers independently.

## Key judgment
Reuse saves model and service cost, but retrieval can use only currently available features. User towers and indexed item towers must have compatible versions.

## Engineering checks
Verify feature availability, dimensions, and similarity conventions. Monitor index freshness, recall coverage, long-tail/new-content shares, P99, and version-switch rollback.

## Book evidence
English preview: `ch22.pdf`, PDF pages 27–29. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 35–37; 37. [English PDF](../../../../editions/en/ch22.pdf#page=27); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=35).

## Extended guidance
Chapter code uses exact-dot-product [MOCK] ANN. Real systems need incremental index updates and multi-channel quotas.
