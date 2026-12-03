---
lang: en
id: pq-semantic-tokenizer
title: PQ Grouped Vector Quantization
chapter: 9
prerequisites: [semantic-id]
---

## Definition
PQ partitions vector dimensions into independent subspaces and combines their quantized codes, rather than quantizing successive residuals.

## Core judgment
Group coding is parallelizable and controllable, but independent subspaces may lose correlations between groups. It differs from residual quantization.

## Engineering checks
Compare group dimensions, codebook capacity, reconstruction error, semantic-ID collisions, and downstream ranking gains.

## Book evidence
English preview: `ch09.pdf`, PDF pages 8. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 8–9. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
This chapter positions grouped coding; retrieval-side distance calculations are discussed in the vector retrieval chapter.
