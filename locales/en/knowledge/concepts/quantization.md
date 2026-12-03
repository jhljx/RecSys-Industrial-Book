---
id: quantization
title: Vector Quantization
chapter: 18
prerequisites: [ann-index]
lang: en
---

## Definition
Map continuous vectors to finite discrete representations for compact storage and approximate distance computation.

## Key judgment
Memory and computation savings come with errors that may change neighbor ordering.

## Engineering checks
Compare compression, Recall@K, P99, and reconstruction error together.

## Book evidence
English preview: `ch18.pdf`, PDF pages 29–34. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 33 onward. [English PDF](../../../../editions/en/ch18.pdf#page=29); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=33).

## Extended guidance
Exact reranking of a small candidate set can recover some precision.
