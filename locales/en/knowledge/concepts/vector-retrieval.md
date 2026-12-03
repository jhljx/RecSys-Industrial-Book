---
id: vector-retrieval
title: Vector Retrieval
chapter: 18
prerequisites: [two-tower]
lang: en
---

## Definition
Represent queries and objects as vectors and find nearby objects by distance or similarity to form candidates.

## Key judgment
Approximate neighbors improve large-scale discovery efficiency; jointly assess recall, latency, and memory.

## Engineering checks
Use a fixed evaluation set and report Recall@K, P99, throughput, build time, and peak memory.

## Book evidence
English preview: `ch18.pdf`, PDF pages 1–2. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 1. [English PDF](../../../../editions/en/ch18.pdf#page=1); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=1).

## Extended guidance
Offline ANN metrics do not establish final recommendation gains.
