---
id: ann-index
title: Choosing an ANN Index
chapter: 18
prerequisites: [vector-retrieval]
lang: en
---

## Definition
A data structure organizing vectors for approximate neighbor queries; selection matches construction and search mechanisms to the workload.

## Key judgment
Choose jointly for recall, latency, memory, construction speed, and incremental updates.

## Engineering checks
Benchmark business-scale vectors and real query distributions rather than rely on defaults or one public benchmark.

## Applicability and tradeoffs
First establish item count, dimensions, latency, and memory budgets. HNSW can exchange wider exploration for recall, but query, memory, and construction costs all matter. Compression also requires checking error.

## Validation
Use the same vectors and queries with exact search as reference. Plot recall--latency--memory tradeoffs and record building, updates, and switching costs. Validate compatible query-vector and index versions before observing online coverage and timeouts.

## Common misjudgment
A recall drop after switching may reflect incomplete build data, mixed versions, or readers still using an old index. Inspect the lifecycle before changing HNSW search parameters.

## Book evidence
English preview: `ch18.pdf`, PDF pages 37–41. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 42–46. [English PDF](../../../../editions/en/ch18.pdf#page=37); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=42).

## Extended guidance
Exact-search tradeoff curves are reproducible engineering guidance. Business budgets determine thresholds; no library default is universally optimal.
