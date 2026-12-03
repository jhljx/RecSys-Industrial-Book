---
id: ann-index-lifecycle
title: ANN Index Replacement and Consistency
chapter: 18
prerequisites: [ann-index]
lang: en
---

## Definition
Build a new index from vectors, validate queries, switch readers, and retain rollback while preserving correspondence to vector sources.

## Key judgment
A completed offline build is not necessarily ready to serve. Mixed model, vector, and index versions can lose candidates during switching.

## Engineering checks
Check item counts, vector versions, sampled queries, atomic visibility, old-index retention, and incremental replay state.

## Book evidence
English preview: `ch18.pdf`, PDF pages 39–40. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 44–45. [English PDF](../../../../editions/en/ch18.pdf#page=39); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=44).

## Extended guidance
Bind model, vector snapshot, and index versions in one manifest; monitor missing-candidate rate and switch latency.
