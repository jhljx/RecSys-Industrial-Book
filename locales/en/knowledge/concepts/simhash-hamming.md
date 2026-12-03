---
id: simhash-hamming
title: SimHash Hamming Neighbors
chapter: 18
prerequisites: [lsh-retrieval]
lang: en
---

## Definition
Map vectors to binary signatures through random hyperplanes and estimate angular similarity with Hamming distance.

## Key judgment
Hashing reduces computation but loses fine ordering; evaluate candidate retrieval separately from exact reranking.

## Engineering checks
Check bit length, bucket thresholds, candidate coverage, and original-vector similarities before reranking.

## Book evidence
English preview: `ch18.pdf`, PDF pages 21–27. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 25–29. [English PDF](../../../../editions/en/ch18.pdf#page=21); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=25).

## Extended guidance
Keep original vectors for verification when higher accuracy is required.
