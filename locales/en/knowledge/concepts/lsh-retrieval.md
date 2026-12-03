---
id: lsh-retrieval
title: Locality-Sensitive Hash Retrieval
chapter: 18
prerequisites: [ann-index]
lang: en
---

## Definition
Organize objects into buckets using hashes that make similar objects more likely to share signatures, then search matched buckets.

## Key judgment
Match the family to similarity: MinHash for sets, random-hyperplane SimHash for angles. Signature similarity still involves missed neighbors and bucket growth.

## Engineering checks
Define the similarity first, then tune signature length, bands, and candidates on real queries. Measure bucket skew, filtered Recall@K, and latency.

## Book evidence
English preview: `ch18.pdf`, PDF pages 17–29. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 19–25; 30–31. [English PDF](../../../../editions/en/ch18.pdf#page=17); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=19).

## Extended guidance
Revalidate signatures and buckets as distributions change; collision rate alone is not business retrieval quality.
