---
id: minhash-jaccard
title: MinHash Set Similarity Retrieval
chapter: 18
prerequisites: [lsh-retrieval]
lang: en
---

## Definition
Estimate Jaccard similarity with the minimum value under random permutations.

## Key judgment
First confirm that set overlap matches business similarity; treating continuous semantic vectors as sets changes the problem.

## Engineering checks
Measure estimation error and candidates at fixed signature length, stratifying by set sparsity.

## Book evidence
English preview: `ch18.pdf`, PDF pages 17–21. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 19–24. [English PDF](../../../../editions/en/ch18.pdf#page=17); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=19).

## Extended guidance
Signature length controls variance and storage; no parameter is universally best.
