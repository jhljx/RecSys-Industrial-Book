---
lang: en
id: rq-kmeans-tokenizer
title: RQ-KMeans Residual Clustering
chapter: 9
prerequisites: [semantic-id]
---

## Definition
RQ-KMeans clusters the previous residual at each level and uses successive cluster-center indices as semantic IDs.

## Core judgment
It avoids joint encoder/decoder training and STE approximation, but codebook quality still depends on input embeddings and initialization.

## Engineering checks
At equal codebook size, compare collisions, reconstruction error, utilization, and construction cost with RQ-VAE. Check the gains from RQ-KMeans++ initialization.

## Book evidence
English preview: `ch09.pdf`, PDF pages 7–8. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 8. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
The chapter uses OneRec as an application example; residual clustering alone is not the complete OneRec model.
