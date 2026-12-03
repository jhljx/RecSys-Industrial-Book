---
id: semantic-item-embedding
title: Retrieval with Pretrained Semantic Embeddings
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
Use item embeddings from pretrained text encoders in vector retrieval, providing searchable representations for content with sparse interactions.

## Core judgment
Semantic similarity does not imply similar consumption preferences. Evaluate encoder choices against click or watch objectives.

## Engineering checks
Compare overlap with collaborative retrieval, cold-start gains, embedding refreshes, and index delays.

## Book evidence
English preview: `ch10.pdf`, PDF pages 58–62. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 72–75. [English PDF](../../../../editions/en/ch10.pdf#page=58); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=72). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
