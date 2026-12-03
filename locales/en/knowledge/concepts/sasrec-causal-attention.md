---
id: sasrec-causal-attention
title: SASRec Causal Sequence Attention
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
SASRec uses causal self-attention to select historical interests relevant to predicting the next item.

## Core judgment
Attention can help with changing interests and mixed histories, while longer sequences increase computation and noise.

## Engineering checks
Verify chronological order and causal masks; compare next-item retrieval and inference latency across history lengths.

## Book evidence
English preview: `ch10.pdf`, PDF pages 70–72. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 89–90. [English PDF](../../../../editions/en/ch10.pdf#page=70); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=89). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
