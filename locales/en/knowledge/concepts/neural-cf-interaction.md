---
id: neural-cf-interaction
title: Neural CF Nonlinear Interaction
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
Neural CF replaces a fixed inner product with learned interactions between user and item embeddings; NeuMF combines linear and nonlinear interactions.

## Core judgment
If matrix factorization already fits sparse interactions well, adding an MLP may not improve cold-start or tail retrieval.

## Engineering checks
Compare MF and NeuMF on sparse users and tail items using the same samples and candidate budget.

## Book evidence
English preview: `ch10.pdf`, PDF pages 15–18. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 18–21. [English PDF](../../../../editions/en/ch10.pdf#page=15); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=18). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
