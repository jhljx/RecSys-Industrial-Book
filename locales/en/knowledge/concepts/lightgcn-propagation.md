---
id: lightgcn-propagation
title: LightGCN Neighbor Propagation
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
LightGCN removes feature transformations and nonlinear activations from graph convolution and aggregates collaborative signals through multiple propagation layers.

## Core judgment
Deeper propagation can mix distinct interests. Examine each layer rather than adding depth indiscriminately.

## Engineering checks
Compare propagation depths, long-tail gains, and snapshot freshness; record offline-propagation and online-embedding versions.

## Book evidence
English preview: `ch10.pdf`, PDF pages 35–37. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 44–46. [English PDF](../../../../editions/en/ch10.pdf#page=35); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=44). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
