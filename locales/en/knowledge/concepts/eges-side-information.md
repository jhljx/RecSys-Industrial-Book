---
id: eges-side-information
title: EGES Side-Information Fusion
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
EGES combines item-ID and side-information embeddings with learnable weights to reduce interaction-graph sparsity.

## Core judgment
Side information helps new items with few interactions, but poor attributes can incorrectly bring different products together.

## Engineering checks
Compare new and established items; check missing attributes, category contamination, and embedding versions.

## Book evidence
English preview: `ch10.pdf`, PDF pages 24–30. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 30–36. [English PDF](../../../../editions/en/ch10.pdf#page=24); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=30). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
