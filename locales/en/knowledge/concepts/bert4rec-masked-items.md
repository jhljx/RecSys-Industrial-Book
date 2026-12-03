---
id: bert4rec-masked-items
title: BERT4Rec Bidirectional Masked Modeling
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
Predict masked items using surrounding behavior to learn bidirectional sequence representations.

## Core judgment
Training may use context after a masked historical item; online prediction can only use events that have already occurred. Specify the difference between training tasks and serving inputs.

## Engineering checks
Check mask construction, online feature availability, and incremental gains over a unidirectional sequence model.

## Book evidence
English preview: `ch10.pdf`, PDF pages 72–74. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 90–92. [English PDF](../../../../editions/en/ch10.pdf#page=72); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=90). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
