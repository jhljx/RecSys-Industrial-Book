---
id: graph-walk-bias
title: Graph Random-Walk Sampling
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
DeepWalk and Node2Vec turn random walks into node contexts and learn embeddings from co-occurrence.

## Core judgment
The balance of local and distant exploration affects whether embeddings capture similar neighbors or structural roles. Aggregate offline similarity is insufficient.

## Engineering checks
Check walk lengths, sampling counts, and coverage by node degree; control sampling bias toward popular nodes.

## Book evidence
English preview: `ch10.pdf`, PDF pages 22–24. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 27–29. [English PDF](../../../../editions/en/ch10.pdf#page=22); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=27). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
