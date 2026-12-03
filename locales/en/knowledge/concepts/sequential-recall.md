---
id: sequential-recall
title: Sequential Retrieval
chapter: 10
prerequisites: [two-tower]
lang: en
---

## Definition
Use the order and context of user actions to model currently relevant interests and generate candidates.

## Core judgment
Recent behavior can shift candidate preferences, making sequence modeling useful beyond long-term aggregation. History truncation and inference costs still matter.

## Engineering checks
Control history windows and candidate budgets; compare users with changing short-term intent. Verify event order, feature freshness, and P99.

## Book evidence
English preview: `ch10.pdf`, PDF pages 65–80. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 81–99. [English PDF](../../../../editions/en/ch10.pdf#page=65); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=81). Pagination is independent between editions.

## Extended guidance
Validate a sequence channel as an incremental route so that replacing a strong baseline does not obscure attribution.
