---
id: mind-dynamic-routing
title: MIND Dynamic-Routing Interest Capsules
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
MIND organizes user actions into multiple interest vectors through dynamic routing and retrieves from several interest directions.

## Core judgment
Too few vectors miss secondary interests; too many increase retrieval work and duplicate candidates from similar intents.

## Engineering checks
Compare interest counts, deduplication rates, per-user budgets, diversity, and tail coverage.

## Book evidence
English preview: `ch10.pdf`, PDF pages 81–85. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 100–105. [English PDF](../../../../editions/en/ch10.pdf#page=81); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=100). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
