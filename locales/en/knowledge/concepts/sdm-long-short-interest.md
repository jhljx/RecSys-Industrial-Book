---
id: sdm-long-short-interest
title: SDM Long- and Short-Term Interest Fusion
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
SDM combines recent behavior sequences with long-term preferences to capture current intent and stable interests.

## Core judgment
Noisy recent actions can mislead retrieval. Evaluate fusion weights by user activity and interest drift.

## Engineering checks
Ablate long- and short-term branches at a fixed budget; monitor short-history users and users with abrupt preference changes.

## Book evidence
English preview: `ch10.pdf`, PDF pages 75–77. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 93–95. [English PDF](../../../../editions/en/ch10.pdf#page=75); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=93). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
