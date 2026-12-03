---
id: negative-sampling
title: Negative Sampling
chapter: 10
prerequisites: [two-tower]
lang: en
---

## Definition
Select training negatives by a sampling rule when complete negative labels are unavailable or the negative population is too large.

## Core judgment
Sampling shapes the learned decision boundary. A mismatch between training negatives and online candidates introduces bias.

## Engineering checks
Record negative sources, sampling probabilities, deduplication, and correction weights.

## Book evidence
English preview: `ch10.pdf`, PDF pages 48. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 60. [English PDF](../../../../editions/en/ch10.pdf#page=48); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=60). Pagination is independent between editions.

## Extended guidance
Random negatives are inexpensive but can be too easy; consider combining them with hard negatives.
