---
id: hard-negative
title: Hard Negatives
chapter: 10
prerequisites: [negative-sampling]
lang: en
---

## Definition
Candidates close to a positive example or user interest that are labeled negative in the current training data.

## Core judgment
Hard negatives improve discrimination among similar candidates, but false negatives can damage training.

## Engineering checks
Control mining-model versions, time windows, positive contamination, and mixing ratios.

## Book evidence
English preview: `ch10.pdf`, PDF pages 63. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 79. [English PDF](../../../../editions/en/ch10.pdf#page=63); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=79). Pagination is independent between editions.

## Extended guidance
Retain a stable mixture with random negatives to avoid an excessively narrow training distribution.
