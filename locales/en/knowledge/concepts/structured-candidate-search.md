---
id: structured-candidate-search
title: Structured Candidate Search
chapter: 10
prerequisites: [multi-recall]
lang: en
---

## Definition
Use graph paths or item trees to narrow the online matching space of a large catalog.

## Core judgment
PDN models higher-order relationships through paths; TDM filters a tree level by level. Their structures differ from two-tower models and ordinary graph convolution.

## Engineering checks
Evaluate path-expansion bias, early tree-pruning losses, index updates, and recall ceilings at a fixed candidate budget.

## Book evidence
English preview: `ch10.pdf`, PDF pages 88–95. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 109–118. [English PDF](../../../../editions/en/ch10.pdf#page=88); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=109). Pagination is independent between editions.

## Extended guidance
This card describes their shared structured-search idea; graph construction and training must be evaluated separately for the two approaches.
