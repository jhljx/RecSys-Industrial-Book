---
id: pdn-path-matching
title: PDN Path-Matching Retrieval
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
PDN constructs matching signals from graph paths between a user and candidate items.

## Core judgment
Path expansion adds relationships but can be dominated by popular intermediate nodes. Separate structural gains from repeated co-occurrence.

## Engineering checks
Bound path length and candidate count, ablate path types, and check path-index refresh cycles.

## Book evidence
English preview: `ch10.pdf`, PDF pages 88–91. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 109–113. [English PDF](../../../../editions/en/ch10.pdf#page=88); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=109). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
