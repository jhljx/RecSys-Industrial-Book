---
id: tdm-tree-search
title: TDM Tree-Based Candidate Search
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
TDM organizes a large catalog as a tree and filters candidates level by level to reduce exhaustive scoring.

## Core judgment
A tree that mismatches current interests can irreversibly discard relevant leaves during early pruning.

## Engineering checks
Check per-level recall ceilings, tree rebuilding, item insertion and deletion rates, and candidate budgets at each level.

## Book evidence
English preview: `ch10.pdf`, PDF pages 91–95. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 113–118. [English PDF](../../../../editions/en/ch10.pdf#page=91); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=113). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
