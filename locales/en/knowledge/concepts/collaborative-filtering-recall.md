---
id: collaborative-filtering-recall
title: Collaborative-Filtering Retrieval
chapter: 10
prerequisites: [multi-recall]
lang: en
---

## Definition
Find candidates from historical user–item interactions using similarities between users or items.

## Core judgment
Interaction neighborhoods provide an interpretable, easy-to-iterate baseline. Sparsity, popularity bias, and refresh rates determine the choice of ItemCF, UserCF, or more complex variants.

## Engineering checks
Compare coverage, incremental retrieval, and update cost across user-activity and item-popularity groups; check similarity calculations and popularity amplification.

## Book evidence
English preview: `ch10.pdf`, PDF pages 1–19. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 2–23. [English PDF](../../../../editions/en/ch10.pdf#page=1); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=2). Pagination is independent between editions.

## Extended guidance
Compare against two-tower retrieval on the same requests and candidate budget to avoid attributing channel-coverage differences to the model.
