---
id: swing-common-user-penalty
title: Swing Common-User Denoising
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
Swing penalizes interaction overlap between common users in item co-occurrence, reducing spurious similarity caused by highly active users.

## Core judgment
When popular items share many users but poorly distinguish interests, compare Swing and ItemCF on long-tail coverage. Excessive penalties can suppress valid popular interests.

## Engineering checks
Inspect neighbor quality by user activity and item popularity, and check the cost of updating common-user sets online.

## Book evidence
English preview: `ch10.pdf`, PDF pages 7–13. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 9–15. [English PDF](../../../../editions/en/ch10.pdf#page=7); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=9). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
