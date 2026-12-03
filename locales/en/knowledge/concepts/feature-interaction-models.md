---
id: feature-interaction-models
title: Selecting Feature Interaction Models
chapter: 15
prerequisites: [feature-engineering]
lang: en
---

## Definition
Feature interaction models express user–item combinations through explicit crosses, field attention, bilinear functions, co-action, and related structures.

## Key judgment
DCN, AutoInt, FiBiNet, and AFN model different interaction forms. Compare them with field count, sparsity, and online budgets in mind.

## Engineering checks
Fix the feature set, ablate interaction components, and record long-tail gains, lookup costs, and P99 latency.

## Book evidence
English preview: `ch15.pdf`, PDF pages 9–23. Original Chinese edition: `第十五章-特征工程.pdf`, PDF pages 13–29. [English PDF](../../../../editions/en/ch15.pdf#page=9); [Chinese PDF](../../../../ch15%20特征工程/第十五章-特征工程.pdf#page=13).

## Extended guidance
Method-specific concept cards associated with paper nodes explain each operator in more detail.
