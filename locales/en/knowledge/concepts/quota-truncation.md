---
lang: en
id: quota-truncation
title: Quotas and Candidate Truncation
chapter: 5
prerequisites: [pre-ranking]
---

## Definition

A quota limits candidate counts for a source or category; truncation restricts a candidate set to a prescribed size at a specified stage.

## Core judgment

Within a computation budget, these controls determine which source and business candidates reach downstream models and thus which distribution those models see.

## Engineering checks

Record per-source guarantees, quality before and after truncation, downstream Top-K retention, quota conflicts, and empty-result risk.

## Book evidence

English preview: `ch05.pdf`, PDF pages 11–13. Original Chinese edition: `第五章-粗排模块.pdf`, PDF pages 12–14. [English PDF](../../../../editions/en/ch05.pdf).

## Extended guidance

Static quotas can fail as traffic and supply drift. Dynamic policies need stability constraints and rollback thresholds.
