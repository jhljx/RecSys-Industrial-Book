---
lang: en
id: ab-experiment
title: A/B Experiments
chapter: 3
prerequisites: [offline-online-evaluation]
---

## Definition

A/B experimentation randomly assigns traffic to strategy groups and compares outcomes under consistent metric definitions.

## Core judgment

Randomization establishes a causal comparison between a strategy and changes in business metrics. It is central evidence for online recommendation evaluation.

## Engineering checks

Specify the experimental unit, allocation, sample size, guardrails, mutual exclusions, stopping conditions, and rollback on anomalies.

## Book evidence

English preview: `ch03.pdf`, PDF pages 6–7. Original Chinese edition: `第三章-推荐系统评价体系.pdf`, PDF pages 6–7. [Chinese source](../../../../ch03%20推荐系统评价体系/第三章-推荐系统评价体系.pdf#page=6); [English preview](../../../../editions/en/ch03.pdf). These page coordinates are for the Chinese PDF.

## Extended guidance

Statistical significance is not the same as business value. Check effect size, long-term impact, and consistency across cohorts.
