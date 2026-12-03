---
lang: en
id: creator-side-recommendation
title: Creator-Side Recommendation and Supply Exposure
chapter: 2
prerequisites: [hybrid-architecture]
---

## Definition

Creator-side recommendation starts with content or a creator and finds potentially interested users, matching supply to an audience.

## Core judgment

Consumer-side recommendation finds content for users; creator-side recommendation finds audiences for content. Supply growth and long-tail exposure require explicit rules for merging creator-side candidates into the main user-side pipeline, rather than treating exposure needs as an individual relevance score.

## Engineering checks

Check audience matching, exposure quotas, and consumer-experience guardrails. Record conflicts, incremental coverage, and negative feedback to keep supply objectives from displacing main-pipeline quality.

## Book evidence

English translation preview: `ch02.pdf`, PDF pages 10–11. English and Chinese pagination are independent. [English PDF](../../../../editions/en/ch02.pdf).

Original Chinese edition: `第二章-推荐系统架构.pdf`, PDF pages 12–15, Section 2.5 and its connection to consumer-side recommendation. [Chinese source](../../../../ch02%20推荐系统架构/第二章-推荐系统架构.pdf#page=12); [English preview](../../../../editions/en/ch02.pdf).

## Extended guidance

Creator entitlements and supply cold-start goals depend on the business. Cohort experiments should assess ecosystem gains alongside consumption losses.
