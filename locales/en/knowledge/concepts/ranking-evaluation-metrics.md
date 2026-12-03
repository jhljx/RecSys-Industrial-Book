---
lang: en
id: ranking-evaluation-metrics
title: Global Discrimination and Top-of-List Evaluation
chapter: 3
prerequisites: [offline-online-evaluation]
---

## Definition

Ranking evaluation comprises measures of sample discrimination, ordering within a request, and quality at the top of a list.

## Core judgment

Global AUC and request-level top-of-list metrics assess different qualities. Choose offline admission metrics according to retrieval, ranking, and calibration responsibilities rather than replacing the entire funnel with one score.

## Engineering checks

Fix data splits, candidate pools, and request grouping. Report recall, AUC, NDCG, and cohort sample counts together. Verify treatment of requests with empty labels and top-of-list truncation.

## Book evidence

English preview: `ch03.pdf`, PDF pages 1–4. Original Chinese edition: `第三章-推荐系统评价体系.pdf`, PDF pages 1–4, Section 3.1. [Chinese source](../../../../ch03%20推荐系统评价体系/第三章-推荐系统评价体系.pdf#page=1); [English preview](../../../../editions/en/ch03.pdf). The two editions have independent pagination.

## Extended guidance

When metrics change, retain the old definition for comparison to distinguish measurement changes from actual model gains.
