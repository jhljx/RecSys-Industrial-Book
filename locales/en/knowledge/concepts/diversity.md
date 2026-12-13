---
lang: en
id: diversity
title: List Diversity Objectives and Similarity Definitions
chapter: 7
prerequisites: [reranking]
---

## Definition
List diversity expresses differences across topics, creators, or content representations. Its meaning depends on the comparison scope and similarity measure.

## Core judgment
First define the repetition to prevent: topics, creators, representations, or similar neighboring items. Without an explicit similarity measure and display window, a diversification algorithm cannot address a specific experience problem. This card defines objectives rather than selecting MMR, DPP, or SSD.

## Engineering checks
Fix similarity features, the observation window, and relevance-loss guardrails. Monitor topic and creator coverage, adjacent repetition, negative feedback, and excessive diversification under strong user intent.

## Book evidence
Original Chinese edition: `第七章-重排模块.pdf`, PDF pages 9–10, section 7.5. English preview: `ch07.pdf`, PDF pages 8–9. [English PDF](../../../../editions/en/ch07.pdf); [Chinese PDF](../../../../editions/en/ch07.pdf#page=8).

## Extended guidance
Constraint strength may vary by request intent. Validate it experimentally rather than setting thresholds solely from site-wide average diversity.
