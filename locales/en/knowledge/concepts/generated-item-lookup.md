---
lang: en
id: generated-item-lookup
title: Generated-ID to Servable-Item Retrieval
chapter: 9
prerequisites: [semantic-id, generative-token-objective]
---

## Definition
Retrieval parses generated discrete identifiers and maps them to actual inventory items.

## Core judgment
A generated token sequence is not yet displayable content. Valid semantic IDs must map to inventory items, with duplicate and missing mappings handled before comparison with traditional retrieval.

## Engineering checks
Track SID validity, mapping success, candidate count after deduplication, item status, and codebook/mapping versions. Define fallbacks for empty results and stale content.

## Book evidence
English preview: `ch09.pdf`, PDF pages 12–14. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 12–14. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
Roll out the generator and mapping index under a shared version so valid tokens are not misclassified during migration.
