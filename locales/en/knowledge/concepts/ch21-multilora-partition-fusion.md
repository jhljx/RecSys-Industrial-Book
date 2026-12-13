---
id: ch21-multilora-partition-fusion
title: MultiLoRA natural- and auxiliary-domain fusion
chapter: 21
prerequisites: [ch21-mlora-frozen-backbone]
---

## Definition

Train low-rank adapters separately for natural and auxiliary domains. Route the same sample through both partitions to obtain adaptation outputs, then combine them through an attention fusion module.

## Core judgment

Auxiliary domains should improve within-partition consistency while retaining sufficient samples. More domains or fusion branches do not replace validation of partition effectiveness.

## Engineering checks

Check freezing boundaries in pretraining, adaptation, and fusion, domain normalization, and dual routing of samples. Compare SingleLoRA, fixed fusion, and dynamic fusion; report auxiliary-domain support, segment-level gains, adapter storage, and inference cost.

## Book evidence

English edition: `ch21.pdf`, PDF pages 69–74 (Section 21.3.7); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 64–68 (Section 21.3.7). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Business requirements determine auxiliary partition criteria and the availability of online routing features. Retain a shared-model fallback for sparse intersecting groups.
