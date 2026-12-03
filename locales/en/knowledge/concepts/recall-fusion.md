---
lang: en
id: recall-fusion
title: Retrieval Fusion
chapter: 4
prerequisites: [multi-recall]
---

## Definition

Retrieval fusion merges channel outputs into a downstream-consumable set, recording source identifiers, deduplicating items, and allocating counts.

## Core judgment

Fusion handles deduplication, quotas, and source balance so high-volume channels do not crowd out other signals.

## Engineering checks

Define the deduplication key, quota priorities, truncation order, and fallback for empty channels.

## Book evidence

English preview: `ch04.pdf`, PDF pages 7–9, section 4.4. Original Chinese edition: `第四章-召回与过滤模块.pdf`, PDF page 10. [English PDF](../../../../editions/en/ch04.pdf#page=7).

## Extended guidance

Tune fusion parameters jointly with downstream pre-ranking capacity.
