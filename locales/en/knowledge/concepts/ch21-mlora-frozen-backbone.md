---
id: ch21-mlora-frozen-backbone
title: MLoRA frozen shared backbone and domain low-rank increments
chapter: 21
prerequisites: [feature-crossing-deep-ranking]
---

## Definition

First train a shared multidomain backbone, then freeze the shared components and learn only domain-specific low-rank matrix increments to adapt each domain with fewer additional parameters.

## Core judgment

Rank determines adaptation capacity, and the freezing boundary determines whether shared knowledge is preserved. Counting only adapters is insufficient to quantify parameter savings; domain count and runtime branch management also affect total cost.

## Engineering checks

Check parameter freezing and optimizer groups in both stages. Compute r(d_in+d_out) parameters per layer and compare with full domain matrices. Sweep rank, data volume, and domain count; record per-domain quality and P99 latency, and verify version binding between domain adapters and the backbone.

## Book evidence

English edition: `ch21.pdf`, PDF pages 65–69 (Section 21.3.6); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 60–64 (Section 21.3.6). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Determine training volume, update frequency, and fallback for new domains from business requirements. Few low-rank parameters do not guarantee equal quality for every domain.
