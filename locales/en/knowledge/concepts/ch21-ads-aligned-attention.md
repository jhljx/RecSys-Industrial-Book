---
id: ch21-ads-aligned-attention
title: ADS position-aligned matching and CTR supervision
chapter: 21
prerequisites: [ch21-ads-chunk-query]
---

## Definition

Map the PSRG sequence and PCRG queries to aligned Q, K, and V. Match Q_t with K_t at each position, aggregate using a Softmax over positions, and predict CTR jointly with conventional features.

## Core judgment

This produces T position scores and must not be implemented as full T×T self-attention. The representation generators are trained through CTR supervision; private queries do not require separate labels.

## Engineering checks

Check Q/K position alignment, the scaling denominator, the Softmax axis, and padding masks. Test empty and variable-length sequences. Ablate PSRG, PCRG, and their combination separately; confirm that the CTR loss reaches both generation networks and measure the complete serving path.

## Book evidence

English edition: `ch21.pdf`, PDF pages 78–79 (Section 21.3.8.3); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 72–72 (Section 21.3.8; focus: Section 21.3.8.3). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Changing the attention structure or scaling rule creates a method variant and should be recorded separately. The implementer must specify empty-sequence fallback and the computation budget.
