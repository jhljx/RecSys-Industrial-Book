---
id: ch21-aesm2-expert-selection
title: AESM² automatic selection of specific and shared experts
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

At both the scenario and task levels, select specific and shared experts using KL distances from expert score distributions to one-hot and uniform targets, respectively, then perform gated computation over Top-K sets.

## Core judgment

Specific and shared experts use different targets; replacing both with a uniform load constraint changes the method. The normalization axis for expert distributions also differs from that of the final gate.

## Engineering checks

Check the KL direction, negative-KL ranking, the union of the two Top-K sets, and masks for unselected experts. Observe expert coverage, selection fluctuations, and auxiliary losses. Ablate the two constraints separately; verify shared parameters and independent inputs in the stacked task layers.

## Book evidence

English edition: `ch21.pdf`, PDF pages 85–91 (Section 21.4.2); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 78–83 (Section 21.4.2). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Whether Top-K routing reduces actual computation depends on sparse execution support. Also check expert congestion and fallback when a weak scenario has no available expert.
