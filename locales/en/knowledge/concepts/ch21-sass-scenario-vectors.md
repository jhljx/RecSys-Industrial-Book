---
id: ch21-sass-scenario-vectors
title: SASS cross-scenario contrast and scenario-specific vector stores
chapter: 21
prerequisites: [two-tower]
---

## Definition

Pretrain on cross-scenario views of the same user or item, then fine-tune using scenario matching and a global auxiliary loss. ML-SAT gates shared information layer by layer to generate scenario-specific user and item vectors.

## Core judgment

Aligning entities in pretraining does not erase scenario differences. Online retrieval uses scenario-specific vectors; the global output primarily supplies auxiliary training supervision.

## Engineering checks

Check cross-scenario entity mapping, positive/negative pairs, and behavior windows. Ablate pretraining, transfer gates, and the global auxiliary term. Verify that user vectors match item-vector stores by scenario; test wrong-scenario indexes, delayed updates, and per-scenario Recall.

## Book evidence

English edition: `ch21.pdf`, PDF pages 55–61 (Section 21.3.4); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 52–57 (Section 21.3.4). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Bind vector stores to scenario, model, and data versions. Identity consistency of contrastive positives does not imply identical preferences across scenarios.
