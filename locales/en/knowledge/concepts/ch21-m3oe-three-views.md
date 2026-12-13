---
id: ch21-m3oe-three-views
title: M³oE fusion of shared, domain, and task views
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

Arrange shared, domain, and task experts in parallel. Fuse within each view first, then combine the three representations using learnable coefficients and feed domain–task-specific prediction towers.

## Core judgment

Domain and task experts provide different information sources, and second-level weights control view contributions. View coefficients are not business-objective weights.

## Engineering checks

Check expert indexing for each domain–task combination and cross-domain sharing of task experts. Ablate cross-domain transfer, cross-task transfer, and second-level fusion separately. Record coefficients, gradients, combination-level gains, and weak-domain performance; measure parameter growth with domain and task counts.

## Book evidence

English edition: `ch21.pdf`, PDF pages 95–99 (Section 21.4.4); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 87–91 (Section 21.4.4). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

A multiview structure does not automatically eliminate negative transfer. Missing task labels require explicit supervision masks and acceptance checks at the combination level.
