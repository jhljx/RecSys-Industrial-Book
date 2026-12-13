---
id: ch21-uncertainty-loss-weight
title: Homoscedastic-uncertainty task weights
chapter: 21
prerequisites: [multi-objective]
---

## Definition

Learn a sample-independent noise parameter for each task, using the corresponding likelihood to form loss weights and a log-variance constraint.

## Core judgment

Learned weights reflect task-noise assumptions and loss forms, not business value. Classification and regression have different derivations; do not apply one coefficient formula indiscriminately.

## Engineering checks

Check task likelihoods, log-variance parameters, and regularization terms. Monitor weights, raw losses, and per-task validation metrics, and compare with fixed weights. Ensure that missing labels do not mislead noise parameters through zero losses; check the numerical range of exponentials.

## Book evidence

English edition: `ch21.pdf`, PDF pages 105–107 (Section 21.5.1.1); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 95–97 (Section 21.5.1; focus: Section 21.5.1.1). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Assess label noise, sample volume, and business importance separately. Training weights cannot directly replace online ranking-fusion weights.
