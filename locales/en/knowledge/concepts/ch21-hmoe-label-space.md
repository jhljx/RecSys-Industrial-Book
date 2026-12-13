---
id: ch21-hmoe-label-space
title: HMoE label-space fusion and scenario gradient constraints
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

First extract implicit relationships using shared experts and scenario towers, then gate and fuse predictions from each scenario to learn complementary scenario relationships explicitly in label space.

## Core judgment

Samples from the current scenario can read other scenario towers' outputs, but must not directly update those scenario-specific towers through those outputs. Shared experts are still trained jointly through each scenario's own path.

## Engineering checks

Check tower output scales and scenario-gate normalization. Use single-scenario batches to test gradient isolation of other scenario towers and effective updates of shared experts. Compare per-scenario gains from a single tower and cross-scenario fusion, and measure the inference cost of all towers.

## Book evidence

English edition: `ch21.pdf`, PDF pages 42–45 (Section 21.3.1); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 40–43 (Section 21.3.1). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Complementarity of scenario predictions requires compatible labels and feature systems. Unvalidated cross-domain scores cannot directly be interpreted as interchangeable probabilities.
