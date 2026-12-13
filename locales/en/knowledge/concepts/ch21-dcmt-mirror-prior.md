---
id: ch21-dcmt-mirror-prior
title: DCMT mirrored counterfactuals and the complementary prior
chapter: 21
prerequisites: [ch21-escm2-risk-correction]
---

## Definition

Use factual and counterfactual CVR branches, combining click and nonclick propensity weighting, mirrored labels, and a soft complementarity constraint to organize CVR training over the entire space.

## Core judgment

Mirrored labels come from a model prior and are not real counterfactual observations. The complementarity constraint, propensity estimation, and weight stability on both sides jointly determine whether the nonclick space can be used reliably.

## Engineering checks

Check labels and SNIPS normalization separately in the two spaces; keep propensities away from 0 and 1. Record complementarity residuals, weight tails, and individual-task calibration. Ablate mirrored supervision and the complementarity constraint; verify that inference computes CTCVR using only factual CVR.

## Book evidence

English edition: `ch21.pdf`, PDF pages 12–19 (Section 21.1.4); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 12–18 (Section 21.1.4). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Independently validate whether the business supports the complementary prior. Even when SNIPS reduces the influence of extreme weights, check finite-sample bias.
