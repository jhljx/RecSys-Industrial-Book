---
id: ch30-batchrl-action-support
title: Behavioral Support Constraints for Offline Fusion Policies
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions, ch30-state-action-contract]
lang: en
---

## Definition

Restrict offline fusion search with a distribution that generates historical actions and bounded perturbations, reducing extrapolation to actions without feedback.

## Key judgment

In BatchRL-MTF, a CVAE generates candidates near the historical distribution, a perturbation network provides local improvement, and the minimum of two Q estimates mitigates overestimation. These mechanisms cannot supply feedback for completely unsupported actions.

## Engineering checks

- Check historical action coverage, CVAE reconstruction, and perturbation magnitude for each user state.
- Compare the behavior policy with candidates without perturbation or support constraints; examine Q overestimation and offline-evaluation stability.

## Book evidence

English preview: `ch30.pdf`, PDF pages 7–10 (Section 30.3.1).

## Extended guidance

Model distance cannot replace actual behavioral support. Returns within the supported region still require credible evaluation or controlled experiments.
