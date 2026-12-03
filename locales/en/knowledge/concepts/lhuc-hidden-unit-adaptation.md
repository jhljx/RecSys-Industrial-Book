---
id: lhuc-hidden-unit-adaptation
title: Hidden-Unit Contribution Adaptation in LHUC
chapter: 15
prerequisites: [feature-engineering]
lang: en
---

## Definition
LHUC adds condition-dependent amplitude coefficients to hidden units in a shared network, adapting to speakers or environments by scaling activations without copying the full base network.

## Key judgment
Hidden-unit contributions can be adjusted independently above a shared backbone. This inspires conditioning intermediate recommendation representations on users or scenarios, but LHUC originally adapts acoustic models and is not evidence of measured recommendation gains.

## Engineering checks
Compare shared-backbone and layer-wise gating parameter counts and latency. Inspect coefficient distributions, saturation, and low-data cohorts, and ensure conditioning information is available at inference.

## Book evidence
English preview: `ch15.pdf`, PDF pages 24–25. Original Chinese edition: `第十五章-特征工程.pdf`, PDF pages 32–33. [English PDF](../../../../editions/en/ch15.pdf#page=24); [Chinese PDF](../../../../ch15%20特征工程/第十五章-特征工程.pdf#page=32).

## Extended guidance
Transfer from speech to recommendation requires new validation of conditions, cohort fairness, and online budgets. PEPNet’s Gate NU is related but is not identical to LHUC.
