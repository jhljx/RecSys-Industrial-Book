---
id: ch22-downstream-preference-alignment
title: Downstream Ranking Preference Alignment
chapter: 22
prerequisites: [ch22-cross-stage-targets]
lang: en
---

## Definition
Preserve candidates valuable to downstream ranking and maintain preference alignment as selection and exposure conditions change.

## Key judgment
COPR uses chunk alignment and GRACE studies Top-K generalization; the common decision is how downstream preferences constrain upstream ranking.

## Engineering checks
Fix inputs, training samples, and serving budgets. Compare cohort gains, objective trade-offs, training-serving consistency, and inference cost.

## Book evidence
English preview: `ch22.pdf`, PDF pages 6–11. [English PDF](../../../../editions/en/ch22.pdf#page=6).

Corresponding sections: 22.1.3.

## Extended guidance
This grouping explains a common problem and decision; it does not imply identical architectures or experimental results.
