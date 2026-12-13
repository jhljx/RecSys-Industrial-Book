---
id: ch21-aitm-stage-transfer
title: AITM stage-vector transfer and expectation calibration
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

Along a multistep conversion chain, pass high-level vectors from preceding tasks to subsequent tasks, fuse them through attention, and calibrate adjacent end-to-end stage probabilities with a one-sided penalty.

## Core judgment

End-to-end stage probabilities should be nonincreasing along the chain; conditional conversion rates do not share this constraint. A calibration penalty does not structurally guarantee monotonicity for every sample.

## Engineering checks

Define each stage's events and label semantics before checking vector-transfer direction. Measure adjacent-probability violation rates and ablate the transfer module and calibrator separately. Check observation windows for late labels independently and compare gains for sparse downstream tasks.

## Book evidence

English edition: `ch21.pdf`, PDF pages 33–36 (Section 21.2.2); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 32–35 (Section 21.2.2). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

AITM does not correct delayed feedback. Feedback maturity and label backfilling remain responsibilities of the data pipeline.
