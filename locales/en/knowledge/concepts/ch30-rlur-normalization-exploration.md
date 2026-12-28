---
id: ch30-rlur-normalization-exploration
title: Normalizing Return-Time Scales and Exploring Novel States
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions, ch30-reward-value-alignment]
lang: en
---

## Definition

Normalize delayed costs against a predicted return-time reference scale, and add exploration signals for rare behavioral states through RND errors.

## Key judgment

Normalization addresses differences in user cost scales; RND addresses state coverage. Both are auxiliary mechanisms: predicted reference times and novel states do not themselves measure satisfaction.

## Engineering checks

- Check return-time quantile thresholds, binary-classifier calibration, normalization denominators, and clipping rates.
- Freeze the RND target network; report intrinsic rewards, actual feedback, and action distributions by activity cohort, and ablate the mechanisms separately.

## Book evidence

English preview: `ch30.pdf`, PDF pages 14–16 (Section 30.3.3).

## Extended guidance

The lower bound on expected return time is a reference scale rather than an exact prediction. Verify density ratios, sample weights, and minimization directions in the actual offline soft-regularization implementation.
