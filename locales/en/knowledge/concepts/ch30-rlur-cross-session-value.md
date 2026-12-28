---
id: ch30-rlur-cross-session-value
title: Separate Values for Cross-Session Retention and Immediate Feedback
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions, ch30-reward-horizon-contract]
lang: en
---

## Definition

Use requests as decision steps, estimate return-time costs and immediate-feedback values separately, and continue future value across session boundaries.

## Key judgment

RLUR seeks to shorten the interval between leaving and returning. Discounting is one within sessions and applies across sessions. Separate retention and immediate critics avoid treating time costs and behavioral benefits as rewards with the same optimization direction.

## Engineering checks

- Trace connections from the last request to the first request of the next session; check missing returns and the minimization direction of time costs.
- Check boundary discounting step by step and evaluate return-visit/immediate-feedback tradeoffs by user-activity cohort.

## Book evidence

English preview: `ch30.pdf`, PDF pages 14–16 (Section 30.3.3).

## Extended guidance

A user who has not returned does not have a known infinite or zero return time. Training windows, censoring, and delayed backfills require separate design.
