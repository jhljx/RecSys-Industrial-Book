---
id: ch30-primary-auxiliary-constraints
title: Prioritizing a Primary Objective with Auxiliary Return Constraints
chapter: 30
prerequisites: [rl-recsys]
lang: en
---

## Definition

Improve a primary business objective while setting acceptable cumulative-return floors for other objectives.

## Key judgment

When primary and auxiliary roles are clear, constraints express business intent more directly than fixed weighting. TSCAC uses auxiliary policies to limit primary-policy deviation; policy proximity must still be evaluated alongside actual auxiliary returns.

## Engineering checks

- Specify each objective’s direction, return floor, evaluation window, and permitted violation rate.
- Compare primary-only optimization, weighted rewards, and a two-stage constrained policy; check cohort degradation in auxiliary objectives and infeasible constraints.

## Book evidence

English preview: `ch30.pdf`, PDF pages 5–6 (Section 30.2.2).

English preview: `ch30.pdf`, PDF pages 16–19 (Section 30.3.4).

## Extended guidance

KL and action distance are training-constraint proxies, not measurements of business return floors. Business owners must specify constraint thresholds and priorities.
