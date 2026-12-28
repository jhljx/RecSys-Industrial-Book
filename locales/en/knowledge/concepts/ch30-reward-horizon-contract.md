---
id: ch30-reward-horizon-contract
title: Immediate Feedback and Long-Term Return Windows
chapter: 30
prerequisites: [ch30-reward-value-alignment, ch30-mdp-decision-horizon]
lang: en
---

## Definition

Define current-decision behavioral feedback separately from delayed signals such as later consumption and return visits, and specify when each enters the return.

## Key judgment

Cumulative session feedback and cross-session return visits cover different horizons. Immediate feedback provides dense supervision but cannot be equated directly with long-term satisfaction.

## Engineering checks

- Define label-maturity windows for immediate, session, and return-visit labels, and check for duplicate rewards.
- Compare short-term feedback, consumption depth, and return visits together to ensure gains are not limited to an easier proxy.

## Book evidence

English preview: `ch30.pdf`, PDF pages 4–5 (Section 30.2.1).

## Extended guidance

Duplicate attribution across windows and censoring users who have not returned are additional engineering issues that require explicit data contracts.
