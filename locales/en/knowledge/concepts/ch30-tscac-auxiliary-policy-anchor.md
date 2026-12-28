---
id: ch30-tscac-auxiliary-policy-anchor
title: Auxiliary Policy Anchors and Two-Stage Constrained Updates
chapter: 30
prerequisites: [ch30-primary-auxiliary-constraints]
lang: en
---

## Definition

First learn policies for auxiliary objectives, then use their action preferences to constrain optimization of the primary policy.

## Key judgment

TSCAC uses KL constraints for stochastic policies and action similarity in its deterministic extension. The chapter’s basic request-level action is a recommended video; it should not be described as necessarily producing fusion coefficients.

## Engineering checks

- Verify that each auxiliary actor is trained for its own objective; freeze or version policy anchors when changing stages.
- Record multipliers, KL or action distance, primary returns, and auxiliary return floors together; check importance-ratio variance.

## Book evidence

English preview: `ch30.pdf`, PDF pages 16–19 (Section 30.3.4).

## Extended guidance

Action similarity and first-order importance corrections are approximations. Proximity to auxiliary policies cannot replace evidence that actual constraints are met.
