---
id: ch30-reward-value-alignment
title: Aligning Multiobjective Rewards with Actual User Value
chapter: 30
prerequisites: [rl-recsys]
lang: en
---

## Definition

Convert feedback with different units, densities, and delays into learnable rewards while retaining independent checks against real business objectives.

## Key judgment

Scalarization defines the training interface and cumulative return aggregates over time; neither automatically aligns proxies with user satisfaction. Define real value and observation windows before choosing normalization, auxiliary rewards, or constraints.

## Engineering checks

- List each component’s raw label, units, observation window, missing-data state, and normalization version.
- Track total rewards and raw business metrics together; check whether dense objectives suppress sparse ones and whether long-term labels have matured.

## Book evidence

English preview: `ch30.pdf`, PDF pages 4–6 (Section 30.2).

## Extended guidance

Reward weights encode business tradeoffs. Data correlations and value-network outputs alone are insufficient evidence of causal value.
