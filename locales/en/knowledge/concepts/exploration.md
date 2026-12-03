---
id: exploration
title: Exploration and Exploitation
chapter: 28
prerequisites: [cold-start]
lang: en
---

## Definition
Exploration selects content with insufficient information to observe feedback; exploitation chooses content supported by current estimates.

## Key judgment
Exploration trades some known value for information, while exploitation favors current estimated value. Both are constrained by risk budgets.

## Engineering checks
Record propensities, reasons for exploration, budget consumption, and long-term return.

## Book evidence
English preview: `ch28.pdf`, PDF pages 8–9. Original Chinese edition: `第二十八章-强化学习推荐场景.pdf`, PDF pages 13. [English PDF](../../../../editions/en/ch28.pdf#page=8); [Chinese PDF](../../../../ch28%20强化学习推荐场景/第二十八章-强化学习推荐场景.pdf#page=13).

## Extended guidance
Without logged action probabilities, counterfactual evaluation has limited credibility.
