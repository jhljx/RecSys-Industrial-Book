---
id: fusion-grid-random-search
title: Grid and Random Search for Fusion
chapter: 25
prerequisites: [value-fusion-compensation]
lang: en
---

## Definition
Grid search enumerates specified parameter combinations of a fixed formula; random search samples configurations within bounds.

## Key judgment
Grids suit few discrete parameters but grow exponentially; random search covers more regions under a fixed budget.

## Engineering checks
Specify bounds, feasible parameters, and evaluation budgets; repeat evaluation on the same request logs and record seeds, candidate counts, and optimum stability.

## Book evidence
English preview: `ch25.pdf`, PDF pages 4. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 4–5. [English PDF](../../../../editions/en/ch25.pdf#page=4); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=4).

## Extended guidance
Neither uses past outcomes to predict the next configuration. Expensive online evaluation needs budget limits.
