---
lang: en
id: feedback-loop
title: Recommendation Feedback Loop
chapter: 1
prerequisites: [industrial-recsys-scope]
---

## Definition

A recommendation feedback loop is the cycle in which displayed results influence user behavior, and recorded behavior subsequently informs model and strategy updates.

## Core judgment

Recommendations change exposure and behavior. That behavior becomes future training data, so optimization operates within a continuously evolving data-generation loop.

## Engineering checks

Distinguish naturally occurring behavior from strategy-induced behavior. Record impressions, clicks, consumption, and negative feedback, and monitor distribution shifts after strategy changes.

## Book evidence

English preview: `ch01.pdf`, PDF pages 4–9. Original Chinese edition: `第一章-推荐系统概述.pdf`, PDF pages 5–10. [Chinese source](../../../../ch01%20推荐系统概述/第一章-推荐系统概述.pdf#page=5); [English preview](../../../../editions/en/ch01.pdf#page=4).

## Extended guidance

Assess feedback-loop strength through cohorts, time windows, and controlled experiments. Offline correlation alone is insufficient.
