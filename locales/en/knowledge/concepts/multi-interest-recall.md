---
id: multi-interest-recall
title: Multi-Interest Retrieval
chapter: 10
prerequisites: [sequential-recall]
lang: en
---

## Definition
Represent a user with several vectors or interest states and retrieve candidates from different interest directions.

## Core judgment
One vector can collapse distinct interests. Gains should appear as additional unique candidates, beyond the effect of issuing more queries.

## Engineering checks
Compare coverage and downstream retention by behavior richness; bound interest count, duplicate candidates, index requests, and tail latency.

## Book evidence
English preview: `ch10.pdf`, PDF pages 80–88. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 100–108. [English PDF](../../../../editions/en/ch10.pdf#page=80); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=100). Pagination is independent between editions.

## Extended guidance
A simple fallback for low-activity users and monitoring of interest collapse are additional serving conditions that require validation.
