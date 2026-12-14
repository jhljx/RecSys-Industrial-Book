---
id: ch21-multi-scenario-modeling
title: Multi-scenario modeling
chapter: 21
prerequisites: [ch21-multi-task-modeling]
---

## Definition
Use common information across business scenarios in one model while preserving scenario-specific distributions, parameter states, and preferences.

## Core judgment
HMoE, STAR, AFT, SASS, HierRec, MLoRA, MultiLoRA, and ADS address scenario differences through prediction fusion, domain states, feature transfer, scenario vectors, hierarchical conditioning, low-rank parameters, and sequence adaptation. Scenarios and prediction tasks are distinct axes.

## Engineering checks
Compare independent, pooled, and adaptive models by scenario. Check negative transfer in sparse scenarios and consistency of domain parameters, normalization states, and scenario-vector versions.

## Book evidence
English edition: `ch21.pdf`, PDF pages 41–79 (Section 21.3); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 39–72 (Section 21.3). These are Chinese physical pages, not English citations.

## Extended guidance
This card provides a cross-method selection entry; method-specific cards retain individual mechanisms. Business tasks, scenario definitions, and runtime budgets depend on the application.
