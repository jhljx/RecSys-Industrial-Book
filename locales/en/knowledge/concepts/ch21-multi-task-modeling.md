---
id: ch21-multi-task-modeling
title: Multi-objective and multi-task modeling
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition
Jointly learn click, conversion, duration, or other prediction tasks in one model, choosing shared representations, task-specific parameters, and information-sharing scope.

## Core judgment
SNR, AdaTT, STEM, and HoME address sharing structures and task-specific information; ESMM, ESCM², and DCMT address post-click label dependence and entire-space supervision. Diagnose sharing scope separately from supervision bias.

## Engineering checks
Audit label observability, task gradient paths, and shared parameters. Report prediction and calibration by task, comparing independent-task, fully shared, and selectively shared baselines.

## Book evidence
English edition: `ch21.pdf`, PDF pages 1–28 (Section 21.1); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 1–27 (Section 21.1). These are Chinese physical pages, not English citations.

## Extended guidance
This card provides a cross-method selection entry; method-specific cards retain individual mechanisms. Business tasks, scenario definitions, and runtime budgets depend on the application.
