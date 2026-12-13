---
id: ch21-stem-forward-backward
title: STEM forward sharing and backward isolation
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

Combine shared and task-specific embeddings with expert networks. All Forward Task-specific Backward allows reads of other tasks' specific expert outputs while stopping cross-task gradients back to those experts.

## Core judgment

Allowing information into the current prediction and allowing the current loss to rewrite its source are two distinct permissions. Stop Gradient isolates the latter, while shared experts still receive supervision from all tasks.

## Engineering checks

Backpropagate a single task's loss and inspect gradients for its embeddings, other tasks' specific experts, and shared experts. Confirm in the forward pass that isolated outputs still participate in fusion. Independently ablate shared embeddings, specific embeddings, and gradient stopping, and compare memory use.

## Book evidence

English edition: `ch21.pdf`, PDF pages 21–24 (Section 21.1.6); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 21–24 (Section 21.1.6). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Parameter isolation must be reflected in optimizer parameter groups and the gradient graph; module names alone are insufficient. With large vocabularies, task-specific embedding cost may dominate model selection.
