---
id: behavior-feedback-contrast
title: Behavior Feedback Contrastive Objectives
chapter: 20
prerequisites: [target-attention-ranking]
lang: en
---

## Definition
Feedback-based contrastive objectives provide historical representations and selection signals.

## Key judgment
Clicks and long viewing are not synonymous; short viewing differs from explicit negatives. Preserve behavior semantics and target labels.

## Engineering checks
Check pair construction, cross-user false negatives, and augmented labels; fix main-task weights and compare cohort gains.

## Book evidence
English preview: `ch20.pdf`, PDF pages 1–10. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 1–12. [English PDF](../../../../editions/en/ch20.pdf#page=1); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=1).

## Extended guidance
Validate using actual traffic and objectives; one offline score is insufficient.
