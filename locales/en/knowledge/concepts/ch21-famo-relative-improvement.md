---
id: ch21-famo-relative-improvement
title: FAMO relative loss improvement and inexpensive weight updates
chapter: 21
prerequisites: [multi-objective]
---

## Definition

Approximate the information needed to optimize combination weights using changes in log losses before and after a task update. Adjust model updates through Softmax logits and normalized loss coefficients.

## Core judgment

Losses passed to the logarithm must be positive. Softmax combination weights and the final loss coefficients are not the same values. The method saves storage of complete task gradients but still requires reliable measurement of loss changes.

## Engineering checks

Check the loss-shift lower bound, epsilon, coefficient normalization, and logit decay. Compare pre-update and post-update losses under the same evaluation protocol so that sample changes are not mistaken for training improvement. Record final task gains, GPU memory, step time, and restored weight state.

## Book evidence

English edition: `ch21.pdf`, PDF pages 109–112 (Section 21.5.1.3); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 99–102 (Section 21.5.1; focus: Section 21.5.1.3). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Random batches and stochastic layers can contaminate loss differences; specify the measurement strategy. Low overhead does not imply strict common descent for every task at every step.
