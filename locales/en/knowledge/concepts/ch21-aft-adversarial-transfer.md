---
id: ch21-aft-adversarial-transfer
title: AFT cross-domain preference transfer and adversarial negatives
chapter: 21
prerequisites: [target-attention-ranking]
---

## Definition

The generator uses cross-domain behaviors and target-domain information to produce training candidates. The discriminator predicts target-domain clicks through item-level and domain-level preference transfer. Adversarial training and a negative MMD term promote negative-sample diversity.

## Core judgment

The generator's Top-K primarily constructs training negatives and must not be equated with final online recommendations. The sign of the MMD term determines whether the generated and clicked sets are pulled together or pushed apart.

## Engineering checks

Check the target-domain mask and generated-candidate validity, policy-gradient rewards, the negative MMD sign, and the generator/discriminator training ratio. Compare random negatives, generated negatives, and the diversity term. Confirm that the serving path uses the discriminator for prediction.

## Book evidence

English edition: `ch21.pdf`, PDF pages 50–55 (Section 21.3.3); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 47–52 (Section 21.3.3). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Validate training stability and whether generated negatives contain potential positives using data. Candidate counts in the paper's experiments are not capacity commitments.
