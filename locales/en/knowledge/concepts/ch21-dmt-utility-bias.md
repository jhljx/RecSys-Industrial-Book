---
id: ch21-dmt-utility-bias
title: DMT multiple-behavior interests and utility–bias separation
chapter: 21
prerequisites: [target-attention-ranking]
---

## Definition

Encode click, add-to-cart, and order interests separately and predict jointly using a target-guided Transformer and MMoE. A Bias DNN explains position and neighboring-context biases during training.

## Core judgment

Training uses the utility logit and bias components, while online ranking uses the utility branch. Outputting display bias at serving time breaks this separation. Training-loss weights must also be distinguished from business fusion weights.

## Engineering checks

Check time cutoffs and label leakage in multiple-behavior sequences, and confirm the source of Bias DNN inputs. Verify training and inference output paths; ablate behavior and bias branches. Report calibration and ranking gains by display position and neighboring context.

## Book evidence

English edition: `ch21.pdf`, PDF pages 29–33 (Section 21.2.1); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 28–32 (Section 21.2.1). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

The decomposition alone does not guarantee causal identifiability. Test generalization to changes in the display policy through independent evaluation.
