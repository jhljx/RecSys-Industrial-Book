---
id: sequence-contrast-augmentation
title: Sequence Contrastive View Augmentation
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
CL4SRec creates two augmented views of a sequence and encourages their representations to stay close under reasonable perturbations.

## Core judgment
Cropping or reordering that changes intent creates misleading positive pairs. Augmentation strength must respect behavior semantics.

## Engineering checks
Check valid augmentations for short sequences and sparse-interest users; compare retrieval without contrastive loss.

## Book evidence
English preview: `ch10.pdf`, PDF pages 77–79. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 96–97. [English PDF](../../../../editions/en/ch10.pdf#page=77); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=96). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
