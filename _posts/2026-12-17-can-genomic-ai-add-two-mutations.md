---
layout: post
title: "Can Genomic AI Add Two Mutations Together?"
description: "Our ICLR 2027 paper tests five widely used DNA models (Enformer, Borzoi, AlphaGenome, Nucleotide Transformer, and Evo 2) on whether they can compose genetic variants rather than scoring them one at a time."
date: 2026-12-17
tags: [genomic-ai, epistasis, iclr-2027, benchmarks]
---

**TL;DR:** Our **ICLR 2027** paper, **[Beyond Single Variants: A Benchmark for Regulatory Epistasis in Genomic Sequence Models](https://openreview.net/forum?id=FVwIiNbeUM)** (with Junxi Feng and Siying Yang), asks a basic question of **Enformer**, **Borzoi**, **AlphaGenome**, **Nucleotide Transformer**, and **Evo 2**: *if a model understands mutation A and mutation B separately, can it predict what happens when both occur together?* **Only partly.** Models rank single mutations well, drop sharply on pairwise interactions (AUROC ≤ 0.68 for detecting interacting pairs, vs. **0.62** for `1 / distance` alone), and on 421 personal genomes fail to beat naively summing single-mutation effects.

---

Over 90% of trait- and disease-associated genetic variants sit outside protein-coding genes, inside the regulatory DNA that controls when and how strongly genes turn on. Widely used genomic AI models, including supervised sequence-to-function predictors (Enformer, Borzoi, AlphaGenome) and self-supervised DNA language models (Nucleotide Transformer, Evo 2), aim to read that regulatory grammar directly from DNA sequence.

Real human chromosomes, however, rarely carry isolated mutations. A single regulatory element often harbors multiple nearby variants whose effects amplify, buffer, or even flip each other's direction (**epistasis**). Yet nothing in standard model training directly teaches variant composition: supervised predictors learn from functional tracks on essentially a **single reference genome per species**, never contrasting two haplotypes of the same element differing at two positions, while DNA language models train on sequence likelihoods across species without supervising regulatory combinations. Meanwhile, nearly every benchmark still tests variants **one at a time**.

To test whether compositional skill emerges anyway, we harmonized MPRA diplotype experiments (Siraj et al., 2026; Abell et al., 2022) that assay all four versions of the same regulatory sequence (`REF`, mutation `A`, mutation `B`, and both together `AB`) inside living human cells. The interaction is how much the double mutant deviates from the sum of the two single-mutation effects (`AB − A − B + REF`). We scored all five models zero-shot and with linear probes on frozen embeddings, then extended the zero-shot test to **421 phased human genomes**.

Three findings stood out.

## 1. Knowing the parts does not mean knowing the combination

On significant expression-modulating single mutations in Siraj et al. (2026), the supervised models perform reasonably well zero-shot (rank correlation Spearman ρ up to 0.46 for AlphaGenome), and linear probing lifts them to 0.66–0.73. Probing also uncovers a hidden strength in DNA language models: raw sequence likelihoods from Nucleotide Transformer and Evo 2 carry almost no single-mutation signal (|ρ| < 0.05), yet a simple linear probe on their frozen internal representations jumps to ρ = 0.45 and 0.61. The signal is in their embeddings; likelihood just fails to expose it.

On **two-mutation interactions** across the 143 significantly non-additive pairs in Siraj et al., performance drops sharply: down to 0.38 zero-shot (AlphaGenome, holding stable from 16 kb out to its full 1 Mb training context) and 0.46 with linear probes (Borzoi). Even on a strictly matched set of the exact same variants and cell types, interaction prediction lags single-mutation prediction across every supervised model and every probed model. Training linear probes directly on double-mutation examples does not close the gap either, changing held-out interaction correlation on Siraj by at most 0.003.

Nor is this a reporter-saturation artifact: **20.3%** of those 143 interacting pairs exhibit **sign epistasis** (where the same mutation pushes regulatory activity *up* on one DNA background and *down* on another), which no monotone readout nonlinearity can produce, and regressing out global activity-dependent curvature leaves model rankings unchanged.

## 2. Deep models rely heavily on a distance shortcut

In practice, you want a model to scan thousands of candidate variant pairs and flag the **6.6%** (143 of 2,164 in Siraj) that genuinely interact. Ranking candidate pairs by predicted interaction magnitude, the best zero-shot model (AlphaGenome) reaches an AUROC of **0.659**, and linear probing tops out at **0.683** (with probed DNA language models at 0.59–0.62).

For context, a sequence-blind rule that simply ranks pairs by **`1 / distance`** between the two mutations scores **0.619**.

Why does a trivial distance rule come so close? In Siraj's screen, nearby pairs are genuinely called non-additive more often (11.7% at 2–23 bp vs. 3.1–5.4% at 52–139 bp), even though measured interaction magnitudes (`|ε|`) show no decay with distance. Four of the five models (Enformer, Borzoi, AlphaGenome, and NT) lean heavily on that proximity prior, predicting interaction magnitudes that climb to **1.6× to 3.7× their overall median** at the shortest distances (whereas Evo 2 is nearly flat). Models fall back on physical proximity rather than resolving pair-specific regulatory logic. Still, supervised models add clear value at the very top of the list: zero-shot AlphaGenome's top 50 calls are **50% true interactions** (58% with probing), more than doubling `1 / distance` (22%) over the 6.6% base rate.

## 3. On real human genomes, models are strongly non-additive, just not usefully so

Finally, we evaluated 300 genes across **421 phased human genomes** paired with lymphoblastoid cell line RNA-seq (GEUVADIS), comparing each model's full-haplotype prediction against an **additive reconstruction** that sums its own isolated single-variant effects.

Consistent with known personal-genome limitations, overall cross-individual accuracy is low (median ρ = 0.004–0.071 across the 300 genes). Worse, **34–49% of genes are still predicted with the wrong direction** across people, even for AlphaGenome and Evo 2. Across every model, full-sequence inference yields **zero net gain** over the additive sum (median Δρ within ±0.002). Even in the top tertile of most genetically predictable genes, where Enformer and AlphaGenome reach median ρ = 0.11–0.12, full-haplotype scoring still fails to improve over summing isolated single-variant effects (median Δρ between −0.005 and +0.002, with all 95% confidence intervals spanning zero).

Crucially, this zero net gain is **not** because the models behave linearly. Aside from NT (whose masked-token score is nearly additive at 4%, shifting appreciably only when variants sit very close together), the spread (SD) of the non-additive residual across individuals reaches **18% (AlphaGenome), 31% (Enformer), 42% (Borzoi), and 63% (Evo 2)** of the full prediction's spread. These models inject large non-additive shifts that actively reshuffle individual rankings, yet gains and losses cancel out almost 50/50 (with AlphaGenome combining the smallest non-additive spread among the four, 18%, and the highest personal-genome accuracy). Because baseline cross-individual accuracy remains modest, personal genomes alone cannot separate interaction errors from broader personal-genome noise, underscoring why controlled four-haplotype MPRAs are essential to evaluate composition cleanly.

## What this means in practice

If you are using genomic sequence models today to interpret multi-variant loci or prioritize candidate interactions, three practical checks help avoid common traps:

- **Always compare against the model's own additive baseline.** Before interpreting a multi-variant or personal-haplotype prediction as epistasis, subtract the sum of the model's isolated single-variant effects (`AB − A − B + REF`), especially for models with large uncalibrated non-additive shifts like Evo 2 and Borzoi.
- **Audit physical distance when ranking variant pairs.** Proximity drives much of the raw interaction-score decay in Enformer, Borzoi, AlphaGenome, and NT; control for `1 / distance` and focus experimental follow-up on the extreme top tail of supervised predictions where true regulatory grammar enriches over proximity.
- **Do not score regulatory variants with raw DNA language model likelihoods.** Fit a lightweight linear probe on intermediate frozen embeddings instead, which lifts single-variant rank correlation from near zero to 0.45–0.61.

On December 17, 2026, Anthropic launched **[Claude Conjectures](https://conjectures.claude.com/genome-gazing)**, a 270-hypothesis biology catalog backed by up to $100M in validation grants and powered in part by feeding raw 64 kb DNA windows directly to frontier reasoning models. Browsing that initial catalog makes the current boundary of genomic AI vivid: agentic sequence mining excels at uncovering striking evolutionary anomalies across microbes, phages, and viruses, yet only about a dozen entries center on human biology, and virtually none address how non-coding human regulatory variants combine.

Predicting how mutations compose on real human haplotypes requires a different toolkit: haplotype-contrastive training data, post-training objectives that calibrate background non-additivity while supervising real motif cooperativity, and compositional benchmarks built into model development from day one.

*Read the full paper on [OpenReview](https://openreview.net/forum?id=FVwIiNbeUM). The harmonized benchmark, splits, and evaluation code will be released alongside the camera-ready version. Questions or ideas? Reach me at [wenkaihann@gmail.com](mailto:wenkaihann@gmail.com).*
