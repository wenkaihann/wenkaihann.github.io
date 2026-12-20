---
layout: post
title: "Can Genomic AI Add Two Mutations Together?"
description: "Our ICLR 2027 paper tests five widely used DNA models on whether they can compose genetic variants rather than scoring them one at a time."
date: 2026-12-17
tags: [genomic-ai, epistasis, iclr-2027, benchmarks]
---

**TL;DR:** In our ICLR 2027 paper, [Beyond Single Variants](https://openreview.net/forum?id=FVwIiNbeUM) (with Junxi Feng and Siying Yang; [code & benchmark](https://github.com/VeriGenomics/Beyond-Single-Variants)), we ask a simple question of five widely used genomic models—Enformer, Borzoi, AlphaGenome, Nucleotide Transformer, and Evo 2: *if a model understands mutation A and mutation B on their own, can it predict what happens when both occur together?*

Only partly. Models rank single mutations well, drop sharply on pairwise interactions (AUROC ≤ 0.68, barely ahead of 0.62 for `1 / distance` alone), and across 421 personal genomes fail to beat naively adding up single-mutation effects.

<video autoplay loop muted playsinline controls style="width:100%;border-radius:10px;border:1px solid var(--line);margin:22px 0 24px;display:block">
  <source src="/figs/blog/epistasis-anim.mp4" type="video/mp4">
</video>

---

Over 90% of disease-associated genetic variants lie outside protein-coding genes, in the regulatory DNA that controls when and how strongly genes turn on. Modern genomic AI—both supervised sequence-to-function predictors (Enformer, Borzoi, AlphaGenome) and self-supervised DNA language models (Nucleotide Transformer, Evo 2)—tries to read that regulatory grammar straight from sequence.

Real human chromosomes, though, rarely carry one mutation in isolation. Nearby variants inside the same regulatory element can amplify, buffer, or even reverse each other's effects—a phenomenon called epistasis.

Yet nothing in standard training rewards variant composition. Supervised predictors learn from functional tracks on essentially a single reference genome per species, so they never see two haplotypes of the same element differing at two sites. DNA language models learn sequence likelihoods across species without direct regulatory supervision. And almost every benchmark still tests variants one at a time.

To test whether compositional skill emerges anyway, we turned to MPRA diplotype experiments (Siraj et al., 2026; Abell et al., 2022). These assays measure all four versions of a regulatory sequence inside living human cells: the reference (`REF`), mutation `A`, mutation `B`, and both together (`AB`). The interaction is simply how far the double mutant departs from adding the two single effects (`AB − A − B + REF`). We scored all five models both zero-shot and with linear probes on frozen embeddings, then tested zero-shot predictions across 421 phased human genomes.

Three findings stood out.

## 1. Knowing the parts does not mean knowing the combination

On single expression-modulating mutations in Siraj et al. (2026), supervised models do reasonably well out of the box, reaching Spearman ρ = 0.46 (AlphaGenome). Linear probing pushes them further, to 0.66–0.73.

Probing also exposes a striking gap in DNA language models. Raw sequence likelihoods from Nucleotide Transformer and Evo 2 carry almost no single-mutation signal (&#124;ρ&#124; < 0.05). Yet a simple linear probe on their frozen embeddings jumps to ρ = 0.45 and 0.61. The regulatory signal is sitting inside their representations; likelihood just fails to surface it.

Move from single mutations to two-mutation interactions, however, and accuracy drops across the board. On the 143 significantly non-additive pairs in Siraj et al., zero-shot correlation falls to 0.38 at best (AlphaGenome), and linear probing tops out at 0.46 (Borzoi).

The drop is not a dataset mismatch: even on the exact same constituent variants and cell types, every supervised and probed model predicts interactions worse than single effects. Training linear probes directly on double-mutation examples fails to close the gap either. Nor is it an assay artifact—about 20% of interacting pairs show sign epistasis, where the same mutation pushes activity up on one DNA background and down on another, something no monotone saturation curve can explain.

![The hierarchy gap between single-variant and pairwise-interaction accuracy across five genomic models](/figs/epistasis.jpg)

## 2. Deep models lean heavily on a distance shortcut

In practice, you want a model to scan thousands of candidate pairs and surface the rare ones that truly interact—just 6.6% (143 of 2,164) in Siraj's screen.

Ranking candidate pairs by predicted interaction size, the best zero-shot model (AlphaGenome) reaches an AUROC of 0.659. Linear probing raises the ceiling to 0.683, while probed DNA language models reach 0.59–0.62. For comparison, a sequence-blind rule that simply ranks pairs by `1 / distance` scores 0.619.

Why does distance alone come so close? Nearby pairs are called non-additive more often in the screen, even though true interaction strength does not decay with distance. Four of the five models (every model except Evo 2) lean heavily on that proximity shortcut, predicting interactions 1.6× to 3.7× larger when two variants sit right next to each other. Rather than resolving pair-specific regulatory logic, models mostly fall back on how close the mutations are.

Still, supervised models do add real value at the very top of the ranking. Among AlphaGenome's top 50 calls, half are true interactions (58% with probing)—more than double the 22% hit rate of `1 / distance`.

## 3. On real human genomes, non-additivity is large—just not helpful

Finally, we moved from synthetic reporter assays to 300 genes across 421 phased human genomes paired with RNA-seq (GEUVADIS). For each gene, we compared each model's full-haplotype prediction against an additive baseline built by summing its own isolated single-variant effects.

Echoing earlier personal-genome studies, overall cross-individual accuracy remains low across the board (median ρ = 0.004–0.071), and 34–49% of genes are still predicted with the wrong sign—even for AlphaGenome and Evo 2. More tellingly, full-sequence inference brings zero net gain over the additive sum (median Δρ within ±0.002), even among the most genetically predictable genes.

That null result is *not* because the models act linearly. Aside from Nucleotide Transformer, the non-additive residual is huge—its spread across individuals reaches 18% of the full prediction for AlphaGenome, 31% for Enformer, 42% for Borzoi, and 63% for Evo 2. In other words, models inject large non-additive shifts that actively reshuffle predictions across people, yet the gains and losses cancel out nearly 50/50. Because baseline personal-genome accuracy is still low, natural genomes alone cannot cleanly isolate interaction errors—which is why controlled four-haplotype MPRAs remain indispensable.

## What this means in practice

If you use genomic sequence models today to interpret multi-variant loci or prioritize interactions, three checks help avoid common traps:

- **Compare against the model's own additive baseline.** Before reading a multi-variant prediction as epistasis, subtract the sum of its isolated single-variant effects (`AB − A − B + REF`), especially for models with large uncalibrated non-additive shifts like Evo 2 and Borzoi.
- **Control for physical distance.** Proximity drives much of the raw interaction score in most models. Benchmark against `1 / distance`, and focus experimental follow-up on the top tail of supervised predictions where regulatory logic actually beats proximity.
- **Skip raw likelihoods for DNA language models.** A lightweight linear probe on frozen embeddings recovers far more regulatory signal than raw sequence likelihoods (jumping from near zero to ρ = 0.45–0.61 on single variants).

On December 17, 2026, Anthropic launched [Claude Conjectures](https://conjectures.claude.com/genome-gazing), a catalog of 270 biology hypotheses backed by up to $100M in validation grants and generated in part by feeding 64 kb DNA windows to frontier reasoning models. Browsing that catalog makes the current boundary of genomic AI vivid: agentic sequence mining already excels at spotting evolutionary anomalies across microbes, phages, and viruses, yet only about a dozen entries touch human biology—and virtually none tackle how non-coding human variants combine.

Closing that gap will take more than scaling up single-reference pretraining. It calls for haplotype-contrastive data, post-training objectives that calibrate non-additivity while supervising real motif cooperativity, and compositional benchmarks built into model development from day one.

*Read the full paper on [OpenReview](https://openreview.net/forum?id=FVwIiNbeUM) and explore the harmonized benchmark, splits, and evaluation code on [GitHub](https://github.com/VeriGenomics/Beyond-Single-Variants). Questions or ideas? Reach me at [wenkaihann@gmail.com](mailto:wenkaihann@gmail.com).*
