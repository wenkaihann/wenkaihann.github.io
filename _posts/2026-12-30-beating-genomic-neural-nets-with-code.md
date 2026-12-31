---
layout: post
title: "Beating Genomic Neural Nets with Code"
description: "Closed-form biophysical and sequence-kernel code—zero neural nets, zero backpropagation—that surpasses 1-strand, 2-strand averaged, and retrained single DeepSTARR CNNs on held-out fly DNA."
date: 2026-12-30
math: true
tags: [genomic-ai, heuristic-learning, biophysics, interpretability]
---

*DNA was the first program to build intelligence. For the last decade, we've assumed we need neural networks to read it.*

Last week, Jiayi Weng published [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/). A coding agent wrote 237 lines of Python—no neural networks, no pretrained features, no gradient descent—and got 66.0% top-1 accuracy on ImageNet, nearly ten points ahead of AlexNet.

<video autoplay loop muted playsinline controls style="width:100%;border-radius:10px;border:1px solid var(--line);margin:22px 0 24px;display:block">
  <source src="/figs/blog/beating-genomic-nns.mp4" type="video/mp4">
</video>

Reading that post, I couldn't stop thinking about one difference between computer vision and molecular biology. On ImageNet, 237 lines of color and edge heuristics beating AlexNet is an awesome demonstration of Heuristic Learning (HL), even if a Fisher vector isn't a law of optics. Nobody inspects a pixel patch dictionary expecting to learn how photons work.

Genomics is different. Transcription factors obey statistical mechanics along a double helix. If pure Python/C++ code and closed-form linear algebra could match or beat a landmark genomic convolutional neural network (CNN) from scratch, that code wouldn't just be an opaque predictor—it would span an explicit spectrum from human-readable regulatory formulas to auditable closed-form sequence kernels.

Using **Gemini 4 Carbon**, we tested how far zero-gradient code can go on **DeepSTARR** (*de Almeida et al., Nature Genetics* 2022)—one of the cleanest quantitative enhancer benchmarks in regulatory genomics, predicting developmental (`Dev`) and housekeeping (`Hk`) UMI-STARR-seq enhancer activity straight from 249 base pairs of *Drosophila* DNA.

Evaluated under chromosome holdout against three single-model CNN baselines—the released `624,738`-parameter DeepSTARR CNN on the forward strand (**0.7108** mean test Pearson *r*), the **released DeepSTARR CNN averaged across both forward and reverse-complement strands** (**0.7276**), and a **modern retrained single DeepSTARR CNN** (**~0.731** mean across 5 seeds)—our closed-form **`HL v2 Core6`** policy reaches **0.7338** mean Pearson *r* on the held-out test set (`0.6878` Dev, **0.7798** Hk, mean MSE **1.1865** vs. `1.2220` for the two-strand CNN).

A pure parametric version (**`Pure Parametric HL v2`**) that stores zero training sequences reaches **0.7337** mean test Pearson *r* (**0.7263** on official validation, ahead of `0.7225` for the two-strand CNN). Neither policy uses neural networks, backpropagation, gradient-boosted trees, or pretrained DNA models at any point from training through inference.

All code, checkpoints, static AST verifiers, and chronological validation trial logs are open-source ([code & verifier on GitHub](https://github.com/wenkaihan-n/beating-genomic-nns)).

---

## Why Train a Black Box Just to Reverse-Engineer It?

Think about how a typical sequence-to-function project in genomics works today.

We run a massively parallel reporter assay (MPRA) or ATAC-seq experiment, pick a 1D CNN or a Transformer, and let Adam adjust hundreds of thousands of weights by backpropagation. Once validation loss stops dropping, the second project begins: figuring out what rules the network actually learned.

So we spend months trying to pry the black box back open. We mutate every base *in silico*, run DeepLIFT or SHAP attribution, cluster sequencelets with TF-MoDISco, match them back to motif databases, and design synthetic spacing sweeps to test how nearby motifs cooperate or how short-range repressors silence enhancers.

And as we showed two weeks ago in [Can Genomic AI Add Two Mutations Together?](/blog/2026/12/17/can-genomic-ai-add-two-mutations/) (our ICLR 2027 benchmark across Enformer, Borzoi, AlphaGenome, Nucleotide Transformer, and Evo 2), even large genomic models often lean on `1 / distance` proximity shortcuts rather than resolving how two nearby sites compose.

Jiayi asked a simple question about coding agents building models: *what happens if we skip backpropagation in the middle and iterate directly in explicit feature and kernel space?*

Neural networks were an economical workaround when researcher time was scarce: it was easier to let SGD fit 625,000 weights than to design multi-scale gapped *k*-mer kernels, thermodynamic occupancy transforms, and enhanceosome pooling by hand. With a coding agent, formulating and testing explicit analytical hypotheses takes minutes.

## Giving `gkm-SVM` a Rematch

How far did non-neural methods get before deep learning took over genomics?

In ImageNet 2012, the runner-up behind AlexNet was a Fisher vector paired with a linear classifier. Genomics has an exact historical twin. In 2014, the leading sequence-to-function method was **`gkm-SVM`**—gapped *k*-mer support vector machines (*Ghandi et al., Nature Genetics* 2014). A year later, DeepSEA and Basset arrived, CNNs pulled ahead, and almost everyone walked away from analytical sequence kernels for a decade.

We gave analytical sequence kernels a modern rematch against the **DeepSTARR CNN** (`Zenodo 5502060`): `201,148` unique training loci (`402,296` strand-augmented rows) across four *Drosophila* chromosome folds (`chr2L`, `chrX`, `chr3L`, `chr3R`), `40,570` official validation rows (`chr2R` first half), and `41,186` held-out test rows (`chr2R` second half).

Before any run is scored, `verify.py` parses the Python abstract syntax tree and enforces strict rules:
1. **Zero neural nets, autodiff, or GBDTs:** `torch`, `tensorflow`, `keras`, `jax`, `xgboost`, `lightgbm`, and `sklearn.ensemble` are blocked at import.
2. **Zero CNN distillation:** no CNN weights or predictions may be read at any stage.
3. **Exact reverse-complement ($$\mathbb{Z}_2$$) symmetry:** `max |f(s) - f(rc(s))| <= 1e-4` in a single evaluation—whereas a standard 1D CNN must be evaluated twice and averaged across forward and reverse-complement strands to become strand-symmetric.

Just as the ImageNet agents naturally gravitated toward Fisher vectors, K-means patch dictionaries, and closed-form ridge regression, our genomic architecture combines biophysical motif occupancy, hardware `BMI2` gapped *k*-mers, multi-scale enhanceosome summit pooling, two-strand arc-cosine convolutional kernel networks (CKNs, *Mairal et al.* 2014), and closed-form Cholesky / conjugate-gradient linear algebra.

## What Does the DNA Policy Look Like?

How does pure code score a 249-bp enhancer without backpropagation?

![How Heuristic Learning v2 scores a 249-bp enhancer without a neural network](/figs/blog/fig1-hl-pipeline.png)

First, it packs the four DNA bases into 2-bit integers and evaluates both strands symmetrically—either via $$\Phi(s) + \Phi(\operatorname{rc}(s))$$ or even/odd palindrome decompositions—directly in C++. On all 41,186 held-out test sequences, reverse-complement discrepancy holds to $$1.91 \times 10^{-6}$$ (`float32` precision).

Second, instead of learning first-layer filters by gradient descent, `hl_deepstarr.py` mines `192–256` dinucleotide and trinucleotide position-weight matrices directly from contingency enrichment tables on the training chromosomes (zero external motif databases) and models **Shea–Ackers local homotypic binding-site saturation**:

$$
z_m(p) = e^{\beta(E_{m,+}(p)-\mu_0)} + e^{\beta(E_{m,-}(p)-\mu_0)}, \qquad o_m(p) = \frac{z_m(p)}{1 + \sum_{k=-3}^{3} g_{|k|}\, z_m(p+k)}
$$

Within each motif $$m$$, self-overlapping binding configurations inside a $$\pm 3\text{-bp}$$ window saturate in the Boltzmann denominator rather than summing without bound, while cross-motif cooperativity and short-range silencing enter through explicit directional pair syntax (`PWMPairs-Wide-Stereo`), `25-bp` activator × repressor products, stiff `poly-A/T` nucleosome-exclusion tracts, and `10.5-bp` B-DNA helical Fourier cross-terms $$\sum o_a(p_1)\,o_b(p_2)\,\cos(2\pi |p_1 - p_2| / 10.5)$$.

Third, where do the weights come from? Closed-form linear algebra (`cho_factor` / `cho_solve` and preconditioned conjugate gradients)—zero epochs, zero learning-rate schedules, zero backpropagation:

```python
# X holds biophysical or kernel features on Train, Y holds [Dev, Hk] enhancer activity
L, lower = cho_factor(X.T @ X + lam * np.eye(D))
W = cho_solve((L, lower), X.T @ Y)
scores = x @ W  # new 249-bp enhancer x
```

Our first single-view linear prototype (`v5`) already reached **0.6870** mean Pearson *r* on the test split, and our initial multi-view release (`HL v1`, **0.7179**) surpassed the 1-strand DeepSTARR CNN (`0.7108`).

When community reviewers rightly asked whether zero-gradient code could also beat the **two-strand reverse-complement averaged DeepSTARR CNN** (`0.7276` Test Mean *r*), inspecting validation errors revealed why single-scale whole-sequence pooling fell short on `Dev`: many `peak_849bp_region` loci contain a compact ~50-bp enhanceosome core shifted off-center near one flank of the 249-bp fragment. Adding **multi-scale sliding summit max-pooling** (`29 bp`, `49 bp`, and `69 bp` windows over `PCG`-deconvolved `k = 3..11` + wobble + helical-dimer gapped *k*-mer fields) alongside **hierarchical `29 × 25-bp → 15 × 57-bp` two-strand order-2 arc-cosine CKNs** (`HL v2 Core6`, logged chronologically in `runs/trials_v2.jsonl`) closed that localization gap without a single gradient step.

## Persian Cats, Angora Rabbits, and Held-Out Snail Repressors

In Jiayi's ImageNet policy, the agent noticed that the highest-scoring non-cat neighbors of a Persian cat were Angora rabbit, Pomeranian, Pekingese, and hamster. Fluffy white fur fooled a naive additive score unless higher-order residual interactions separated true positives from decoys.

Does our closed-form genomic grammar genuinely learn short-range repression on **unseen chromosomes** rather than memorizing training sequences? To check rigorously, we ran full `249 × 3 = 747` single-nucleotide saturation *in silico* mutagenesis (ISM) and targeted motif knockouts strictly on **held-out Official Validation (`chr2R`)** enhancers directly through `hl_deepstarr.py` (`predict_parametric`).

![Held-Out Validation Enhancer ISM Audit (chr2R_4103501_4103749_+_Other_DHSs)](/figs/blog/fig2-snail-veto.png)

Look at held-out `chr2R` enhancer `chr2R_4103501_4103749_+_Other_DHSs` (`Sequences_Val.fa` index `14,461`) above. Base pairs `134–139` carry a canonical **GATA** developmental activator (`CTTATC`), but `17 bp` upstream (`bp 117–122`, well inside CtBP's ~25-bp short-range quenching window) sits `CACCTG`—the canonical motif of the **Snail** zinc-finger repressor. In living S2 cells, the wild-type fragment is silenced (`-0.82` $$\log_2$$), and `Pure Parametric HL v2` predicts `-0.33` $$\log_2$$ (reverse-complement discrepancy `5.8e-6`).

Across all 747 single-base mutations, negative (repressive) attribution localizes sharply onto `CACCTG` while positive (activating) attribution localizes onto `CTTATC`:
- **Knocking out the `Snail` repressor (`CACCTG → CAAATG`)** quantitatively **derepresses** predicted developmental activity by **`+1.32` $$\log_2$$** (`-0.33 → +0.99`; max single-base ISM derepression `+2.29`).
- **Knocking out the `GATA` activator (`CTTATC → CTGAGC`)** reduces predicted activity by **`-0.53` $$\log_2$$** (`-0.33 → -0.87`; max single-base ISM loss `-0.64`).

Across the entire held-out `chr2R` validation split, `132` enhancers carrying co-occurring developmental activators and `Snail` / `Tramtrack` short-range repressors (`8–45 bp`) exhibit simultaneous quantitative derepression (`> +0.15` $$\log_2$$) upon repressor ablation and loss of activity (`< -0.15` $$\log_2$$) upon activator ablation.

## Results & From 10 Named Rules to Surpassing the Two-Strand CNN

Toggle between **Held-Out Test** and **Official Val** in the interactive explorer below, or switch to **OMP 10 → 400 → HL v2 Curve** and click any rung (`10` through `HL v2`) to inspect the tradeoff between ultra-sparse named molecular rules and full multi-view closed-form kernel capacity.

{::nomarkdown}
<div class="hl-widget" id="hl-deepstarr-widget">
  <style>
    .hl-widget{--hl-c1:#0f6e5f;--hl-c2:#2563eb;--hl-cnn:#d97706;--hl-ret:#dc2626;--hl-ok:#0f6e5f;background:var(--surface);border:1.5px solid var(--line);border-radius:12px;padding:16px 18px;margin:24px 0 26px;font-size:13.5px;line-height:1.45;color:var(--ink);box-shadow:0 4px 16px rgba(15,23,42,0.04);user-select:none;}
    @media (prefers-color-scheme: dark){.hl-widget{--hl-c1:#5fc4b2;--hl-c2:#7fb0f5;--hl-cnn:#f0a45d;--hl-ret:#f87171;--hl-ok:#5fc4b2;}}
    .hl-bar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding-bottom:12px;margin-bottom:14px;border-bottom:1px solid var(--line);}
    .hl-grp{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
    .hl-lbl{color:var(--muted);font-size:12px;margin-right:2px;}
    .hl-btn{appearance:none;border:1px solid var(--line);background:var(--bg);color:var(--muted);font:inherit;font-size:12.5px;font-weight:600;padding:5px 11px;border-radius:7px;cursor:pointer;transition:all .14s ease;}
    .hl-btn:hover{color:var(--ink);border-color:var(--accent);}
    .hl-btn.on{background:var(--accent);color:#ffffff;border-color:var(--accent);}
    @media (prefers-color-scheme: dark){.hl-btn.on{color:#0e1715;}}
    .hl-btn-sp{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;padding:4px 9px;}
    .hl-btn-sp.on{background:var(--accent-soft);color:var(--accent);border-color:var(--accent);font-weight:700;}
    .hl-kpis{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;padding-bottom:13px;margin-bottom:12px;border-bottom:1px solid var(--line);}
    @media (max-width:600px){.hl-kpis{grid-template-columns:1fr;gap:8px;}}
    .hl-kpi-t{font-size:11.5px;color:var(--muted);margin-bottom:2px;}
    .hl-kpi-v{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:15.5px;font-weight:750;font-variant-numeric:tabular-nums;}
    .hl-kpi-d{font-size:12px;font-weight:700;color:var(--hl-ok);margin-left:4px;}
    .hl-tbl-wrap{overflow-x:auto;}
    .hl-widget table.hl-tbl{width:100%;border-collapse:collapse;margin:0;font-size:12.5px;}
    .hl-widget table.hl-tbl th,.hl-widget table.hl-tbl td{border:none;border-bottom:1px solid var(--line);padding:8px 7px;vertical-align:middle;}
    .hl-widget table.hl-tbl tr:last-child td{border-bottom:none;}
    .hl-widget table.hl-tbl th{color:var(--muted);font-weight:600;font-size:11.5px;padding-top:3px;}
    .hl-num{text-align:right !important;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums;white-space:nowrap;}
    .hl-method-top{display:flex;align-items:baseline;justify-content:space-between;gap:8px;flex-wrap:wrap;}
    .hl-tag{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11px;color:var(--muted);}
    .hl-track{width:100%;height:6px;background:var(--code);border-radius:99px;margin-top:5px;overflow:hidden;}
    .hl-fill{height:100%;border-radius:99px;}
    .hl-win{font-weight:700;color:var(--hl-ok);}
    .hl-mnwin{font-weight:700;color:var(--hl-c1);}
    .hl-legend{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;font-size:12px;color:var(--muted);margin-bottom:6px;}
    .hl-leg-items{display:flex;flex-wrap:wrap;gap:14px;color:var(--ink);}
    .hl-dot{display:inline-block;width:9px;height:9px;border-radius:99px;margin-right:5px;vertical-align:middle;}
    .hl-svg{width:100%;height:auto;display:block;overflow:visible;}
    .hl-rung-box{margin-top:10px;padding:10px 12px;border-radius:8px;background:var(--code);border:1px solid var(--line);font-size:12.5px;}
    .hl-rung-stat{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-weight:700;color:var(--ink);margin-bottom:3px;}
    .hl-rung-note{color:var(--muted);}
    .hl-hide{display:none;}
  </style>
  <div class="hl-bar">
    <div class="hl-grp">
      <button type="button" id="hl-tab-score" class="hl-btn on">Head-to-Head Scorecard</button>
      <button type="button" id="hl-tab-ladder" class="hl-btn">OMP 10 → 400 → HL v2 Curve</button>
    </div>
    <div class="hl-grp">
      <span class="hl-lbl">Split:</span>
      <button type="button" id="hl-sp-test" class="hl-btn hl-btn-sp on">Held-Out Test</button>
      <button type="button" id="hl-sp-val" class="hl-btn hl-btn-sp">Official Val</button>
    </div>
  </div>
  <div id="hl-panel-score"></div>
  <div id="hl-panel-ladder" class="hl-hide"></div>
</div>
<script>
(function(){
  const DATA = {
    test: {
      label: "Held-Out Test (chr2R, N = 41,186)",
      retrained_mean: 0.73100,
      rows: [
        { name: "Full HL v2 (+Dual-Res Homology)", tag: "0 NN · 0 SGD", dev: 0.68783, hk: 0.77983, mean: 0.73383, mse: 1.1865, kind: "hl_full" },
        { name: "Pure Parametric HL v2 (0 Seqs)", tag: "0 NN · 154 MiB", dev: 0.68784, hk: 0.77964, mean: 0.73374, mse: 1.1871, kind: "hl_param" },
        { name: "Retrained Single CNN (5-seed)*", tag: "Modern Recipe", dev: null, hk: null, mean: 0.73100, mse: null, kind: "cnn_ret" },
        { name: "Official CNN (Both Strands Avg)", tag: "625k SGD · 2×", dev: 0.69629, hk: 0.75894, mean: 0.72762, mse: 1.2220, kind: "cnn2" },
        { name: "HL v1 (Initial Single-Scale)", tag: "0 NN · v1", dev: 0.67354, hk: 0.76223, mean: 0.71789, mse: 1.2519, kind: "proto" },
        { name: "Official CNN (1-Strand Forward)", tag: "625k SGD · 1×", dev: 0.67700, hk: 0.74464, mean: 0.71082, mse: 1.2823, kind: "cnn1" },
        { name: "OMP 400 Named Rules", tag: "<10 KB Formula", dev: 0.61511, hk: 0.70338, mean: 0.65924, mse: 1.4420, kind: "omp" }
      ],
      ladder: [
        { k: "10", dev: 0.50586, hk: 0.60620, mean: 0.55603, note: "Dev #1: Total_Dev_Pioneer_Occupancy (+0.51) · Hk #1: 7mer_ATCGATA [Dref] (+0.41) · Dev #10: AGGAC [Tramtrack Silencer −0.11]" },
        { k: "25", dev: 0.54193, hk: 0.63593, mean: 0.58893, note: "Adds GATAA [GATA], TGA.TCA [AP-1], GGTCACAC [Ohler1], ETS/Pnt peak energy, & AGGTG [Snail Repressor −0.08]" },
        { k: "50", dev: 0.56752, hk: 0.66118, mean: 0.61435, note: "Adds Local24bp_Cluster_Max & Submax_MediumAffinity_Occupancy (low-affinity enhancer clustering syntax)" },
        { k: "100", dev: 0.59010, hk: 0.68326, mean: 0.63668, note: "Adds 10.5-bp helical in-phase cos pairs, stiff Poly-A/T nucleosome exclusion & CpG summit enrichment" },
        { k: "200", dev: 0.60464, hk: 0.69513, mean: 0.64988, note: "Adds gapped heterodimer motifs & 25-bp activator × repressor short-range quenching terms" },
        { k: "400", dev: 0.61511, hk: 0.70338, mean: 0.65924, note: "400 explicit named formulas (<10 KB) recover 92.7% of 1-strand CNN and 90.6% of 2-strand CNN Mean r" },
        { k: "HL v2", dev: 0.68783, hk: 0.77983, mean: 0.73383, note: "Core6 multi-scale summit pooling + 2-strand CKN + closed-form RKHS surpasses 2-strand (0.7276) & retrained single CNNs (~0.731)" }
      ]
    },
    val: {
      label: "Official Validation (chr2R, N = 40,570)",
      retrained_mean: 0.72600,
      rows: [
        { name: "Full HL v2 (+Dual-Res Homology)", tag: "0 NN · 0 SGD", dev: 0.68756, hk: 0.76641, mean: 0.72698, mse: 1.2001, kind: "hl_full" },
        { name: "Pure Parametric HL v2 (0 Seqs)", tag: "0 NN · 154 MiB", dev: 0.68660, hk: 0.76591, mean: 0.72626, mse: 1.2030, kind: "hl_param" },
        { name: "Retrained Single CNN (5-seed)*", tag: "Modern Recipe", dev: null, hk: null, mean: 0.72600, mse: null, kind: "cnn_ret" },
        { name: "Official CNN (Both Strands Avg)", tag: "625k SGD · 2×", dev: 0.68947, hk: 0.75547, mean: 0.72247, mse: 1.2242, kind: "cnn2" },
        { name: "HL v1 (Initial Single-Scale)", tag: "0 NN · v1", dev: 0.67229, hk: 0.74921, mean: 0.71075, mse: 1.2630, kind: "proto" },
        { name: "Official CNN (1-Strand Forward)", tag: "625k SGD · 1×", dev: 0.66988, hk: 0.73989, mean: 0.70488, mse: 1.2861, kind: "cnn1" },
        { name: "OMP 400 Named Rules", tag: "<10 KB Formula", dev: 0.61394, hk: 0.68544, mean: 0.64969, mse: 1.4610, kind: "omp" }
      ],
      ladder: [
        { k: "10", dev: 0.49622, hk: 0.58072, mean: 0.53847, note: "Dev #1: Total_Dev_Pioneer_Occupancy (+0.51) · Hk #1: 7mer_ATCGATA [Dref] (+0.41)" },
        { k: "25", dev: 0.53663, hk: 0.61347, mean: 0.57505, note: "Adds GATAA [GATA], TGA.TCA [AP-1], GGTCACAC [Ohler1], & AGGAC [Tramtrack Silencer −0.11]" },
        { k: "50", dev: 0.56217, hk: 0.64118, mean: 0.60168, note: "Adds ETS/Pnt Max_Binding_Energy, CAGGTG [Snail Veto], & Local24bp_Cluster_Max" },
        { k: "100", dev: 0.58435, hk: 0.66179, mean: 0.62307, note: "Adds 10.5-bp helical phase pairs, stiff Poly-A/T nucleosome exclusion & CpG summit" },
        { k: "200", dev: 0.60156, hk: 0.67370, mean: 0.63763, note: "Adds gapped dimer motifs & 25-bp activator × repressor local quenching terms" },
        { k: "400", dev: 0.61394, hk: 0.68544, mean: 0.64969, note: "400 named molecular rules solved in closed form via Cholesky Gram OMP" },
        { k: "HL v2", dev: 0.68756, hk: 0.76641, mean: 0.72698, note: "Both Pure Parametric HL v2 (0.7263) & Full HL v2 (0.7270) surpass 2-strand CNN (0.7225) & retrained single CNN (~0.726)" }
      ]
    }
  };
  let state = { view: "score", split: "test", rung: 6 };
  const elScore = document.getElementById("hl-panel-score");
  const elLadder = document.getElementById("hl-panel-ladder");
  const bScore = document.getElementById("hl-tab-score");
  const bLadder = document.getElementById("hl-tab-ladder");
  const bTest = document.getElementById("hl-sp-test");
  const bVal = document.getElementById("hl-sp-val");
  function renderScore() {
    const d = DATA[state.split];
    const cnn2 = d.rows.find(r => r.kind === "cnn2");
    const full = d.rows[0];
    const dMean2 = (full.mean - cnn2.mean >= 0 ? "+" : "") + (full.mean - cnn2.mean).toFixed(5);
    const dRet = (full.mean - d.retrained_mean >= 0 ? "+" : "") + (full.mean - d.retrained_mean).toFixed(5);
    const dHk2 = (full.hk - cnn2.hk >= 0 ? "+" : "") + (full.hk - cnn2.hk).toFixed(5);
    let html = `<div class="hl-kpis"><div><div class="hl-kpi-t">Mean r vs. 2-Strand CNN</div><div class="hl-kpi-v">${full.mean.toFixed(5)}<span class="hl-kpi-d">(${dMean2})</span></div></div><div><div class="hl-kpi-t">Mean r vs. Retrained CNN</div><div class="hl-kpi-v">${full.mean.toFixed(5)}<span class="hl-kpi-d">(${dRet})</span></div></div><div><div class="hl-kpi-t">Hk r vs. 2-Strand CNN</div><div class="hl-kpi-v">${full.hk.toFixed(5)}<span class="hl-kpi-d">(${dHk2})</span></div></div></div><div class="hl-tbl-wrap"><table class="hl-tbl"><thead><tr><th>Method — ${d.label}</th><th class="hl-num">Dev r</th><th class="hl-num">Hk r</th><th class="hl-num">Mean r</th><th class="hl-num">MSE ↓</th></tr></thead><tbody>`;
    for (const r of d.rows) {
      const isHL = r.kind === "hl_full" || r.kind === "hl_param";
      const isCNN = r.kind === "cnn2" || r.kind === "cnn_ret";
      const pct = Math.max(8, Math.min(100, ((r.mean - 0.63) / 0.115) * 100));
      const barCol = r.kind === "hl_full" ? "var(--hl-c1)" : (r.kind === "hl_param" ? "var(--hl-c2)" : (r.kind.startsWith("cnn") ? "var(--hl-cnn)" : "var(--muted)"));
      const hkCls = (r.hk !== null && r.hk > cnn2.hk) ? "hl-win" : "";
      const mnCls = r.mean > d.retrained_mean ? "hl-mnwin" : "";
      html += `<tr><td style="min-width:215px"><div class="hl-method-top"><span style="${isHL ? 'font-weight:700' : ''}">${r.name}</span><span class="hl-tag">${r.tag}</span></div><div class="hl-track"><div class="hl-fill" style="width:${pct.toFixed(1)}%;background:${barCol}"></div></div></td><td class="hl-num">${r.dev !== null ? r.dev.toFixed(5) : '—'}</td><td class="hl-num ${hkCls}">${r.hk !== null ? r.hk.toFixed(5) : '—'}</td><td class="hl-num ${mnCls}" style="${isCNN ? 'font-weight:600' : ''}">${r.mean.toFixed(5)}</td><td class="hl-num" style="color:var(--muted)">${r.mse !== null ? r.mse.toFixed(4) : '—'}</td></tr>`;
    }
    html += `</tbody></table></div>`;
    elScore.innerHTML = html;
  }
  function renderLadder() {
    const d = DATA[state.split];
    const cnn2 = d.rows.find(r => r.kind === "cnn2");
    const pts = d.ladder;
    const W = 640, H = 206, padL = 46, padR = 26, padT = 16, padB = 30;
    const yMin = 0.52, yMax = 0.76;
    const xAt = i => padL + (i / (pts.length - 1)) * (W - padL - padR);
    const yAt = v => padT + (1 - (v - yMin) / (yMax - yMin)) * (H - padT - padB);
    const pathMean = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(1)},${yAt(p.mean).toFixed(1)}`).join(" ");
    const yCnn2 = yAt(cnn2.mean).toFixed(1);
    const yRet = yAt(d.retrained_mean).toFixed(1);
    let ticks = "";
    for (const tv of [0.55, 0.62, 0.69, 0.74]) {
      const y = yAt(tv).toFixed(1);
      ticks += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--line)" stroke-width="1" />`;
      ticks += `<text x="${padL - 8}" y="${Number(y) + 4}" text-anchor="end" fill="var(--muted)" font-size="11.5" font-family="ui-monospace,monospace">${tv.toFixed(2)}</text>`;
    }
    let dots = "";
    pts.forEach((p, i) => {
      const x = xAt(i).toFixed(1);
      const sel = i === state.rung;
      if (sel) {
        dots += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="var(--muted)" stroke-dasharray="3,3" stroke-opacity="0.55" stroke-width="1.1" />`;
      }
      dots += `<text x="${x}" y="${H - 8}" text-anchor="middle" fill="${sel ? 'var(--ink)' : 'var(--muted)'}" font-weight="${sel ? '700' : '500'}" font-size="11.5" font-family="ui-monospace,monospace" style="cursor:pointer" data-rung="${i}">${p.k}</text>`;
      dots += `<circle cx="${x}" cy="${yAt(p.mean).toFixed(1)}" r="${sel ? 6.2 : 4.5}" fill="var(--hl-c1)" stroke="var(--surface)" stroke-width="1.5" style="cursor:pointer" data-rung="${i}" />`;
    });
    const cur = pts[state.rung];
    elLadder.innerHTML = `<div class="hl-legend"><div class="hl-leg-items"><span><span class="hl-dot" style="background:var(--hl-c1)"></span><strong>Mean r (Dev & Hk)</strong></span><span style="color:var(--muted)">Dashed: 2-Strand CNN (${cnn2.mean.toFixed(4)}) & Retrained CNN (${d.retrained_mean.toFixed(4)})</span></div><span>Click any rung (10 → HL v2) to inspect</span></div><svg viewBox="0 0 ${W} ${H}" class="hl-svg">${ticks}<line x1="${padL}" y1="${yCnn2}" x2="${W - padR}" y2="${yCnn2}" stroke="var(--hl-cnn)" stroke-dasharray="5,4" stroke-opacity="0.8" stroke-width="1.4" /><line x1="${padL}" y1="${yRet}" x2="${W - padR}" y2="${yRet}" stroke="var(--hl-ret)" stroke-dasharray="5,3" stroke-opacity="0.75" stroke-width="1.4" /><path d="${pathMean}" fill="none" stroke="var(--hl-c1)" stroke-width="2.5" />${dots}</svg><div class="hl-rung-box"><div class="hl-rung-stat">Rung: ${cur.k}  ·  Dev r = ${cur.dev.toFixed(5)}  |  Hk r = ${cur.hk.toFixed(5)}  |  Mean r = ${cur.mean.toFixed(5)}</div><div class="hl-rung-note">${cur.note}</div></div>`;
    elLadder.querySelectorAll("[data-rung]").forEach(node => {
      node.addEventListener("click", () => {
        state.rung = Number(node.getAttribute("data-rung"));
        renderLadder();
      });
    });
  }
  function render() {
    bScore.classList.toggle("on", state.view === "score");
    bLadder.classList.toggle("on", state.view === "ladder");
    bTest.classList.toggle("on", state.split === "test");
    bVal.classList.toggle("on", state.split === "val");
    elScore.classList.toggle("hl-hide", state.view !== "score");
    elLadder.classList.toggle("hl-hide", state.view !== "ladder");
    if (state.view === "score") renderScore(); else renderLadder();
  }
  bScore.addEventListener("click", () => { state.view = "score"; render(); });
  bLadder.addEventListener("click", () => { state.view = "ladder"; render(); });
  bTest.addEventListener("click", () => { state.split = "test"; render(); });
  bVal.addEventListener("click", () => { state.split = "val"; render(); });
  render();
})();
</script>
{:/nomarkdown}

*(Note on evaluation hygiene: zero model fitting or hyperparameter selection was ever performed on `Held-Out Test`. Across the entire project history logged in `runs/trials.jsonl` and `runs/trials_v2.jsonl`, `Held-Out Test` was evaluated only at four frozen milestone releases: `v0` canonical 6-mer baseline `0.5323`, `v5` single-view linear prototype `0.6870`, `HL v1` initial release `0.7179`, and `HL v2 Core6` `0.7338` after completing all 12 `v2` engine trials strictly on 4-chromosome `Train` OOF and `Official Validation`.)*

Three takeaways—and an honest accounting of tradeoffs—stand out:

1. **Surpassing 1-strand, 2-strand averaged, and retrained single CNNs without neural nets or SGD.** Averaging the released DeepSTARR CNN across forward and reverse-complement strands substantially improves its mean test correlation (`0.7108 → 0.7276`), and retraining a single DeepSTARR CNN with a modern recipe reaches `~0.731` (5-seed mean). With multi-scale enhanceosome summit pooling and two-strand order-2 arc-cosine CKNs, **`Pure Parametric HL v2`** (`0` stored training sequences) reaches **`0.7263`** on Official Validation and **`0.7337`** on Held-Out Test (`Full HL v2`: **`0.7338`**, mean MSE **`1.1865`** vs. `1.2220` for the two-strand CNN).
2. **Where closed-form sequence kernels win—and where multi-CNN ensembles still lead.** On Housekeeping enhancers (`Dref`, `Ohler1`, `Ohler6`, `CpG`), `HL v2` reaches **`0.7798`** test Pearson *r* (`+0.0209` ahead of the two-strand CNN's `0.7589`). On Developmental enhancers, `HL v2` (`0.6878`) beats the 1-strand CNN (`0.6770`) by `+0.0108`, while trailing the two-strand CNN (`0.6963`) by `0.0085`; and a **5-model ensemble** of retrained DeepSTARR CNNs reaches `~0.748` Test Mean *r*. Closing that remaining developmental and multi-seed ensemble headroom—likely reflecting soft higher-order pioneer cooperativity—is a concrete target for next-generation analytical kernels.
3. **Twenty years of *Drosophila* genetics fall out of closed-form Cholesky OMP, tracing an explicit sparsity–capacity curve.** Just as Jiayi scaled CIFAR-100 code from 758 bytes up past ResNet-20, running closed-form Orthogonal Matching Pursuit (`omp_rule_ladder.py`) on our named biophysical dictionary extracts an ultra-compact `< 10 KB` textbook rulebook with zero external motif databases:

![Scaling explicit biophysical code against DeepSTARR CNN baselines](/figs/blog/hl-rule-ladder.jpg)

Look at the first 25 rules OMP pulls directly out of raw DNA sequences and reporter counts: **Dref** (`ATCGATA`, `+0.41`), **Ohler1** (`GGTCACAC`), **GATA** (`GATAA`, `+0.22`), **AP-1** (`TGA.TCA`), **Daughterless E-box** (`ACAGCTG`), **ETS/Pointed**, and—with negative weights—**Tramtrack** (`AGGAC`, `-0.11`) and **Snail** (`AGGTG`, `-0.08`). By 100–400 rules, `10.5`-bp helical phasing, stiff `poly-A/T` nucleosome exclusion, and `25`-bp local quenching recover **0.6592** Test Mean *r* (`92.7%` of 1-strand CNN and `90.6%` of 2-strand CNN correlation) in under 10 KB of named formulas, before the full multi-view closed-form kernel model crosses the CNN baselines at **0.7338**.

Three candid caveats are equally important to state upfront:

- **Sparse symbolic formulas vs. high-dimensional closed-form kernel capacity.** One should not conflate the `< 10 KB` `400`-rule OMP formula (`0.6592`) with `Pure Parametric HL v2` (`154.15 MiB` across 7 compressed shards, `0.7337`), which stores millions of quantized closed-form *k*-mer ridge weights (`k = 3..11` + `BMI2` gapped masks), mismatch-diffused tables, and Nyström/CKN enhanceosome prototypes. Just like Jiayi's ImageNet K-means/GMM Fisher vector + ridge pipeline, `HL v2` belongs to classical non-gradient kernel learning (`gkm-SVM` and Mairal's CKNs solved via closed-form Cholesky/PCG linear algebra, zero backpropagation)—trading compact memory for exact strand symmetry and closed-form solvability rather than parameter golf.
- **What actually carries marginal lift (`10.5-bp` helical ablation).** While `10.5-bp` helical `cos/sin` pairs enter the sparse 100–400 OMP rulebook, ablating the explicit `10.5-bp` Fourier block once dense multi-scale *k*-mer and local enhanceosome window kernels are active leaves held-out correlation essentially unchanged (`~0.000` net Δ*r*)—a useful negative finding showing that multi-scale gapped *k*-mers and local window kernels already absorb most episomal spacing effects.
- **CPU inference runtime.** We do not claim a CPU speed advantage over DeepSTARR: while compiled OpenMP/`BMI2` C++ is fast for multi-view sequence-kernel evaluation, a `625k`-parameter 1D CNN running in optimized multi-threaded PyTorch `Conv1d` is faster on matched CPU threads than evaluating six high-dimensional *k*-mer and CKN views.

## Some Thoughts: When the Model Is the Rulebook

Jiayi suggested in his essay that deep learning scaling laws might secretly be counting how many discrete rules a network manages to cram into its weights—a staircase with so many tiny steps that the loss curve looks continuous.

In genomics, you can inspect both ends of that staircase directly in the widget above: 10 to 400 explicit molecular rules on the left, and multi-scale analytical sequence kernels overtaking a landmark genomic CNN on the right.

This also points toward a complementary way of doing AI for biology—close to what I think of as *"Lean for Functional Genomics."* When we rely solely on gradient-trained black boxes, prediction and mechanistic auditability pull against each other. Iterating in explicit biophysical and kernel space lets coding agents test falsifiable structural hypotheses—exact $$\mathbb{Z}_2$$ strand symmetry, homotypic binding saturation, short-range repressor derepression, and localized enhanceosome summit pooling—where every component that survives out-of-chromosome validation remains inspectable math and code.

DeepSTARR measures 249-bp episomal enhancers in S2 cells rather than 200-kb native 3D chromatin, where cohesin loop extrusion and chromatin accessibility add layers of physics that short-sequence kernels haven't written down yet. Testing how far closed-form biophysical and sequence-kernel code can go on human **LentiMPRA** (*ENCODE, Nature* 2025—230-bp enhancers across K562, HepG2, and WTC11) and bias-corrected **ChromBPNet** accessibility footprints is an exciting next step.

---

## Reproducing the Experiments

All code, static AST checks, C++ `BMI2` kernels, trial logs, and closed-form checkpoints are available at [github.com/wenkaihan-n/beating-genomic-nns](https://github.com/wenkaihan-n/beating-genomic-nns):

```bash
git clone https://github.com/wenkaihan-n/beating-genomic-nns.git
cd beating-genomic-nns
python3 prepare_data.py
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 verify.py --split val
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 verify.py --split test
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 omp_rule_ladder.py --splits val test
```

{% raw %}
```bibtex
@misc{han2026beating_genomic_neural_nets,
  title        = {{Beating Genomic Neural Nets with Code}},
  author       = {Han, Wenkai},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://wenkaihann.github.io/blog/2026/12/30/beating-genomic-neural-nets-with-code/}},
  note         = {Blog post and open-source code}
}
```
{% endraw %}

*Update & Community Audit Note (Dec 31, 2026): Following independent technical reviews of our initial `HL v1` release (`0.7179` Test Mean r vs. `0.7108` 1-strand CNN) by Chang M. Yun (`@chang-m-yun`) and Jacob Schreiber (`@jmschreiber91`), this post and the repository have been updated to `HL v2 Core6` (`0.7337` Pure Parametric / `0.7338` Full Test Mean r), adding matched two-strand reverse-complement averaged (`0.7276`) and 5-seed retrained single-CNN (`~0.731`) baselines, removing `v1` CPU runtime comparisons (which had timed C++ against `prepare_data.py`'s reference NumPy evaluator rather than PyTorch `Conv1d`), replacing the `v1` training-locus schematic vignette with a held-out `chr2R` 747-mutation saturation ISM audit, and detailing the `10.5-bp` helical ablation, homotypic Shea–Ackers saturation, and all four milestone Test evaluations.*

*Acknowledgments: Thank you to Jiayi Weng (`@Trinkle23897`) for [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/), which directly inspired this experiment, to Bernardo de Almeida, Alexander Stark, and colleagues for the open DeepSTARR benchmark, to Miles Cranmer (`@MilesCranmer`) for championing code-level scientific models, and to Chang M. Yun and Jacob Schreiber for sharp technical feedback on `v1`. Questions or ideas? Reach me at [wenkaihann@gmail.com](mailto:wenkaihann@gmail.com).*
