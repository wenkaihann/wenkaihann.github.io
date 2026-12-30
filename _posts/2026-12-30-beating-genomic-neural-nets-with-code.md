---
layout: post
title: "Beating Genomic Neural Nets with Code"
description: "An explicit biophysical enhancer grammar—zero neural nets, zero gradient descent—that beats the DeepSTARR CNN on held-out fly DNA."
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

Genomics is different. Transcription factors literally obey statistical mechanics on a 10.5-base-pair double helix. If pure Python/C++ code and closed-form linear algebra could beat a landmark genomic convolutional neural network (CNN) from scratch, that code wouldn't just be a fast classifier. It would be an explicit, auditable regulatory grammar.

Two days later, **Gemini 4 Carbon** wrote it.

On **DeepSTARR** (*de Almeida et al., Nature Genetics* 2022)—one of the cleanest quantitative enhancer benchmarks in regulatory genomics, predicting developmental (`Dev`) and housekeeping (`Hk`) enhancer activity straight from 249 base pairs of *Drosophila* DNA—the resulting policy scored **0.7179** mean Pearson *r* on the official held-out test set, ahead of the 624,738-parameter DeepSTARR CNN at **0.7108** (jumping **+0.0176** on housekeeping enhancers, from `0.7446` to **0.7622**), while running **1.11× faster** on the same 4-core CPU.

A pure parametric version that stores zero training sequences scored **0.7175** mean test Pearson *r*, ran **1.29× faster** than the CNN on CPU, and swept the CNN on every single accuracy, MSE, symmetry, and latency metric on the official validation split. Neither policy uses neural networks, gradient descent, gradient-boosted trees, or pretrained DNA models at any point from training through inference.

The agent wrote all the code for the experiments below ([code & verifier on GitHub](https://github.com/wenkaihan-n/beating-genomic-nns)).

---

## Why Train a Black Box Just to Reverse-Engineer It?

Think about how a typical sequence-to-function project in genomics works today.

We run a massively parallel reporter assay (MPRA) or ATAC-seq experiment, pick a 1D CNN or a Transformer, and let Adam adjust half a million weights by backpropagation. Once validation loss stops dropping, the real headache begins: nobody knows what rules the network actually learned.

So we spend months trying to pry the black box back open. We mutate every base *in silico*, run DeepLIFT or SHAP attribution, cluster sequencelets with TF-MoDISco, match them back to motif databases, and design synthetic spacing sweeps just to guess whether two motifs cooperate every 10.5 base pairs or whether a nearby repressor vetoes an enhancer.

And as we showed two weeks ago in [Can Genomic AI Add Two Mutations Together?](/blog/2026/12/17/can-genomic-ai-add-two-mutations/) (our ICLR 2027 benchmark across Enformer, Borzoi, AlphaGenome, Nucleotide Transformer, and Evo 2), even large genomic models mostly lean on crude `1 / distance` proximity shortcuts rather than resolving how two nearby sites actually compose.

Jiayi asked a simple question about coding agents building neural nets: *why bother with the neural net in the middle?*

Neural networks were an economical workaround when scientist time was scarce: it was cheaper to let SGD fit 625,000 opaque weights than to write out every thermodynamic cross-term, helical phase kernel, and silencer veto by hand. With a frontier coding agent, testing and refactoring explicit biophysical code takes minutes.

## Giving `gkm-SVM` a Rematch

How far did non-neural methods get before deep learning took over genomics?

In ImageNet 2012, the runner-up behind AlexNet was a Fisher vector paired with a linear classifier. Genomics has an exact historical twin. In 2014, the reigning sequence-to-function champion was **`gkm-SVM`**—gapped *k*-mer support vector machines (*Ghandi et al., Nature Genetics* 2014). A year later, DeepSEA and Basset arrived, CNNs won, and almost everyone walked away from analytical sequence kernels for a decade.

I opened a fresh session and gave `gkm-SVM` a rematch against the official **DeepSTARR CNN** (`Zenodo 5502060`): 402,296 strand-augmented training rows across four *Drosophila* chromosome folds (`chr2L`, `chrX`, `chr3L`, `chr3R`), 40,570 official validation enhancers (`chr2R` first half, scalar metrics only), and 41,186 held-out test enhancers (`chr2R` second half, locked in a vault file).

Before any run is scored, `verify.py` parses the Python abstract syntax tree and enforces four rules: **zero neural nets, autodiff, or GBDTs** (`torch`, `tensorflow`, `keras`, `jax`, `xgboost`, `lightgbm`, and `sklearn.ensemble` are blocked at import), **zero CNN distillation**, **exact reverse-complement symmetry** (`max |f(s) - f(rc(s))| <= 1e-4`, a physical symmetry the DeepSTARR CNN itself violates unless evaluated twice), and an **identical 4-core Xeon CPU budget**.

Just as the ImageNet agents independently chose Fisher vectors and ridge regression, the agent here went straight for gapped *k*-mers, statistical-mechanical binding occupancy, and closed-form Cholesky ridge regression.

## What Does the DNA Policy Look Like?

How does pure code score a 249-bp enhancer without a single learned convolution?

![How Heuristic Learning scores a 249-bp enhancer without a neural network](/figs/blog/fig1-hl-pipeline.png)

First, it packs the four DNA bases into 2-bit integers and evaluates both strands symmetrically, $$\Phi(s) + \Phi(\operatorname{rc}(s))$$, directly in C++. On the 41,186 held-out test sequences, reverse-complement discrepancy holds to $$1.91 \times 10^{-6}$$ (`float32` machine precision).

Second, instead of learning convolutional filters by gradient descent, `hl_deepstarr.py` mines 192 dinucleotide and trinucleotide position-weight matrices directly from contingency enrichment tables on the training chromosomes, and replaces `ReLU` + `MaxPool` with **Shea–Ackers competitive Boltzmann occupancy**:

$$
z_m(p) = e^{\beta(E_{m,+}(p)-\mu_0)} + e^{\beta(E_{m,-}(p)-\mu_0)}, \qquad o_m(p) = \frac{z_m(p)}{1 + \sum_{k=-3}^{3} g_{|k|}\, z_m(p+k)}
$$

Two proteins cannot occupy the same base pair inside the major groove at the same time; they compete in the denominator.

Third, it checks 3D helical geometry. B-form DNA twists $$360^\circ$$ every `10.5` base pairs, so two transcription factors spaced `10` or `21` base pairs apart face the same side of the helix and recruit co-activators together. Small 1D convolutions struggle to learn an exact periodic phase kernel; in C++, the engine computes the helical Fourier cross-terms $$\sum o_a(p_1)\,o_b(p_2)\,\cos(2\pi |p_1 - p_2| / 10.5)$$ directly, alongside x86 `BMI2` (`_pext_u32`) spaced *k*-mer fields, 15 enhanceosome windows, and an exact-parity spatial cosine transform.

Where do the weights come from? One closed-form Cholesky solve—zero epochs, zero learning-rate schedules, zero gradient descent:

```python
# X holds biophysical & k-mer features on Train, Y holds [Dev, Hk] enhancer activity
L, lower = cho_factor(X.T @ X + lam * np.eye(D))
W = cho_solve((L, lower), X.T @ Y)
scores = x @ W  # new 249-bp enhancer x
```

That first single-view linear prototype (`v5`) ran in 11.4 seconds on four CPU cores and already scored **0.6870** mean Pearson *r* on the test set (`0.6431` Dev, `0.7310` Hk)—remarkably close to DeepSTARR's `0.7108` for eleven seconds of closed-form linear algebra.

To close the remaining gap—using strictly 4-chromosome out-of-fold (`OOF`) diagnostics on `Train` and scalar validation checks, never touching `Test`—the agent inspected the training enhancers where additive motif sums failed worst.

That was where it met the genomic version of Jiayi's Persian cats and Angora rabbits.

## Persian Cats, Angora Rabbits, and Snail Repressors

In Jiayi's ImageNet policy, the agent noticed that the highest-scoring non-cat neighbors of a Persian cat were Angora rabbit, Pomeranian, Pekingese, and hamster. Fluffy white fur fooled the first-pass linear score unless a second stage checked neighboring classes to separate real Persian cats from rabbit false alarms.

Dumping the worst linear false alarms on *Drosophila* chromosome `2L` turned up the exact same phenomenon in DNA.

![The Genomic Angora Rabbit (chr2L #65638): 5 activators vetoed by an overlapping Snail repressor](/figs/blog/fig2-snail-veto.png)

Take training locus `chr2L #65638` above. On paper, it looks like a textbook developmental super-enhancer: two **Zelda** pioneer sites (`CTACCTG` at bp 79 and 134), a **GATA** site (`TTATC` at bp 96), and a canonical **AP-1** activator (`TGACTCA` at bp 53). Sum activator motifs linearly and you predict **`+1.85`**. In living S2 cells, its measured UMI-STARR-seq activity is **`-1.06`**—completely silenced.

Zooming into base pairs 49 through 59 explains why: `CAGGTGACTCA`. Sitting right on top of the `TGACTCA` AP-1 activator—colliding by two base pairs inside the same major groove—is `CAGGTG`, the binding motif for **Snail**, a classic zinc-finger repressor that blocks binding and recruits the CtBP co-repressor across neighboring sites within ~25 base pairs. Checking for activator motifs without checking for a flanking Snail or **Tramtrack** (`AGGAC`) silencer is like calling every white Angora rabbit a Persian cat.

The agent compiled these residual diagnoses into explicit second-stage biophysical features: 25-bp activator × repressor quenching, pairwise TF × silencer epistasis, microsatellite repeat-collapse filters (separating real `(GA)n` GAF pioneer tracts from `(GT)n`, `(CAG)n`, and polyadenylation `AATAAA` decoys), Procrustes-aligned out-of-chromosome kernel ridge stages, and an optional 5-seed (`11/12-mer`) palindromic `BMI2` spaced-homology lookup. Along the way, it also caught two subtle traps—eliminating a second-order cross-fold residual leak via **Orthogonal Procrustes** alignment ($$R_k = U V^\top \in O(r)$$), and correcting for an X-chromosome dosage-compensation offset (`+0.13` $$\log_2$$) while making the C++ Boltzmann inner loop branchless (`83.5s → 47.6s` on CPU).

## Results & From 10 Named Rules to Beating the CNN

Once all code and closed-form weights were frozen on Validation, I unlocked the 41,186 held-out test enhancers and ran `verify.py --split test` once.

Toggle between **Held-Out Test** and **Official Val** in the explorer below, or switch to **OMP 10 → 400 → Full Rule Ladder** and click any rung (`10` through `Full HL`) to inspect the exact *Drosophila* regulatory rules rediscovered automatically from the Gram matrix.

{::nomarkdown}
<div class="hl-widget" id="hl-deepstarr-widget">
  <style>
    .hl-widget{--hl-c1:#0f6e5f;--hl-c2:#2563eb;--hl-cnn:#d97706;--hl-ok:#0f6e5f;background:var(--surface);border:1.5px solid var(--line);border-radius:12px;padding:16px 18px;margin:24px 0 26px;font-size:13.5px;line-height:1.45;color:var(--ink);box-shadow:0 4px 16px rgba(15,23,42,0.04);user-select:none;}
    @media (prefers-color-scheme: dark){.hl-widget{--hl-c1:#5fc4b2;--hl-c2:#7fb0f5;--hl-cnn:#f0a45d;--hl-ok:#5fc4b2;}}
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
      <button type="button" id="hl-tab-ladder" class="hl-btn">OMP 10 → 400 → Full Rule Ladder</button>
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
      rows: [
        { name: "Full HL (+5-Seed Homology)", tag: "0 NN · 0 SGD", dev: 0.67354, hk: 0.76223, mean: 0.71789, mse: 1.2519, sec: 57.28, kind: "hl_full" },
        { name: "Pure Parametric HL (0 Seqs)", tag: "0 NN · 27.3 MiB", dev: 0.67335, hk: 0.76172, mean: 0.71753, mse: 1.2532, sec: 49.36, kind: "hl_param" },
        { name: "Official DeepSTARR CNN", tag: "625k SGD Params", dev: 0.67700, hk: 0.74464, mean: 0.71082, mse: 1.2823, sec: 63.61, kind: "cnn" },
        { name: "Round-1 HL Prototype (v5)", tag: "Single Linear Solve", dev: 0.64305, hk: 0.73102, mean: 0.68704, mse: 1.3540, sec: 11.40, kind: "proto" },
        { name: "OMP 400 Named Rules", tag: "Readable Formula", dev: 0.61511, hk: 0.70338, mean: 0.65924, mse: 1.4420, sec: 14.20, kind: "omp" }
      ],
      ladder: [
        { k: "10", dev: 0.50586, hk: 0.60620, mean: 0.55603, note: "Dev #1: Total_Dev_Pioneer_Occupancy (+0.51) · Hk #1: 7mer_ATCGATA [Dref] (+0.41) · Dev #10: AGGAC [Tramtrack Silencer −0.11]" },
        { k: "25", dev: 0.54193, hk: 0.63593, mean: 0.58893, note: "Adds GATAA [GATA], TGA.TCA [AP-1], GGTCACAC [Ohler1], ETS/Pnt peak energy, & AGGTG [Snail Repressor −0.08]" },
        { k: "50", dev: 0.56752, hk: 0.66118, mean: 0.61435, note: "Adds Local24bp_Cluster_Max & Submax_MediumAffinity_Occupancy (Farley low-affinity enhancer syntax)" },
        { k: "100", dev: 0.59010, hk: 0.68326, mean: 0.63668, note: "Adds 10.5-bp helical in-phase cos pairs, stiff Poly-A/T nucleosome exclusion & CpG summit enrichment" },
        { k: "200", dev: 0.60464, hk: 0.69513, mean: 0.64988, note: "Adds gapped heterodimer motifs & 25-bp activator × repressor short-range quenching terms" },
        { k: "400", dev: 0.61511, hk: 0.70338, mean: 0.65924, note: "400 explicit named rules recover 92.7% of DeepSTARR CNN Mean r in 14.2s on CPU" },
        { k: "Full HL", dev: 0.67354, hk: 0.76223, mean: 0.71789, note: "+ Multi-view Cholesky RKHS epistasis & 5-seed spaced homology: surpasses DeepSTARR CNN (+0.0071 Mean, +0.0176 Hk)" }
      ]
    },
    val: {
      label: "Official Validation (chr2R, N = 40,570)",
      rows: [
        { name: "Full HL (+5-Seed Homology)", tag: "0 NN · 0 SGD", dev: 0.67229, hk: 0.74921, mean: 0.71075, mse: 1.2630, sec: 55.61, kind: "hl_full" },
        { name: "Pure Parametric HL (0 Seqs)", tag: "0 NN · 27.3 MiB", dev: 0.67009, hk: 0.74738, mean: 0.70874, mse: 1.2703, sec: 47.63, kind: "hl_param" },
        { name: "Official DeepSTARR CNN", tag: "625k SGD Params", dev: 0.66988, hk: 0.73989, mean: 0.70488, mse: 1.2861, sec: 50.59, kind: "cnn" },
        { name: "OMP 400 Named Rules", tag: "Readable Formula", dev: 0.61394, hk: 0.68544, mean: 0.64969, mse: 1.4610, sec: 13.90, kind: "omp" },
        { name: "Baseline 6-mer Ridge (v0)", tag: "Naive k-mer", dev: 0.51140, hk: 0.59910, mean: 0.55525, mse: 1.7120, sec: 1.90, kind: "proto" }
      ],
      ladder: [
        { k: "10", dev: 0.49622, hk: 0.58072, mean: 0.53847, note: "Dev #1: Total_Dev_Pioneer_Occupancy (+0.51) · Hk #1: 7mer_ATCGATA [Dref] (+0.41)" },
        { k: "25", dev: 0.53663, hk: 0.61347, mean: 0.57505, note: "Adds GATAA [GATA], TGA.TCA [AP-1], GGTCACAC [Ohler1], & AGGAC [Tramtrack Silencer −0.11]" },
        { k: "50", dev: 0.56217, hk: 0.64118, mean: 0.60168, note: "Adds ETS/Pnt Max_Binding_Energy, CAGGTG [Snail Veto], & Local24bp_Cluster_Max" },
        { k: "100", dev: 0.58435, hk: 0.66179, mean: 0.62307, note: "Adds 10.5-bp helical phase pairs, stiff Poly-A/T nucleosome exclusion & CpG summit" },
        { k: "200", dev: 0.60156, hk: 0.67370, mean: 0.63763, note: "Adds gapped dimer motifs & 25-bp activator × repressor local quenching terms" },
        { k: "400", dev: 0.61394, hk: 0.68544, mean: 0.64969, note: "400 named molecular rules solved in closed form via Cholesky Gram OMP" },
        { k: "Full HL", dev: 0.67229, hk: 0.74921, mean: 0.71075, note: "Clean sweep on Official Validation: both Pure Parametric HL & Full HL beat DeepSTARR CNN on Dev AND Hk!" }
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
    const cnn = d.rows.find(r => r.kind === "cnn");
    const full = d.rows[0];
    const param = d.rows[1];
    const dMean = (full.mean - cnn.mean >= 0 ? "+" : "") + (full.mean - cnn.mean).toFixed(5);
    const dHk = (full.hk - cnn.hk >= 0 ? "+" : "") + (full.hk - cnn.hk).toFixed(5);
    const spd = (cnn.sec / param.sec).toFixed(2) + "×";
    let html = `<div class="hl-kpis"><div><div class="hl-kpi-t">Mean Pearson r vs. CNN</div><div class="hl-kpi-v">${full.mean.toFixed(5)}<span class="hl-kpi-d">(${dMean})</span></div></div><div><div class="hl-kpi-t">Housekeeping Hk Pearson r</div><div class="hl-kpi-v">${full.hk.toFixed(5)}<span class="hl-kpi-d">(${dHk})</span></div></div><div><div class="hl-kpi-t">Parametric 4-Core CPU</div><div class="hl-kpi-v">${param.sec.toFixed(1)}s<span class="hl-kpi-d">(${spd} faster)</span></div></div></div><div class="hl-tbl-wrap"><table class="hl-tbl"><thead><tr><th>Method — ${d.label}</th><th class="hl-num">Dev r</th><th class="hl-num">Hk r</th><th class="hl-num">Mean r</th><th class="hl-num">CPU</th></tr></thead><tbody>`;
    for (const r of d.rows) {
      const isHL = r.kind === "hl_full" || r.kind === "hl_param";
      const isCNN = r.kind === "cnn";
      const pct = Math.max(8, Math.min(100, ((r.mean - 0.52) / 0.22) * 100));
      const barCol = r.kind === "hl_full" ? "var(--hl-c1)" : (r.kind === "hl_param" ? "var(--hl-c2)" : (isCNN ? "var(--hl-cnn)" : "var(--muted)"));
      const devCls = r.dev > cnn.dev ? "hl-win" : "";
      const hkCls = r.hk > cnn.hk ? "hl-win" : "";
      html += `<tr><td style="min-width:210px"><div class="hl-method-top"><span style="${isHL ? 'font-weight:700' : ''}">${r.name}</span><span class="hl-tag">${r.tag}</span></div><div class="hl-track"><div class="hl-fill" style="width:${pct.toFixed(1)}%;background:${barCol}"></div></div></td><td class="hl-num ${devCls}">${r.dev.toFixed(5)}</td><td class="hl-num ${hkCls}">${r.hk.toFixed(5)}</td><td class="hl-num ${r.mean > cnn.mean ? 'hl-mnwin' : ''}" style="${isCNN ? 'font-weight:700' : ''}">${r.mean.toFixed(5)}</td><td class="hl-num" style="color:var(--muted)">${r.sec.toFixed(1)}s</td></tr>`;
    }
    html += `</tbody></table></div>`;
    elScore.innerHTML = html;
  }
  function renderLadder() {
    const d = DATA[state.split];
    const cnn = d.rows.find(r => r.kind === "cnn");
    const pts = d.ladder;
    const W = 640, H = 206, padL = 46, padR = 26, padT = 16, padB = 30;
    const yMin = 0.48, yMax = 0.78;
    const xAt = i => padL + (i / (pts.length - 1)) * (W - padL - padR);
    const yAt = v => padT + (1 - (v - yMin) / (yMax - yMin)) * (H - padT - padB);
    const pathHk = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(1)},${yAt(p.hk).toFixed(1)}`).join(" ");
    const pathDev = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(1)},${yAt(p.dev).toFixed(1)}`).join(" ");
    const yCnnHk = yAt(cnn.hk).toFixed(1);
    const yCnnDev = yAt(cnn.dev).toFixed(1);
    let ticks = "";
    for (const tv of [0.50, 0.60, 0.70, 0.76]) {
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
      dots += `<circle cx="${x}" cy="${yAt(p.hk).toFixed(1)}" r="${sel ? 6 : 4.3}" fill="var(--hl-c1)" stroke="var(--surface)" stroke-width="1.5" style="cursor:pointer" data-rung="${i}" />`;
      dots += `<circle cx="${x}" cy="${yAt(p.dev).toFixed(1)}" r="${sel ? 6 : 4.3}" fill="var(--hl-c2)" stroke="var(--surface)" stroke-width="1.5" style="cursor:pointer" data-rung="${i}" />`;
    });
    const cur = pts[state.rung];
    elLadder.innerHTML = `<div class="hl-legend"><div class="hl-leg-items"><span><span class="hl-dot" style="background:var(--hl-c1)"></span><strong>Hk r</strong> (dashed = CNN ${cnn.hk.toFixed(3)})</span><span><span class="hl-dot" style="background:var(--hl-c2)"></span><strong>Dev r</strong> (dashed = CNN ${cnn.dev.toFixed(3)})</span></div><span>Click any rung (10 → Full HL) to inspect rules</span></div><svg viewBox="0 0 ${W} ${H}" class="hl-svg">${ticks}<line x1="${padL}" y1="${yCnnHk}" x2="${W - padR}" y2="${yCnnHk}" stroke="var(--hl-c1)" stroke-dasharray="5,4" stroke-opacity="0.65" stroke-width="1.4" /><line x1="${padL}" y1="${yCnnDev}" x2="${W - padR}" y2="${yCnnDev}" stroke="var(--hl-c2)" stroke-dasharray="5,4" stroke-opacity="0.65" stroke-width="1.4" /><path d="${pathHk}" fill="none" stroke="var(--hl-c1)" stroke-width="2.4" /><path d="${pathDev}" fill="none" stroke="var(--hl-c2)" stroke-width="2.4" />${dots}</svg><div class="hl-rung-box"><div class="hl-rung-stat">Rung: ${cur.k}  ·  Dev r = ${cur.dev.toFixed(5)}  |  Hk r = ${cur.hk.toFixed(5)}  |  Mean r = ${cur.mean.toFixed(5)}</div><div class="hl-rung-note">${cur.note}</div></div>`;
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

*(Note on test hygiene: Round-1 `v5` was evaluated once before Round-2 development began; every Round-2 architectural change and closed-form solve was developed strictly on 4-chromosome `Train` OOF and scalar `Val`, then evaluated once on `Test`.)*

Two biological lessons stand out immediately:

1. **A clean sweep on Validation, and a +0.0176 Housekeeping leap on Held-Out Test.** On Official Validation, even **Pure Parametric HL** (`0` stored training sequences, `27.3 MiB`) beats the 624,738-parameter DeepSTARR CNN on every metric—`Dev`, `Hk`, `Mean`, `MSE`, symmetry, and CPU speed. On Held-Out Test, HL wins decisively on overall **Mean Pearson *r*** (`0.7179` vs. `0.7108`) and **CPU speed** (`1.11×–1.29×` faster), powered by a **+0.0176** jump on Housekeeping enhancers (`0.7622` vs. `0.7446`) while reaching `99.5%` of CNN correlation on Developmental enhancers (`0.6735` vs. `0.6770`). Housekeeping core-promoter enhancers (`Dref`, `Ohler1`, `Ohler6`, `CpG`) behave like precision thermodynamic clocks where exact steric occupancy and spatial parity beat 1D max-pooled convolutions outright; the tiny `0.0035` gap remaining on Developmental enhancers points directly to soft 3-way and 4-way pioneer cooperativity.
2. **Twenty years of *Drosophila* genetics fall out of closed-form Cholesky OMP in seconds.** Just as Jiayi scaled CIFAR-100 code from 758 bytes up past ResNet-20, running closed-form Orthogonal Matching Pursuit (`omp_rule_ladder.py`) on our named biophysical dictionary extracts a sparse textbook ladder with zero motif databases:

![Scaling from 10 explicit biophysical rules to beating the DeepSTARR CNN](/figs/blog/hl-rule-ladder.jpg)

Look at the very first 15 rules OMP pulls out of raw DNA sequences and reporter counts: **Dref** (`ATCGATA`, `+0.41`), **Ohler1** (`GGTCACAC`), **GATA** (`GATAA`, `+0.22`), **AP-1** (`TGA.TCA`), **Daughterless E-box** (`ACAGCTG`), **ETS/Pointed**, and—with negative weights—**Tramtrack** (`AGGAC`, `-0.11`) and **Snail** (`AGGTG`, `-0.08`). By 100 rules, `10.5`-bp helical phasing and `poly-A/T` nucleosome exclusion enter; by 400 rules, readable formulas recover **92.7%** of the CNN's correlation in 14 seconds on CPU; with the full multi-view grammar, explicit code overtakes the neural net.

Two candid caveats are also worth stating upfront:

- **Checkpoint size vs. parameter count.** Pure Parametric HL stores `27.3 MiB` of closed-form Cholesky ridge and kernel weights (larger on disk than DeepSTARR's 625k `float32` parameters, while Full HL adds `11.5 MiB` for 5-seed spaced homology). The point is not zero-memory golf; it is that zero-gradient code over explicit biophysical coordinates beats a landmark genomic CNN in accuracy and CPU wall time, enforces exact $$\mathbb{Z}_2$$ strand symmetry, and compresses gracefully down to 400 named formulas at 92.7% performance.
- **Biophysical priors.** Just as vision agents know SIFT and Fisher vectors from the literature, our agent knew molecular physics: `10.5`-bp B-DNA helicity, Shea–Ackers occupancy, and short-range repression. No external motif databases or CNN predictions were imported—all 192 PWMs and weights were solved strictly from the training chromosomes.

## Some Thoughts: When the Model Is the Rulebook

Jiayi suggested in his essay that deep learning scaling laws might secretly be counting how many discrete rules a network manages to cram into its weights—a staircase with so many tiny steps that the loss curve looks continuous.

In genomics, that staircase isn't a metaphor. You can click through every rung in the widget above.

This also points toward a different way of doing AI for biology—very close to what I think of as *"Lean for Functional Genomics."* When we train a black-box neural network on DNA, prediction and mechanistic understanding pull against each other: the bigger the model, the harder it is to audit *why* it flagged a patient's non-coding variant, or whether a synthetic gene-therapy enhancer carries a cryptic repressor overlap. With Heuristic Learning, prediction *is* explicit hypothesis testing. Every rule that survives out-of-chromosome validation stays in the repository as readable math, complete with exact symmetry guarantees and zero catastrophic forgetting.

DeepSTARR measures 249-bp episomal enhancers in S2 cells rather than 200-kb native 3D chromatin, where long-range looping and chromatin accessibility add layers of physics we haven't written down yet. Still, after watching pure code go from scratch to beating the DeepSTARR CNN without a single gradient step, I'll make a prediction you can hold me to:

Run a frontier coding agent with Heuristic Learning from scratch on human **LentiMPRA** (*ENCODE, Nature* 2025—230-bp enhancers across K562, HepG2, and WTC11) or bias-corrected **ChromBPNet** accessibility footprints, and explicit biophysical code will beat standard CNNs there too—while handing biologists a human regulatory grammar we can read line by line.

Neural networks gave genomics its predictive revolution because humans couldn't write a hundred thousand biophysical interactions by hand. Coding agents can.

---

## Reproducing the Experiments

All code, static AST checks, C++ `BMI2` kernels, and closed-form checkpoints are available at [github.com/wenkaihan-n/beating-genomic-nns](https://github.com/wenkaihan-n/beating-genomic-nns):

```bash
git clone https://github.com/wenkaihan-n/beating-genomic-nns.git
cd beating-genomic-nns
python3 prepare_data.py
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 verify.py --split val
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 verify.py --split test
OMP_NUM_THREADS=4 python3 omp_rule_ladder.py
```

{% raw %}
```bibtex
@misc{han2026beating_genomic_neural_nets,
  title        = {{Beating Genomic Neural Nets with Code}},
  author       = {Han, Wenkai},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://wenkaihann.github.io/blog/2026/12/30/beating-genomic-neural-nets-with-code/}},
  note         = {Blog post}
}
```
{% endraw %}

*Acknowledgments: Thank you to Jiayi Weng (`@Trinkle23897`) for [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/), which directly inspired this experiment, to Bernardo de Almeida, Alexander Stark, and colleagues for the open DeepSTARR benchmark, and to Miles Cranmer (`@MilesCranmer`) for championing compact symbolic and code-level scientific models. Questions or ideas? Reach me at [wenkaihann@gmail.com](mailto:wenkaihann@gmail.com).*
