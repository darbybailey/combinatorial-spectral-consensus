# Phase-Aware Combinatorial Spectral Consensus on Punctured Hypercubes & Cross-Polytope Parseval Fusion

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24948727.svg)](https://doi.org/10.5281/zenodo.24948727)

**Zenodo:** version DOI [10.5281/zenodo.24948727](https://doi.org/10.5281/zenodo.24948727) · concept DOI [10.5281/zenodo.24948726](https://doi.org/10.5281/zenodo.24948726)

**Author:** Darby Bailey McDonough ([ORCID: 0000-0003-4072-6191](https://orcid.org/0000-0003-4072-6191))  
**Release:** `v1.0.0` (2026-12-07) | **License:** MIT

Deterministic mathematical framework, five exact general-$m$ theorems, camera-ready LaTeX paper, publication figures, and zero-trust Python verification suite for multiscale signal consensus, blind contrast-inversion recovery, and multi-phase geometric conflict detection on punctured hypercubes $H_m = Q_m \setminus \{\emptyset\}$.

---

## Core Mathematical & Applied Results

1. **Exact Punctured-Hypercube Null Theorem (Theorem 1):** Under pairwise-orthogonal equal-variance inputs, the null-weighted Hasse adjacency matrix on $H_m$ has exact Perron–Frobenius spectral radius $\rho(A_{\mathrm{null}}) = m - 1$ with unique strictly positive eigenvector $v_S = \sqrt{|S|}$ for all $m \ge 2$.
2. **General-$m$ Caterpillar Sequential-Tree Noise Penalty (Theorem 2):** Sequential pairwise averaging amplifies incoherent variance by $m(1 + 2^{3-2m})/3$ over uniform barycentric fusion ($1.125\times$ at $m=3$, $2.004\times$ at $m=6$, $3.333\times$ at $m=10$).
3. **Remediated Null-Control Audit:** Anchoring Perron–Frobenius coupling to $(m-1)/\rho(H_m)$ and gating by excess Parseval coherence widens Coherent-vs-2D-IAAFT separation from **18.22 points** (`93.83` vs. `75.61`) to **85.39 points** (`88.88 ± 0.35` vs. `3.49 ± 6.92`).
4. **Signed Spectral Balance Decomposition on $H_m$ (Theorem 4):** Comparing $(|W|, W_{\mathrm{signed}}, W_+)$ via the Spectral Frustration Gap $\Delta_{\mathrm{frust}}$ and Polarity Inversion Gap $\Delta_{\mathrm{inv}}$ separates balanced single-phase contrast inversion ($\Delta_{\mathrm{frust}} = 0$, **8/8 blind polarity recovery** on NIST NCNR `Ni/Fe/Ti` and `Al/Ti/Ni` SANS contrasts) from rank-$\ge 2$ multi-phase geometric conflict ($\Delta_{\mathrm{frust}} = 0.0280 > 0$).
5. **Cross-Polytope Per-Band Parseval Fusion (Theorem 5):** Lifting weights from the simplex $\Delta_{m-1}$ to the signed $\ell_1$ cross-polytope $\diamond_{m-1}$ boosts Guinier-band output-to-mean-input power ratio by **+65.5%** (`0.490 → 0.811`) on `Ni/Fe/Ti` and **+86.5%** (`0.327 → 0.610`) on `Al/Ti/Ni` under blind sign alignment, and up to **2.51×** (`1.229`) and **5.00×** (`1.635`) under per-shell matched filtering.

---

## Verified Benchmark Tables (Fixed Seed `20261207`)

### 256×256 Remediated vs. Original Scoreboard

| Scenario | Original (/100) | Remediated (/100) |
| :--- | :---: | :---: |
| Coherent 3× Phantom | 93.83 | **88.88 ± 0.35** |
| Radius-Aligned Norm | 93.10 | **83.99 ± 1.91** |
| Shuffled-Center Reg. | 88.88 | **53.80 ± 12.73** |
| Multi-Scale Mismatch | 85.99 | **42.09 ± 5.78** |
| NIST SANS Signed SLD | 82.99 | **18.58 ± 1.54** |
| FT Phase-Rand Null | 77.88 | **5.41 ± 9.80** |
| 2D IAAFT Surrogate | 75.61 | **3.49 ± 6.92** |
| Isotropic 2D fBm GRF | 74.67 | **2.68 ± 6.28** |

### 4-Regime Signed Hasse Diagnostics (Guinier Band $k \in [1,8]$)

| Regime / Scenario | $R_{\mathrm{PF},|W|}^{\mathrm{exc}}$ | $\Delta_{\mathrm{inv}}$ | $\Delta_{\mathrm{frust}}$ | Blind Sign Acc. |
| :--- | :---: | :---: | :---: | :---: |
| I. Coherent SANS (Fe/Cr/Ni) | 0.9808 | 0.0000 | 0.0000 | 8/8 |
| IIa. Signed SANS (Ni/Fe/Ti) | 0.9738 | 0.0819 | 0.0000 | 8/8 |
| IIb. Null-Matrix (Al/Ti/Ni) | 0.5057 | 0.0455 | 0.0001 | 8/8 |
| IIIa. Rank-2 Multi-Phase Conflict | 0.0000 | 0.0394 | **0.0280** | N/A |
| IIIb. Misregistered Multi-Sensor | 0.0000 | 0.0000 | 0.0000 | N/A |
| IV. 2D IAAFT Null Surrogate | 0.2114 | 0.0024 | 0.0004 | N/A |

---

## Repository Layout

```text
combinatorial-spectral-consensus-v1/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── .zenodo.json
├── zenodo_metadata.json
├── push_to_zenodo.sh
├── .github/workflows/verify.yml
├── scripts/
│   ├── generate_paper_assets.py       # Theorems 1-3, 256x256 audit, NIST b_coh, simplex sweep (fig1-fig4, tables 1-3)
│   └── frontier_signed_consensus.py   # Theorems 4-5, signed Hasse phase diagram & cross-polytope fusion (fig5-fig6, table 4)
├── paper/
│   ├── Combinatorial_Spectral_Consensus_v1.tex
│   └── references.bib
└── paper_assets/
    ├── fig1_general_m_scaling.{pdf,png}
    ├── fig2_remediated_scoreboard.{pdf,png}
    ├── fig3_nist_sans_contrast.{pdf,png}
    ├── fig4_simplex_landscape.{pdf,png}
    ├── fig5_signed_frustration_phase_diagram.{pdf,png}
    ├── fig6_cross_polytope_fusion_recovery.{pdf,png}
    ├── table_{theorems,scoreboard,nist_sans,frontier_regimes}.tex
    ├── *.json, benchmark_summary.csv
    └── SHA256SUMS.txt
```

---

## Quickstart & Publishing Workflow

### 1. Reproduce all figures, tables, and verification receipts locally
```bash
pip install -r requirements.txt
python3 scripts/generate_paper_assets.py
python3 scripts/frontier_signed_consensus.py
```

### 2. Compile the camera-ready PDF
```bash
cd paper
pdflatex Combinatorial_Spectral_Consensus_v1.tex
bibtex Combinatorial_Spectral_Consensus_v1
pdflatex Combinatorial_Spectral_Consensus_v1.tex
pdflatex Combinatorial_Spectral_Consensus_v1.tex
```

### 3. Push to GitHub & Mint Zenodo DOI
* **Option A (GitHub-to-Zenodo Release):** Push this repository to GitHub, enable it in Zenodo's GitHub settings, and publish a GitHub Release tagged `v1.0.0`. Zenodo automatically ingests `.zenodo.json` and `CITATION.cff` to mint both a Concept DOI and Version DOI.
* **Option B (Direct Zenodo API via `grokbot`):**
  ```bash
  export ZENODO_TOKEN="your_zenodo_token"
  bash push_to_zenodo.sh            # creates draft deposition for browser preview
  bash push_to_zenodo.sh --publish  # mints immutable DOI once verified
  ```

---

## Scope Boundaries & AI-Usage Disclosure

* **Physical Scope:** Authentic physical validation uses NIST NCNR bound coherent neutron scattering lengths $b_{\mathrm{coh}}$ (Fe, Cr, Ni, Al, Ti). Smooth Woods–Saxon fields are strictly quarantined as dimensionless radial-envelope test phantoms and are not descriptors of alloy microstructure.
* **Non-Cryptographic Scope:** This is a deterministic signal-processing and multi-modal fusion diagnostic, not a cryptographic primitive.
* **AI-Usage Disclosure:** Gemini and Grok assisted with literature auditing, algebraic checking, and Python/LaTeX drafting. All proofs, scripts, outputs, and claims were independently verified and approved by the human author.
