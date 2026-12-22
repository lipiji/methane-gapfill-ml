# Supporting Information

**FluxBERT: Cross-site pretraining improves gap filling of wetland methane fluxes measured by eddy covariance**

*Agricultural and Forest Meteorology* — Supporting Tables S1–S4 and Figures S1–S3

---

## Contents

- **Table S1.** Inventory of the 17 target sites, 24 external source wetlands, physical predictor quality-control corrections, and FluxBERT / baseline model hyperparameters.
- **Table S2.** Paired statistical tests across all comparators (10,000-resample site and 12-cluster bootstrap confidence intervals, two-sided Wilcoxon signed-rank tests, Holm multiplicity adjustments, and 17-fold leave-one-site-out worst-case *p*-values).
- **Table S3.** Mechanistic diagnostics: 2×2 local scale decomposition (`A–E`) and in-season whole-day meteorological permutation test across five gap durations.
- **Table S4.** Warm-season water-table-stratified temperature response fidelity (`TA × WTD`, 120 cells across 16 sites), high-emission ($\ge P_{90}$) peak attenuation, and independent 10% calibration-split 90% conformal prediction intervals.
- **Fig. S1.** Extended gap analyses: 12 h and 18 h crossover checks, 14-day contiguous gaps (30-day window across 13 target sites), and realistic empirical outage weightings (`realistic_0.1`, 1,500 gaps).
- **Fig. S2.** Mechanistic checks and capacity sensitivity: 2×2 local scale decomposition, in-season meteorological permutation error inflation, and Pre-LN Transformer capacity scaling (`6L / 12L / 24L`).
- **Fig. S3.** Biophysical and uncertainty diagnostics: warm-season `TA × WTD` response fidelity, universal $\ge P_{90}$ peak attenuation, and independent 90% conformal interval scores.

---

## Table S1. Site Inventory, Subsurface Quality Control, and Model Specifications

### S1a. Target Sites (17 Sites; 12 Spatial Clusters at 50 km) and External Source Pool (24 Sites)

| Site ID | Wetland Class | Lat / Lon (°) | Span (yr) | Valid $F_{\text{CH4}}$ | Fit Valid | Fit $\mu / \sigma$ ($\text{nmol m}^{-2}\text{ s}^{-1}$) | 50 km Cluster | 14 d Eligible |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| US-Uaf | Bog (permafrost) | 64.87 / −147.86 | 8.0 | 23,914 | 13,669 | 2.07 / 4.50 | Singleton | Yes |
| US-Los | Fen | 46.08 / −89.98 | 5.0 | 47,393 | 27,773 | 20.09 / 31.70 | Singleton | Yes |
| SE-Deg | Fen | 64.18 / 19.56 | 5.0 | 43,278 | 27,763 | 36.41 / 29.98 | Singleton | Yes |
| FI-Sii | Fen* (Siikaneva) | 61.83 / 24.19 | 6.0 | 46,743 | 22,249 | 40.95 / 50.05 | Finland (0.5 km) | Yes |
| FI-Si2 | Bog* (Siikaneva) | 61.84 / 24.20 | 5.0 | 21,401 | 13,825 | 47.11 / 113.34 | Finland (0.5 km) | No |
| CA-SCB | Bog | 61.31 / −121.30 | 3.9 | 18,982 | 6,267 | 46.40 / 32.34 | Singleton | Yes |
| NZ-Kop | Bog (S. Hem.) | −37.39 / 175.55 | 4.0 | 20,629 | 13,145 | 49.86 / 27.86 | Singleton | No |
| FI-Lom | Fen | 68.00 / 24.21 | 5.0 | 31,458 | 18,347 | 50.74 / 50.48 | Singleton | Yes |
| JP-BBY | Bog | 43.32 / 141.81 | 4.0 | 11,336 | 6,752 | 54.08 / 37.12 | Singleton | Yes |
| BR-Npw | Swamp (tropical) | −16.50 / −56.41 | 3.1 | 21,858 | 11,696 | 83.87 / 109.92 | Singleton | Yes |
| US-Twt | Rice (managed) | 38.11 / −121.65 | 8.3 | 63,360 | 35,392 | 30.04 / 56.02 | California Delta | Yes |
| US-Tw4 | Marsh | 38.10 / −121.64 | 6.0 | 52,355 | 27,972 | 70.04 / 58.67 | California Delta | Yes |
| US-Myb | Marsh | 38.05 / −121.77 | 9.0 | 88,120 | 48,682 | 172.33 / 135.85 | California Delta | Yes |
| US-Tw1 | Marsh | 38.11 / −121.65 | 8.0 | 43,226 | 25,835 | 179.17 / 118.17 | California Delta | Yes |
| US-WPT | Marsh | 41.46 / −83.00 | 3.0 | 17,465 | 9,214 | 156.29 / 192.62 | Ohio (41.5 km) | Yes |
| US-OWC | Marsh (high flux) | 41.38 / −82.51 | 1.8 | 4,130 | 1,655 | 710.42 / 509.23 | Ohio (41.5 km) | No |
| JP-Mse | Rice (1-yr) | 36.05 / 140.03 | 1.0 | 4,445 | 2,445 | 45.94 / 39.98 | Singleton | No |
| **24 Sources** | **9 Tundra, 4 Swamp, 3 Fen, 3 Marsh, 3 Salt, 1 Bog, 1 Mang.** | **Min 57.2 km** | **87.8** | **398,170** | **224,720** | **71.07 / 216.27** | **0 overlap** | **22 sites** |

*\*FI-Sii and FI-Si2 carry erroneous MANGROVE labels in raw FLUXNET-CH4 metadata and are verified as boreal peatlands following Irvin et al. (2021).*

### S1b. Physical Subsurface Quality-Control Corrections (`configs/afm/feature_map_verified.csv`)

Across all 45 candidate FLUXNET-CH4 sites, physical consistency screening against non-freezing ($T_a > 2\,^\circ\text{C}$) 24–72 h rainfall responses ($\Delta\text{WTD}_{\text{rain}} > 0$ under the `+above surface` convention) and seasonal soil-to-air temperature tracking identified and corrected four upstream errors: (1) inverted WTD signs at FI-Sii (24 h rainfall *r* = −0.680; summer corr(WTD, SWC) = −0.917), FI-Si2 (*r* = −0.369), and source site DE-Hte (72 h rainfall *r* = −0.327), each corrected by multiplying by −1; and (2) a six-month seasonal phase inversion in $\text{TS}_{1..3}$ at Arctic tundra source site US-Atq (Jan–Mar TS $+6.0\,^\circ\text{C}$ at $T_a = -25\,^\circ\text{C}$; Jul–Sep TS $-11.5\,^\circ\text{C}$ at $T_a = +8.9\,^\circ\text{C}$, *r* = −0.316), excluded from the verified mapping. All remaining active channels (37 TS in °C, 23 WTD in m positive upward, 14 SWC in 0–100%) passed verification.

### S1c. FluxBERT and Comparator Hyperparameters & Convergence Verification

- **FluxBERT primary configuration (6L)**: 6 Pre-LN Transformer encoder layers (`norm_first=True`, GELU activations, $d_{\text{model}} = 768$, 12 attention heads, $d_{\text{ff}} = 3072$, dropout 0.1, 42.85M parameters). Inputs comprise 12 static features in Baseline (4 meteorology + 4 availability flags + 4 annual/diurnal $\sin/\cos$) or 18 in Extended (+3 subsurface + 3 flags), 12 multiscale sinusoidal relative position encodings centered on the window midpoint, and 2 masked flux channels (binary visibility mask $m_i$ and standardized visible flux), totaling $D_{\text{in}} = 26$ (Baseline) or 32 (Extended).
- **Optimization**: AdamW (weight decay 0.01, gradient clipping 1.0), warmup-cosine decay to 5% of peak learning rate (peak $3\times 10^{-4}$ for 6L, warmup 300 steps), effective batch size 64, site-balanced source batch sampling, and validation early stopping every 100 steps (`min_steps = 1000`, patience 10 evaluations, max 8,000 source / 4,000 target steps).
- **Capacity scaling variants (Fig. S2c)**: 12L ($d = 768, h = 12$, 85.37M, peak lr $1.5\times 10^{-4}$, warmup 400) and 24L ($d = 1024, h = 16, d_{\text{ff}} = 4096$, 302.87M, peak lr $10^{-4}$, warmup 500).
- **Pretrained BiLSTM**: 4 bidirectional LSTM layers ($d = 768$, 14.50M parameters) sharing identical inputs, relative encodings, prediction head, masked MSE loss, and early stopping.
- **Trees & MLP**: Random Forest (500 trees, 12-trial search), XGBoost (12-trial search), MLP (9-trial search). Boundary-aware trees add 6-dimensional visible anchor features (left/right nearest visible flux, normalized distances, left/right availability indicators) trained on 1,500 simulated contiguous-gap windows per target site; cross-site pooled trees combine 2,400 site-balanced source windows with 1,500 target windows while tuning target sample weight ratio $\in \{0.5, 1, 2, 4\}$ on validation NMAE.
- **Convergence and leakage verification**: Across all 936 individual deep learning training trajectories across all runs, 0 / 936 reached their best validation score at the final step (932 / 936 triggered early stopping). An automated hidden-label permutation audit on three sentinel sites (JP-Mse, US-Uaf, US-OWC) shifted and shuffled withheld test truth by $+12345.0$ and verified exact 0.0 input and prediction difference across all 12 checks.

---

## Table S2. Paired Statistical Inference and Leave-One-Site-Out Sensitivity

Paired differences ($\Delta\text{NMAE} = \text{FluxBERT} - \text{Comparator}$; negative values favor FluxBERT) evaluated with 10,000-resample site ($n = 17$) and spatial-cluster ($n = 12$) bootstrap 95% confidence intervals, two-sided Wilcoxon signed-rank *p*-values, Holm multiplicity adjustments, and worst-case *p*-value across all 17 leave-one-site-out (LOO) subsets.

| Comparator (Baseline meteorology) | $\Delta$ Mean NMAE | 95% Site Bootstrap CI | Wins (of 17) | Site *p* | Cluster *p* (Holm) | LOO Max *p* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FluxBERT w/o pretraining | −0.0736 | [−0.1650, −0.0209] | 15 / 17 | 0.00015 | 0.0024 (0.0117) | 0.00031 |
| Cross-site RF (+boundaries) | −0.0383 | [−0.0752, −0.0121] | 12 / 17 | 0.0056 | 0.0161 (0.039) | 0.0110 |
| Cross-site XGB (+boundaries) | −0.0349 | [−0.0693, −0.0104] | 11 / 17 | 0.0202 | 0.0342 (0.068) | 0.0386 |
| Pretrained BiLSTM | +0.0075 | [−0.0091, +0.0247] | 9 / 17 | 0.644 | 0.569 (n.s.) | 0.940 |
| Linear interpolation (all gaps) | −0.0272 | [−0.0644, +0.0085] | 9 / 17 | 0.284 | 0.301 (n.s.) | 0.433 |
| SAITS (single-site) | −0.1504 | [−0.2072, −0.1030] | 14 / 17 | 0.00021 | 0.0010 (0.005) | 0.00044 |
| Single-site RF (+boundaries) | −0.1457 | [−0.3266, −0.0369] | 17 / 17 | 0.00002 | 0.0005 (0.003) | 0.00003 |
| Single-site XGB (+boundaries) | −0.1736 | [−0.4090, −0.0362] | 16 / 17 | 0.00003 | 0.0005 (0.003) | 0.00006 |
| Single-site RF (Irvin baseline) | −0.2585 | [−0.4799, −0.1180] | 17 / 17 | 0.00002 | 0.0005 (0.003) | 0.00003 |
| Single-site XGB (Irvin baseline) | −0.2538 | [−0.4648, −0.1180] | 17 / 17 | 0.00002 | 0.0005 (0.003) | 0.00003 |
| Single-site MLP (Irvin baseline) | −0.2774 | [−0.5017, −0.1302] | 17 / 17 | 0.00002 | 0.0005 (0.003) | 0.00003 |
| FluxBERT 0% Calibrated | −0.0062 | [−0.0268, +0.0131] | 9 / 17 | 0.678 | 0.677 (n.s.) | 0.980 |
| 24-site RF 0% Calibrated | −0.1049 | [−0.1342, −0.0785] | 17 / 17 | 0.00002 | 0.0005 (0.003) | 0.00003 |
| 24-site XGB 0% Calibrated | −0.1066 | [−0.1375, −0.0793] | 17 / 17 | 0.00002 | 0.0005 (0.003) | 0.00003 |
| FluxBERT-24L (Scaling) | +0.0168 | [+0.0009, +0.0329] | 5 / 17 | 0.045 | 0.064 (n.s.) | 0.088 |

---

## Table S3. Mechanistic Diagnostics: 2×2 Scale Decomposition and Meteorological Permutation

### S3a. 2×2 Local Flux Scale Decomposition on Frozen Pretrained Weights

| Regime | Flux Mean ($\mu$) | Flux Std ($\sigma$) | 17-Site Mean NMAE | 15-Site Mean NMAE (excl. US-Uaf, US-OWC) |
| :--- | :--- | :--- | :---: | :---: |
| A (0% Direct) | Source ($\mu_{\text{pool}}$) | Source ($\sigma_{\text{pool}}$) | 0.6417 | 0.4675 |
| B (Mean only) | Target ($\mu_s$) | Source ($\sigma_{\text{pool}}$) | 0.6572 | 0.4959 |
| C (Std only) | Source ($\mu_{\text{pool}}$) | Target ($\sigma_s$) | 1.2806 | 0.4494 |
| D (0% Calibrated) | Target ($\mu_s$) | Target ($\sigma_s$) | **0.3712** | **0.3400** |
| E (Fine-tuned) | Target ($\mu_s$) | Target ($\sigma_s$) | **0.3581** | **0.3238** |
| Interaction $(D - B - C + A)$ | — | — | **−0.9249** | **−0.1379** |

### S3b. In-Season Whole-Day Meteorological Permutation ($\Delta\text{NMAE} = \text{Permuted} - \text{Unpermuted}$)

| Model | 0.5 h | 6 h | 1 d | 3 d | 7 d | 5-Duration Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FluxBERT (pretrained)** | +0.0424 | +0.0532 | +0.0375 | +0.0422 | +0.0347 | **+0.0420** |
| FluxBERT w/o pretraining | +0.0428 | +0.0480 | +0.0396 | +0.0425 | +0.0376 | +0.0421 |
| Single-site XGB (+boundaries) | +0.0322 | +0.0390 | +0.0216 | +0.0281 | +0.0270 | +0.0296 |

---

## Table S4. Warm-Season Water-Table Response, High-Emission Attenuation, and Conformal Intervals

Summary across 120 supported `(high/low WTD × 5 air-temperature quintiles)` biophysical cells (16 sites, 48 paired water-table contrasts), 28,912 held-out observations at or above each site's training-period $P_{90}$, and independent 10% calibration-split 90% simultaneous block conformal prediction intervals.

| Model | `TA × WTD` Weighted NMAE | WTD Contrast Abs. Error ($\text{nmol m}^{-2}\text{ s}^{-1}$) | $\ge P_{90}$ Peak Attenuation (%) | 90% Winkler Interval Score | 90% Point Coverage (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MDS (REddyProc)* | 0.045* | 4.9* | −48.0% | 459* | 93.5%* |
| Linear interpolation | 0.095 | 5.5 | −47.8% | 505 | 94.3% |
| **FluxBERT (pretrained)** | **0.126** | **6.3** | **−45.1%** | **486** | **94.2%** |
| FluxBERT 0% Calibrated | 0.126 | 6.3 | −52.9% | 498 | 94.5% |
| Pretrained BiLSTM | 0.162 | 9.8 | −43.9% | 481 | 95.0% |
| FluxBERT w/o pretraining | 0.176 | 8.7 | −42.8% | 495 | 93.9% |
| Cross-site RF (+boundaries) | 0.185 | 8.3 | −48.4% | 471 | 94.1% |
| Cross-site XGB (+boundaries) | 0.188 | 7.5 | −47.1% | 474 | 93.9% |
| Single-site RF (+boundaries) | 0.225 | 11.9 | −45.3% | 523 | 93.5% |
| Single-site RF (Irvin) | 0.365 | 20.1 | −48.0% | 531 | 92.2% |
| Single-site XGB (Irvin) | 0.367 | 19.5 | −47.9% | 535 | 92.6% |
| SAITS (single-site) | 0.379 | 17.2 | −62.9% | 528 | 94.1% |

*\*MDS evaluates only fillable gaps (42.4% coverage at 7 d).*

---

## Supporting Figures

![Fig. S1](figures/figS01_extended_gaps_realistic.png)

**Fig. S1.** Extended gap analyses. (a) Fine-grained 12 h and 18 h checks across 17 sites showing crossover below linear interpolation between 6 h and 12 h. (b) 14-day contiguous outages evaluated inside a 30-day window across 13 common target sites and 22 source sites (FluxBERT beats linear interpolation at 11 of 13 sites, 0.371 vs. 0.465). (c) Empirical outage evaluation (`realistic_0.1`, 1,500 joint gaps) comparing equal-site, equal-gap, and equal-point (outage-hour-weighted) NMAE.

![Fig. S2](figures/figS02_mechanisms_and_scaling.png)

**Fig. S2.** Mechanistic checks and capacity sensitivity. (a) 2×2 affine scale decomposition (`A–E`) across all 17 sites and 15 non-extreme sites showing why target mean and standard deviation must be calibrated jointly. (b) Error increase under in-season whole-day meteorological permutation across five gap durations, confirming active meteorological use. (c) Model capacity sensitivity across 6L (42.8M), 12L (85.4M), and 24L (302.9M) configurations showing overfitting without pretraining versus further improvement with pretraining (24L NMAE 0.344, *p* = 0.045 vs. 6L at 6.3× GPU compute).

![Fig. S3](figures/figS03_biophysics_peaks_uq.png)

**Fig. S3.** Biophysical response, peak attenuation, and uncertainty diagnostics. (a) Weighted NMAE and water-table contrast error across 120 warm-season `TA × WTD` cells. (b) Relative attenuation on held-out observations $\ge P_{90}$ across all competing methods (−42.8% to −62.9%; FluxBERT −45.1%). (c) Independent 10% calibration-split 90% simultaneous block conformal Winkler interval score and point coverage.
