# FluxBERT: When does cross-site pretraining improve gap-filling of wetland methane fluxes measured by eddy covariance?

**[Author Names Placeholder]**  
*[Author Affiliations Placeholder]*  
*\*Corresponding author: [email placeholder]*  
*Target Journal: Agricultural and Forest Meteorology (AFM)*  
*Manuscript Draft Status: Complete First Draft (All numbers verified against frozen `paper_results/` repository, 13 server runs + E00–E07 diagnostics)*

---

## Highlights

- Cross-site pretrained FluxBERT beats 24-site pooled Random Forest (p = 0.0056).
- Advantage over linear interpolation starts at 12 h and holds through 14-day gaps.
- MDS fails on 57.6% of 7-day gaps; FluxBERT ranks #1 across full 7-day coverage.
- Baseline FluxBERT without soil sensors beats all baselines given TS, WTD, and SWC.
- All 19 models attenuate >P90 ebullition peaks by 42–63%, defining physical limits.

*(Note: Each highlight is strictly ≤85 characters including spaces, conforming to Elsevier AFM guidelines.)*

---

## Abstract

Eddy covariance measurements of wetland methane fluxes ($F_{\text{CH}_4}$) suffer from frequent data gaps and multi-day contiguous outages. Standard gap-filling methods—including marginal distribution sampling (MDS) and single-site tabular machine learning (Random Forest, XGBoost, and neural networks)—either lose reliability over multi-day outages or process each half-hour independently without leveraging surrounding flux context or cross-site dynamics. Here we systematically test when cross-site masked sequence pretraining improves sub-daily wetland $F_{\text{CH}_4}$ gap-filling using FluxBERT, a bidirectional Pre-LN Transformer pretrained via contiguous-gap masked modeling on 24 independent unmanaged natural wetlands (87.8 site-years, located >50 km from all evaluation towers) and evaluated across the 17 benchmark wetlands of Irvin et al. (2021) (86.1 site-years) under strict chronological splits (60% fit, 15% selection, 10% calibration, 15% test) and verified zero data leakage. Across 18 competing methods—including official `REddyProc` MDS, linear interpolation, Irvin et al. baselines, anchor-augmented single-site trees, SAITS, cross-site pretrained BiLSTM, and equal-data-volume 24-site pooled Random Forest and XGBoost controls—FluxBERT-Pretrained (6L, 42.85M parameters; NMAE = 0.3610) significantly outperformed 24-site pooled anchor-augmented Random Forest (0.3994; 12/17 sites, $p = 0.0056$, Holm-adjusted $p = 0.039$) and XGBoost (0.3959; 11/17 sites, $p = 0.020$), demonstrating gains beyond extra training volume alone. Gap-length diagnostics localized the crossover over linear interpolation to 6–12 h, revealed MDS coverage collapse to 42.4% at 7-day gaps (where FluxBERT ranked first at 100% coverage, NMAE = 0.3784), and confirmed robust 14-day performance (0.3710, winning 13/13 sites against anchor-augmented XGBoost). With only 25% stratified local fit days, fine-tuned FluxBERT (0.3756) surpassed all 100%-data tree models, whereas contiguous new-tower cold-start tests showed that roughly 180 calendar days spanning active growing-season variability are required for reliable target-scale calibration. Adding rainfall-quality-controlled soil temperature, water table depth, and soil water content improved stable boreal peatlands (e.g., `FI-Si2` $R^2$ +0.248) but degraded all 11 nonlinear models on average due to sensor availability shifts and hydrological drift; remarkably, baseline FluxBERT without soil sensors outperformed every baseline provided full soil and hydrological inputs (0.4391–0.6533). FluxBERT ranked first among all full-coverage machine learning models in preserving water-table-stratified temperature response curves (NMAE = 0.1260), while all 19 models systematically attenuated extreme (>P90) peaks by 42–63%. Together, our results establish clear operational boundaries for wetland $F_{\text{CH}_4}$ gap-filling, supporting a hybrid workflow combining simple interpolation or MDS for ≤6 h gaps with cross-site pretrained sequence models for ≥12 h outages.

**Keywords:** Eddy covariance; Methane flux; Wetlands; Gap-filling; Cross-site pretraining; Transformer

---

## 1. Introduction

Wetlands represent the largest natural source of atmospheric methane ($\text{CH}_4$), yet quantifying their seasonal and interannual emissions remains highly uncertain (Knox et al., 2019; Delwiche et al., 2021). Eddy covariance (EC) towers provide quasi-continuous half-hourly measurements of ecosystem-scale methane exchange ($F_{\text{CH}_4}$), but sensor malfunctions, condensation, power outages, and nocturnal low-turbulence ($u_*$) filtering routinely remove 30–70% of records, frequently producing contiguous multi-day outages (Irvin et al., 2021; Zhu et al., 2023). Accurate and unbiased gap-filling is therefore indispensable for interpreting biophysical flux controls and diagnosing sub-daily emission dynamics.

Over the past two decades, eddy covariance gap-filling has evolved along three main methodological trajectories. First, marginal distribution sampling (MDS; Reichstein et al., 2005; Wutzler et al., 2018) became the community standard for carbon dioxide ($\text{CO}_2$) and energy fluxes by combining meteorological look-up tables with mean diurnal variation. However, systematic evaluations showed that MDS degrades over extended outages, creates systematic biases under uneven missingness (Moffat et al., 2007; Vekuri et al., 2023), and struggles with wetland $F_{\text{CH}_4}$ because methane production, oxidation, and ebullition respond nonlinearly to interacting thermal and hydrological controls (Dengel et al., 2013; Kim et al., 2020; Mahabbati et al., 2021; Lucas-Moffat et al., 2022). Second, single-site tabular machine learning models—particularly Random Forests (RF), gradient-boosted trees (XGBoost), and artificial neural networks (ANN)—were established as strong benchmarks for wetland $F_{\text{CH}_4}$ across FLUXNET-CH4 (Kim et al., 2020; Irvin et al., 2021; Zhu et al., 2023). Yet pointwise tabular models treat each half-hour independently ($X_t \mapsto \hat{y}_t$), discarding observed fluxes immediately flanking a gap (boundary anchors) and remaining vulnerable to temporal distribution shifts at short-record towers.

Third, recent studies have introduced deep sequence models, self-attention architectures, and transfer learning into micrometeorology and Earth system flux modeling (reviewed by Lucarini et al., 2024). General self-attention imputation frameworks such as SAITS (Du et al., 2023) capture multivariate temporal correlations via diagonally masked attention. In eddy covariance applications, Transformer-based models have been proposed for long-term $\text{CO}_2$ gap-filling (ARformer; Qi et al., 2024) and regional turbulent heat flux interpolation on the Tibetan Plateau (Transformer-CNN; Hou et al., 2025), while multi-site Long Short-Term Memory (LSTM) networks have been applied to grassland $\text{N}_2\text{O}$ emissions (Payrosangari et al., 2026). Even more closely related to bidirectional masked pretraining (Devlin et al., 2019), Yao et al. (2026) recently introduced BERTH (Bidirectional Encoder Representations from Transformers for Hydrology), demonstrating that BERT-style pretraining coupled with satellite remote sensing improves global water-cycle and latent-heat mapping across FLUXNET, AmeriFlux, and ICOS towers. Concurrently, Sun et al. (2025) released the X-MethaneWet benchmark to explore cross-scale process-to-observation transfer learning for wetland methane prediction.

Despite this rapid progress, a foundational scientific question for eddy covariance practitioners remains unanswered: **when does cross-site masked pretraining genuinely improve sub-daily (30-min) tower-level gap-filling of wetland $F_{\text{CH}_4}$, and when do simpler methods suffice?** Existing studies leave four critical gaps unresolved. First, satellite-driven hydrological foundation models such as BERTH target large-scale spatial upscaling of water and energy fluxes rather than half-hourly tower outage reconstruction conditioned on observed flanking fluxes, while site-specific Transformer gap-fillers (ARformer, Transformer-CNN) focus on $\text{CO}_2$ or heat fluxes without spatially isolated cross-site pretraining. Second, comparing a cross-site pretrained deep network solely against single-site pointwise trees confounds three distinct factors: (i) access to nearby flux anchors, (ii) additional cross-site training volume, and (iii) sequence architecture itself. Without equal-information anchor-augmented trees, equal-data-volume cross-site pooled trees, and an identically configured cross-site pretrained recurrent baseline (BiLSTM), architectural value cannot be credibly isolated. Third, standard fixed-length gap benchmarks rarely distinguish short outages where simple interpolation excels from multi-day outages where MDS fails to produce predictions, nor do they separate stratified multi-season data sparsity from realistic contiguous new-tower cold starts. Fourth, following recent calls for process-oriented flux reconstruction diagnostics (Tefera et al., 2026), wetland $F_{\text{CH}_4}$ gap-fillers must be audited not only by aggregate error, but also by upstream hydrological sensor quality, water-table-stratified thermal response fidelity, and extreme ebullition peak behavior.

To close these gaps, we present **FluxBERT**, a bidirectional Pre-LN masked time-series Transformer pretrained across 24 geographically isolated (>50 km) unmanaged natural wetlands and evaluated on all 17 FLUXNET-CH4 benchmark sites of Irvin et al. (2021) under strictly chronological, zero-leakage splits. Specifically, we address four research questions:
1. **Data volume versus sequence architecture**: Does cross-site pretrained FluxBERT outperform anchor-augmented Random Forest, XGBoost, and BiLSTM trained on the exact same 24-source plus target dataset?
2. **Gap-length and realistic outage boundaries**: At what exact outage duration does cross-site pretraining surpass linear interpolation and MDS, and what operational workflow emerges under empirical outage distributions?
3. **Transfer mechanisms and data efficiency**: How much of FluxBERT's transfer stems from affine scale calibration versus local fine-tuning, does it rely on day-to-day meteorology, and how does stratified local sparsity compare with contiguous new-tower cold starts?
4. **Hydrological drivers and biophysical fidelity**: How do rainfall-quality-controlled soil and hydrological variables (`TS`, `WTD`, `SWC`) affect all competing models under real sensor drift, can cross-site pretraining compensate when soil sensors are absent, and how faithfully do models preserve water-table-stratified temperature responses and >P90 peaks?

---

## 2. Materials and Methods

### 2.1 Site Selection and External Source–Target Isolation

We adopted an **independent external source-to-target transfer protocol** rather than 17-fold leave-one-site-out (LOSO) cross-validation for four methodological reasons: (1) it directly tests a single reusable cross-wetland pretrained model; (2) it eliminates severe spatial proximity leakage present inside the 17 benchmark towers (e.g., California Delta sites `US-Tw1`, `US-Tw4`, `US-Twt`, and `US-Myb` lie 0.6–10 km apart, and Finnish peatlands `FI-Sii` and `FI-Si2` are separated by 0.5 km); (3) all 17 target sites share an identical external source pool, enabling clean site-level and spatial-cluster inference; and (4) pretraining compute is reduced 17-fold.

All 17 target towers from Irvin et al. (2021) were retained verbatim from FLUXNET-CH4 (Delwiche et al., 2021), totaling **86.1 site-years**, 1,508,434 half-hourly rows, 560,093 valid $F_{\text{CH}_4}$ observations, and 312,681 fit-segment observations (Table 1). Two metadata nuances were explicitly preserved in automated audit logs (`metadata_warnings.csv`) and reported transparently throughout: (i) `US-Twt` and `JP-Mse` are managed rice paddies (`Rice`) rather than unmanaged natural wetlands; and (ii) `FI-Sii` and `FI-Si2` (Siikaneva peatlands at 61.8°N, Finland) carry an erroneous `MANGROVE` label in upstream FLUXNET-CH4 metadata and are classified here by their true boreal peatland types (`Fen` and `Bog`, respectively) following Irvin et al. (2021).

From the remaining FLUXNET-CH4 archive, 24 independent external source sites were selected using six deterministic exclusion criteria (logged in `site_exclusion_log.csv`): excluding (1) all 17 target sites, (2) any tower within **50 km** great-circle distance of a target site (minimum retained distance: **57.2 km**, `US-EDN` to `US-Myb`), (3) non-wetlands (upland, drained, lake), (4) managed rice paddies (`IT-Cas`, `KR-CRK`, `PH-RiF`), (5) non-CC-BY-4.0 sites (`RU-Vrk`, `SE-St1`), and (6) towers with <2,000 valid fit observations or insufficient validation gap support. The resulting 24 unmanaged natural wetlands span **87.8 site-years** (1,537,470 rows; 398,170 valid $F_{\text{CH}_4}$; 224,720 fit observations) across wet tundra (9), swamp (4), fen (3), marsh (3), salt marsh (3), bog (1: `DE-SfN`), and mangrove (1: `HK-MPM`), with pooled source fit mean $\mu_{\text{pool}} = 71.07$ and standard deviation $\sigma_{\text{pool}} = 216.27\text{ nmol CH}_4\text{ m}^{-2}\text{ s}^{-1}$. For the 30-day window (1,440-step) 14-day gap experiment (Exp 4), 22 source sites and 13 target sites satisfied segment-length and primary gap-support requirements ($\ge 5$ gaps per seed).

**Table 1.** Summary of the 17 target sites (grouped into 12 spatial clusters at a 50 km threshold) and the 24 external unmanaged natural wetland source pool.

| Target Site | Ecosystem Type | Lat / Lon (°) | Record (yr) | Valid $F_{\text{CH}_4}$ | Fit Valid | Fit $\mu$ / $\sigma$ ($\text{nmol m}^{-2}\text{ s}^{-1}$) | 50 km Cluster | 14d Support |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `US-Uaf` | Bog (permafrost) | 64.87 / −147.86 | 8.0 | 23,914 | 13,669 | 2.07 / 4.50 | Singleton | Yes |
| `US-Los` | Fen | 46.08 / −89.98 | 5.0 | 47,393 | 27,773 | 20.09 / 31.70 | Singleton | Yes |
| `SE-Deg` | Fen | 64.18 / 19.56 | 5.0 | 43,278 | 27,763 | 36.41 / 29.98 | Singleton | Yes |
| `FI-Sii` | Fen* (Siikaneva) | 61.83 / 24.19 | 6.0 | 46,743 | 22,249 | 40.95 / 50.05 | Finland (0.5 km) | Yes |
| `FI-Si2` | Bog* (Siikaneva) | 61.84 / 24.20 | 5.0 | 21,401 | 13,825 | 47.11 / 113.34 | Finland (0.5 km) | No |
| `CA-SCB` | Bog | 61.31 / −121.30 | 3.9 | 18,982 | 6,267 | 46.40 / 32.34 | Singleton | Yes |
| `NZ-Kop` | Bog (S. Hem.) | −37.39 / 175.55 | 4.0 | 20,629 | 13,145 | 49.86 / 27.86 | Singleton | No |
| `FI-Lom` | Fen | 68.00 / 24.21 | 5.0 | 31,458 | 18,347 | 50.74 / 50.48 | Singleton | Yes |
| `JP-BBY` | Bog | 43.32 / 141.81 | 4.0 | 11,336 | 6,752 | 54.08 / 37.12 | Singleton | Yes |
| `BR-Npw` | Swamp (tropical) | −16.50 / −56.41 | 3.1 | 21,858 | 11,696 | 83.87 / 109.92 | Singleton | Yes |
| `US-Twt` | Rice (managed) | 38.11 / −121.65 | 8.3 | 63,360 | 35,392 | 30.04 / 56.02 | California Delta | Yes |
| `US-Tw4` | Marsh | 38.10 / −121.64 | 6.0 | 52,355 | 27,972 | 70.04 / 58.67 | California Delta | Yes |
| `US-Myb` | Marsh | 38.05 / −121.77 | 9.0 | 88,120 | 48,682 | 172.33 / 135.85 | California Delta | Yes |
| `US-Tw1` | Marsh | 38.11 / −121.65 | 8.0 | 43,226 | 25,835 | 179.17 / 118.17 | California Delta | Yes |
| `US-WPT` | Marsh | 41.46 / −83.00 | 3.0 | 17,465 | 9,214 | 156.29 / 192.62 | Ohio (41.5 km) | Yes |
| `US-OWC` | Marsh (high flux) | 41.38 / −82.51 | 1.8 | 4,130 | 1,655 | 710.42 / 509.23 | Ohio (41.5 km) | No |
| `JP-Mse` | Rice (1-yr) | 36.05 / 140.03 | 1.0 | 4,445 | 2,445 | 45.94 / 39.98 | Singleton | No |
| **External Pool (24)** | 9 Tundra, 4 Swamp, 3 Fen, 3 Marsh, 3 Salt marsh, 1 Bog, 1 Mangrove | Min dist **57.2 km** | **87.8** | **398,170** | **224,720** | **71.07 / 216.27** | 0 overlap | 22 sites |

*\*`FI-Sii` and `FI-Si2` carry erroneous `MANGROVE` entries in raw FLUXNET-CH4 metadata; full 24-source inventory is provided in Supplementary Table S1.*

### 2.2 Physical Quality Control of Soil and Hydrological Predictors

Before cross-site modeling with soil temperature (`TS`), water table depth (`WTD`), and soil water content (`SWC`), we conducted an automated physical consistency audit across all 45 candidate towers (`configs/afm/feature_map_verified.csv`). Although per-site z-score standardization removes unit scaling differences, it cannot correct **sign inversions** or **seasonal phase inversions**, which inject contradictory gradients during cross-site pretraining. Using non-freezing ($T_a > 2\,^\circ\text{C}$) 24–72 h heavy-rainfall responses (requiring $\Delta\text{WTD}_{\text{rain}} > 0$ under FLUXNET-CH4's "+above surface" convention and positive $\text{WTD}$–$\text{SWC}$ correlation) alongside air–soil temperature phase checks, we detected and corrected four upstream data anomalies:
- **Inverted `WTD` signs** at `FI-Sii` (24 h rainfall $r = -0.680$, summer $\text{corr}(\text{WTD},\text{SWC}) = -0.917$), `FI-Si2` (24 h rainfall $r = -0.369$), and external source `DE-Hte` (72 h rainfall $r = -0.327$), corrected via `multiplier = -1`;
- **Six-month seasonal phase inversion in `TS_1..3`** at Arctic tundra source `US-Atq` (January–March `TS` $+6.0\,^\circ\text{C}$ at $T_a = -25\,^\circ\text{C}$; July–September `TS` $-11.5\,^\circ\text{C}$ at $T_a = +8.9\,^\circ\text{C}$; $r = -0.316$), excluded from the verified mapping.

All remaining active channels (37 `TS` in $^\circ\text{C}$, 23 `WTD` in m positive upward, 14 `SWC` in 0–100%) passed physical verification.

### 2.3 Chronological Splits, Features, and Zero-Leakage Verification

Every site time series of length $N$ (strictly verified 30-min spacing; `-9999` mapped to `NaN`) was partitioned chronologically into four disjoint contiguous segments: **fit** $[0, \lfloor 0.60N \rfloor)$, **selection** $[\lfloor 0.60N \rfloor, \lfloor 0.75N \rfloor)$ for early stopping and hyperparameter tuning, **calibration** $[\lfloor 0.75N \rfloor, \lfloor 0.85N \rfloor)$ for independent conformal uncertainty estimation, and **test** $[\lfloor 0.85N \rfloor, N)$ held strictly untouched throughout training, standardization, model selection, and calibration. Three fixed random seeds (`101, 202, 303`) governed sampling and initialization.

We evaluated two frozen predictor groups:
- **Group 1 (`baseline`)**: four meteorological drivers (`TA_F`, `SW_IN_F`, `WS_F`, `PA_F`, matching Irvin et al.'s baseline without `VPD_F`), four binary availability flags, and four stationary cyclical encodings ($\sin/\cos$ of annual and diurnal phase, eliminating timestamp or linear-trend leakage), yielding $D_x = 12$ static features.
- **Group 2 (`baseline_soil_hydro`)**: Group 1 plus quality-controlled `TS`, `WTD`, and `SWC` with availability flags ($D_x = 18$).

All driver normalizations used fit-only statistics $(\mu_{s,j}, \sigma_{s,j})$, replacing missing entries with zero alongside their indicator $v_{t,j} = 0$. For sequence models operating on windows of length $T$ ($T = 384$ steps = 8 d in main experiments; $T = 1,440$ steps = 30 d in Exp 4), each step $i \in \{0,\dots,T-1\}$ also received 12-dimensional relative center-offset sinusoidal encodings $\mathbf{e}_{\text{rel}}(i)$ with geometric frequencies $\omega_k = \exp(-k\ln(10000)/6)$ ($k = 0,\dots,5$) and 2 masked flux channels: visibility mask $m_i = \mathbb{I}(y_i\text{ finite} \land i \notin \mathcal{Q}_{\text{masked}})$ and standardized visible flux $\tilde{y}^{\text{vis}}_i = (y_i - \mu_y)/\sigma_y$ if $m_i=1$ else $0$, giving $D_{\text{in}} = 26$ (Group 1) or $32$ (Group 2).

To prove zero indirect leakage, we executed a hidden-label permutation audit (**E00**) on three sentinel sites (`JP-Mse`, `US-Uaf`, `US-OWC`), shuffling and adding $+12345.0$ to ground-truth $F_{\text{CH}_4}$ inside masked test spans and re-running `linear`, `xgb_anchor`, `bert_pretrained`, and `bert_zeroshot_cal`. All 12 checks yielded `0.0` maximum input and prediction differences (12/12 PASS).

### 2.4 Artificial Gap Protocols and Anchor Information Control

Two complementary masking protocols were evaluated on the frozen test segment:
1. **Fixed-length stress tests (`fixed`)**: contiguous gaps of $g \in \{1, 12, 48, 144, 336\}$ steps (0.5 h, 6 h, 1 d, 3 d, 7 d), extended to 14 d (672 steps) in Exp 4 and supplemented with 12 h (24 steps) and 18 h (36 steps) in diagnostic E06 to pinpoint the short-to-medium crossover. Gaps were centered in the context window with non-overlapping placement requiring $\ge 25\%$ valid ground truth inside the masked span (up to 32 gaps per length and seed).
2. **Realistic empirical outages (`realistic_0.1`, `realistic_0.3`; E06)**: gap lengths were sampled from each site's empirical natural missingness distribution in the fit segment and jointly masked on top of existing test gaps until 10% or 30% of observed test points were hidden.

To eliminate information asymmetry between sequence models and tabular trees, we engineered **6-dimensional visible anchor features** extracted strictly from the unmasked context $m$: nearest left and right visible standardized fluxes ($\tilde{y}_{L(i)}, \tilde{y}_{R(i)}$), normalized left and right distances ($(i-L(i))/T$, $(R(i)-i)/T$), and left/right availability flags. Anchor-augmented trees were trained on 1,500 simulated contiguous-gap windows per target site (and 2,400 site-balanced windows across the 24 sources in cross-site pooled/zero-shot variants).

### 2.5 FluxBERT Architecture, Training, and 18 Benchmark Models

**FluxBERT** maps input windows $\mathbf{Z} \in \mathbb{R}^{T \times D_{\text{in}}}$ through a linear projection with LayerNorm into $L$ bidirectional Pre-LN Transformer encoder layers (`norm_first=True`, GELU activations; Xiong et al., 2020) without causal masking, allowing every masked step to attend jointly to past and future meteorological trajectories and boundary flux anchors, followed by a two-layer GELU prediction head returning standardized predictions inverted back to physical units via $\hat{y}_i = \hat{y}_{\text{norm},i}\sigma_y + \mu_y$. Our primary model is **FluxBERT-6L** ($L=6, d=768, h=12, d_{\text{ff}}=3072$, 42.85M parameters); scaling sensitivity additionally tested **FluxBERT-12L** (85.37M) and **FluxBERT-24L** ($L=24, d=1024, h=16, d_{\text{ff}}=4096$, 302.87M). Models were trained with Masked MSE computed strictly over masked ground-truth steps using fused AdamW (weight decay 0.01, gradient clipping 1.0), warmup-cosine decay to 5% peak learning rate ($3\times 10^{-4}$ for 6L, $1.5\times 10^{-4}$ for 12L, $10^{-4}$ for 24L), effective batch size 64, RTX 3090 `bfloat16` AMP, and validation early stopping (`min_steps=1000`, patience 10 evaluations at 100-step intervals, max 8,000 source / 4,000 target steps). During source pretraining, batches sampled uniformly across the 24 source sites to prevent long-record towers from dominating. Three deployment regimes were tested: strict zero-shot (`bert_zeroshot`, using source pooled $\mu_{\text{pool}}, \sigma_{\text{pool}}$), frozen target-scale calibration (`bert_zeroshot_cal`, zero gradient updates, substituting target fit $\mu_s, \sigma_s$), and full local fine-tuning (`bert_pretrained`, resetting optimizer state).

We benchmarked **18 competing methods** under identical splits and masked scenes:
- **Community standards**: `linear` (boundary flux interpolation) and official `REddyProc` `mds` (Wutzler et al., 2018; restricted strictly to each scene's visible window without ground-truth padding, logging unfilled scenes honestly as coverage loss).
- **Single-site pointwise ML (Irvin et al., 2021)**: `rf` (500 trees, tuned `min_samples_leaf` and `max_features`), `xgb` (12-trial search), and `mlp` (9-trial ANN).
- **Single-site anchor-augmented ML**: `rf_anchor` and `xgb_anchor`.
- **Equal-data-volume 24-source trees**: `rf_anchor_zeroshot_cal` and `xgb_anchor_zeroshot_cal` (trained solely on 24 sources + target scale calibration, mirroring `bert_zeroshot_cal`), plus `rf_anchor_pooled` and `xgb_anchor_pooled` (jointly trained on 24 sources + target fit while tuning target sample weight ratio $\in \{0.5, 1, 2, 4\}$ on selection NMAE, mirroring `bert_pretrained`).
- **Deep sequence baselines**: single-site `saits` (PyPOTS; Du et al., 2023), single-site `bert_scratch`, and an identically configured **4-layer bidirectional LSTM** (`bilstm_scratch`, `bilstm_zeroshot_cal`, `bilstm_pretrained`; $d=768$, 14.50M parameters, sharing FluxBERT's exact input channels, relative encodings, training loop, and early stopping).

### 2.6 Diagnostics, Uncertainty Quantification, and Statistical Inference

Primary point accuracy was evaluated via **normalized MAE** ($\text{NMAE} = \text{MAE}/\sigma_{s,\text{fit}}$, sharing a fixed site denominator across models and data fractions), alongside MAE, RMSE, signed Bias, and true pooled coefficient of determination $R^2_{\text{pooled}} = 1 - \text{SSE}/\text{SST}$. Complete-truth gap emission integrals were converted via $M = \sum F_i \times 1800 \times 16.04 \times 10^{-9}\text{ g CH}_4\text{ m}^{-2}$.

Six zero-retraining diagnostics (**E02–E07**) probed mechanisms and physical limits:
- **E02 (Biophysical fidelity & peaks)**: weighted error across 120 supported `(high/low WTD × 5 TA quintiles)` cells (16 sites, 48 high/low WTD pairs), relative peak attenuation on observations exceeding each site's fit 90th percentile (>P90; 28,912 points), and central-third gap NMAE at 7 d and 14 d.
- **E03 (2×2 scale decomposition)**: independently swapping source vs. target $(\mu, \sigma)$ in frozen source weights (`A`–`D`) versus fine-tuning (`E`).
- **E04 (In-season meteorological permutation)**: shuffling whole 48-step calendar days of meteorology within each season (DJF/MAM/JJA/SON) while preserving diurnal cycles and all visible flux anchors.
- **E05 (Contiguous new-tower cold start)**: restricting local statistics and `rf_anchor` training to the first $K \in \{7, 30, 90, 180\}$ raw calendar days without skipping winter missingness, contrasting with Exp 3's stratified observed-day subsampling (`10%, 25%, 50%`).
- **E06 (Crossover & realistic outages)**: adding 12 h/18 h evaluations and three weighting schemes (equal-site, equal-gap, equal-point) on `realistic_0.1`/`realistic_0.3`.
- **E07 (Robust statistical inference)**: 10,000-resample site-level ($n=17$) and 50 km spatial-cluster ($n=12$) bootstrap 95% CIs, two-sided Wilcoxon signed-rank tests with Holm family-wise correction, and leave-one-site-out (LOO) worst-case $p$-values.

Simultaneous 90% and 95% prediction intervals were calibrated independently on the 10% calibration segment using block-maximum conformal quantiles $q_{1-\alpha}$ (Lei et al., 2018) and scored by point coverage, simultaneous block coverage, interval width, and Winkler interval score.

---

## 3. Results

### 3.1 Convergence Audit and Overall 18-Model Benchmark (Group 1)

Across all nine deep learning runs (936 total training trajectories), **0 / 936 (0.0%)** reached their best validation score at the final step (`932 / 936 = 99.6%` early stopped cleanly), `unsupported_splits = 0`, and all E00 leakage checks passed (`0.0` diff, Fig. 10b).

Table 2 and Fig. 2 summarize Group 1 performance across all 18 competing models. Feeding the 24 external source wetlands to anchor-augmented tree models substantially lowered their errors (`rf_anchor`: 0.5067 → `rf_anchor_pooled`: 0.3994; `xgb_anchor`: 0.5346 → `xgb_anchor_pooled`: 0.3959). Crucially, however, with identical 24-source + target data and visible boundary anchors, **FluxBERT-Pretrained (6L; NMAE = 0.3610, median = 0.3161, $R^2 = 0.3554$)** still significantly outperformed both **`rf_anchor_pooled`** ($\Delta = -0.0383$, 12/17 sites, 95% CI $[-0.0752, -0.0121]$, $p = 0.0056$, $p_{\text{Holm}} = 0.039$, LOO max $p = 0.011$) and **`xgb_anchor_pooled`** ($\Delta = -0.0349$, 11/17 sites, 95% CI $[-0.0693, -0.0104]$, $p = 0.020$, LOO max $p = 0.039$). Under frozen zero-shot transfer with target-scale calibration, `bert_zeroshot_cal` (0.3672) defeated `rf_anchor_zeroshot_cal` (0.4660) and `xgb_anchor_zeroshot_cal` (0.4676) on **17/17 sites** ($p = 1.5\times 10^{-5}$, cluster $p = 0.00049$). Single-site `bert_scratch` (0.4347), `saits` (0.5114), and Irvin et al. pointwise baselines (`xgb` 0.6148, `rf` 0.6195, `mlp` 0.6384) trailed far behind ($p \le 0.00021$, 14–17/17 wins).

Cross-site pretraining also dramatically improved BiLSTM (`bilstm_scratch` 0.5094 → `bilstm_pretrained` 0.3535, 15/17 sites, $p = 0.00015$), confirming that cross-wetland sequence pretraining generalizes across neural architectures. Aggregate 17-site differences between 6L FluxBERT and 4L BiLSTM were statistically indistinguishable ($p = 0.64$, median $\Delta = -0.0012$, FluxBERT winning 9/17 sites), whereas scaling FluxBERT to 24L-1024 reduced 17-site NMAE further to **0.3442** ($R^2 = 0.3949$). Excluding the high-drift 1-year rice site `JP-Mse` preserved all rankings and significance conclusions (16-site NMAE: `bert_pretrained` 0.3638, $R^2 = 0.4040$, vs. `rf_anchor_pooled` 0.3870 and `xgb_anchor_pooled` 0.3842).

**Table 2.** Overall Group 1 (Baseline meteorology, 18 models) and Group 2 (`+TS/WTD/SWC`, 12 models) benchmark across all 17 target sites (16-site excl. `JP-Mse` in parentheses), 7-day coverage, and E07 10,000-bootstrap paired tests relative to `FluxBERT-Pretrained (6L)`.

| Model | Category | G1 NMAE (17 / 16 sites) | G1 $R^2$ (Mean / Med) | G1 7d Cov. | G1 $\Delta$ vs. FB-6L ($p_{\text{site}}$, Wins) | G2 Soil NMAE (17 / 16) | G2 − G1 $\Delta$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `mds` (`REddyProc`)* | Standard | 0.3254 / 0.3350 | 0.432 / 0.498 | **42.4%** | +0.0357 (0.020, 4/17)* | — | — |
| `bilstm_pretrained` (4L) | Cross-site RNN | 0.3535 / 0.3609 | 0.361 / 0.410 | 100% | +0.0075 (0.644, 9/17) | — | — |
| **`bert_pretrained` (6L)** | **Cross-site Transformer** | **0.3610 / 0.3638** | **0.355 / 0.403** | **100% (#1)** | **Reference** | **0.3762 / 0.3765** | **+0.0152** |
| `bert_zeroshot_cal` | Frozen Transformer | 0.3672 / 0.3710 | 0.303 / 0.400 | 100% | −0.0062 (0.678, 9/17) | 0.4291 / 0.4284 | +0.0619 |
| `bilstm_zeroshot_cal` | Frozen RNN | 0.3855 / 0.3844 | 0.252 / 0.385 | 100% | −0.0244 (0.098, 10/17) | — | — |
| `linear` | Interpolation | 0.3882 / 0.3974 | 0.007 / 0.382 | 100% | −0.0272 (0.284, 9/17) | 0.3882 / 0.3974 | 0.0000 |
| `xgb_anchor_pooled` | 24-site Pooled XGB | 0.3959 / 0.3842 | 0.167 / 0.366 | 100% | **−0.0349 (0.020, 11/17)** | 0.4449 / 0.4328 | +0.0489 |
| `rf_anchor_pooled` | 24-site Pooled RF | 0.3994 / 0.3870 | 0.158 / 0.354 | 100% | **−0.0383 (0.0056, 12/17)** | 0.4391 / 0.4262 | +0.0397 |
| `bert_scratch` (6L) | Single-site Transf. | 0.4347 / 0.3928 | −0.170 / 0.284 | 100% | **−0.0736 (0.00015, 15/17)** | 0.4759 / 0.4656 | +0.0412 |
| `rf_anchor_zeroshot_cal` | 24-site ZS RF | 0.4660 / 0.4531 | −0.239 / 0.300 | 100% | **−0.1049 (0.00002, 17/17)** | 0.5290 / 0.5234 | +0.0631 |
| `xgb_anchor_zeroshot_cal` | 24-site ZS XGB | 0.4676 / 0.4571 | −0.250 / 0.283 | 100% | **−0.1066 (0.00002, 17/17)** | — | — |
| `rf_anchor` (500 trees) | Single-site RF+Anc | 0.5067 / 0.4178 | −1.296 / 0.229 | 100% | **−0.1457 (0.00002, 17/17)** | 0.5681 / 0.4852 | +0.0614 |
| `bilstm_scratch` (4L) | Single-site BiLSTM | 0.5094 / 0.4341 | −1.264 / 0.262 | 100% | **−0.1484 (0.00005, 16/17)** | — | — |
| `saits` (PyPOTS) | Single-site Imputer | 0.5114 / 0.5238 | −0.106 / −0.012 | 100% | **−0.1504 (0.00021, 14/17)** | — | — |
| `xgb_anchor` | Single-site XGB+Anc | 0.5346 / 0.4150 | −2.176 / 0.262 | 100% | **−0.1736 (0.00003, 16/17)** | 0.5980 / 0.4997 | +0.0634 |
| `xgb` / `rf` / `mlp` | Irvin Single-site | 0.615–0.638 | −2.06 to −2.54 | 100% | **−0.254 to −0.277 (≤5e-5)** | 0.648–0.653 | +0.029–0.039 |
| `bert_zeroshot` | Strict Source Scale | 0.6382 / 0.6515 | −0.955 / 0.154 | 100% | **−0.2772 (0.00002, 17/17)** | 1.0666 / 1.0929 | +0.4284 |

*\*`mds` aggregate score suffers severe survivor bias because 57.6% of 7-day scenes (568/986) are left unfilled; on matched common scenes, FluxBERT beats MDS at both 3 d and 7 d (Section 3.2).*

### 3.2 Gap-Length Crossover, MDS Coverage Collapse, and Realistic Outages

Stratifying accuracy by contiguous gap length exposed sharp operational boundaries (Fig. 3, Fig. 6):
- **Exact 6–12 h crossover over linear interpolation**: Linear interpolation led at 0.5 h (0.2759) and 6 h (0.3350), but by **12 h** (24 steps, E06) both `bilstm_pretrained` (0.3460) and `bert_pretrained` (0.3503) decisively overtook `linear` (0.3802), widening sharply at 18 h (0.3608 vs. 0.4173), 1 d (0.3657 vs. 0.4408), 3 d (0.3603 vs. 0.4548), and 7 d (0.3784 vs. 0.4619).
- **MDS coverage collapse and matched-scene reversal**: Although MDS achieved strong scores on 0.5 h–1 d gaps (0.3091–0.3446, 98.5–99.8% coverage), its coverage fell to 92.9% at 3 d and collapsed to **42.4% (418/986 scenes; 0/51 site-seed splits meeting primary support)** at 7 d. Crucially, even when restricted strictly to the subset of scenes MDS successfully filled, **FluxBERT-Pretrained beat MDS at 3 d (0.3614 vs. 0.3638) and 7 d (0.3586 vs. 0.3625)**, while ranking **#1 of all 18 models on 100% of 7-day scenes (0.3784)** and **#1 in the 7-day central third (0.3882**, furthest from boundary anchors; Fig. 6b).
- **FluxBERT vs. BiLSTM complementarity**: `bilstm_pretrained` held a slight edge over 0.5 h–1 d gaps via local recurrent smoothing (e.g., 0.5 h: 0.3230 vs. 0.3545), whereas **FluxBERT overtook BiLSTM at 3 d (0.3603 vs. 0.3684), 7 d (0.3784 vs. 0.3940), 7 d central third (0.3882 vs. 0.4047), and frozen zero-shot transfer (0.3672 vs. 0.3855)** because global self-attention bridges multi-day gaps in a single hop.
- **14-day extreme outages (Exp 4, 30-day context, 13 common sites)**: FluxBERT degraded by only **+6.9%** from 0.5 h (0.3471) to 14 d (0.3710; central-third 0.3657), whereas `linear` collapsed by **+78.8%** (0.2602 → 0.4652). At 14 d, FluxBERT won **13/13 sites** over `xgb_anchor` ($p = 0.00024$), **11/13** over `linear` ($p = 0.00244$), and **10/13** over `bert_scratch` ($p = 0.0171$).
- **Realistic empirical outages (E06, `realistic_0.1`, 1,500 gaps; Fig. 9a)**: Because >75% of natural EC gaps last 0.5–3 h, `linear` ranked lowest under equal-site (0.3031) and equal-gap (0.3028) averaging. Under **equal-point weighting**—which properly weights multi-day outages by missing hours—both **`bilstm_pretrained` (0.3066)** and **`bert_pretrained` (0.3248, lowest signed bias +0.60 $\text{nmol m}^{-2}\text{ s}^{-1}$)** outperformed `linear` (0.3320) and pooled trees (0.353–0.359).

### 3.3 Transfer Mechanisms, Few-Shot Efficiency, and Contiguous Cold Start

The E03 2×2 scale decomposition on frozen source weights (Fig. 4a) yielded 17-site NMAE of **0.6417** (`A`: source $\mu$, source $\sigma$), **0.6572** (`B`: target $\mu$, source $\sigma$), **1.2806** (`C`: source $\mu$, target $\sigma$), **0.3712** (`D`: joint target $\mu$ and $\sigma$), and **0.3581** (`E`: full fine-tuning), exposing a massive negative interaction (**−0.9249** across 17 sites; **−0.1379** excluding extreme-magnitude `US-Uaf` and `US-OWC`). Changing only $\sigma$ without recentering $\mu$ pushed standardized inputs at low-flux `US-Uaf` ($\mu=2.07, \sigma=4.50$) to $-15.3\sigma$, causing single-site explosion (NMAE = 14.55). Joint affine calibration of just two scalars $(\mu_s, \sigma_s)$ closed **97.7%** of the strict zero-shot gap, with fine-tuning contributing an additional −0.0131.

In-season whole-day meteorological permutation (E04; Fig. 4b) degraded `bert_pretrained` by **+0.035 to +0.053** across all five gap lengths (mean **+0.0419**, exceeding `xgb_anchor`'s **+0.0295**), proving genuine utilization of day-to-day weather variability rather than mere boundary smoothing or seasonal climatology.

Data-efficiency experiments uncovered an essential distinction between **multi-season sparsity (Exp 3)** and **contiguous new-tower cold starts (E05)** (Fig. 5):
- Under **stratified observed-day subsampling (Exp 3)**, pretraining reduced NMAE relative to `bert_scratch` by **−24.0%** at 10% fit data (0.5372 → **0.4084**, 16/17 sites, $p = 0.00002$), **−22.5%** at 25% (0.4845 → **0.3756**, 15/17, $p = 0.0008$), **−22.9%** at 50% (0.4637 → **0.3576**, 17/17, $p = 0.00002$), and **−16.9%** at 100% ($p = 0.00015$). With only **25% local data**, FluxBERT outperformed every 100%-data tree model including 24-site pooled RF/XGB (0.3994/0.3959); at 50%, it matched 100% fine-tuning ($p = 0.68$).
- Under **raw contiguous calendar-day cold starts (E05)** from each tower's start date without skipping winter dormancy, 76.5%, 70.6%, and 52.9% of towers lacked valid fluxes during the first 7, 30, and 90 days, forcing fallback to source statistics (`bert_zeroshot_cal` NMAE = 0.662, 0.663, 0.622, still beating same-window `rf_anchor` which could only train at 0, 5, and 8 sites with NMAE 0.680–0.709). Once contiguous observations reached **180 days** spanning active growing-season variability, fallback dropped to 17.6% and frozen FluxBERT improved sharply to **0.4671** (vs. `rf_anchor` 0.6438).

### 3.4 Soil and Hydrological Drivers (Group 2) and Cross-Site Compensation

Adding quality-controlled `TS`, `WTD`, and `SWC` (Group 2; Table 2, Fig. 7) produced sharply divergent site-level responses. On boreal peatlands with continuous, physically consistent sensors, hydrological inputs yielded substantial gains—led by the two Finnish towers whose `WTD` sign inversions were corrected in Section 2.2: **`FI-Si2`** (0.2515 → 0.2220, $R^2$ +0.248), **`FI-Sii`** (0.2642 → 0.2388, $R^2$ +0.082), `CA-SCB` (−0.0132), `US-Twt` (−0.0085), and `SE-Deg` (−0.0045), lifting FluxBERT's 17-site median $R^2$ from 0.4030 to **0.4719**.

However, across all 17 sites, **every single one of the 11 nonlinear models degraded on average in Group 2** due to severe `fit→test` sensor availability discontinuities and multi-year hydrological drift documented in `feature_availability.csv`: e.g., `JP-Mse` (+0.0556; `WTD` 51.4% available in fit vs. **0.0%** in test), `US-Myb` (+0.1274; `TS` 51.3% → 94.6% amid 9-year marsh restoration water-level drift), `US-OWC` (+0.0310; `TS` 9.5% → 70.5%), and source-pool sparsity (only 9/24 sources record `WTD` or `SWC`). Crucially, **FluxBERT-Pretrained exhibited the smallest degradation (+0.0152 → 0.3762)**—less than one-third that of pooled trees (+0.040–0.049) or single-site anchor trees (+0.061–0.063)—widening its lead in Group 2 to **15/17** over `rf_anchor_pooled` (0.4391, $p = 0.00015$) and **16/17** over `xgb_anchor_pooled` (0.4449, $p = 0.00015$). Most notably, **Group 1 FluxBERT-Pretrained using only four meteorological variables (0.3610) outperformed every competing baseline supplied with full `TS`, `WTD`, and `SWC` inputs (0.4391–0.6533)**, demonstrating strong cross-site compensation when reliable soil/hydrological sensors are unavailable.

### 3.5 Biophysical Fidelity, Peak Attenuation, Scaling, and Conformal Intervals

Across 120 supported `(high/low WTD × 5 TA)` cells (16 sites, 48 high/low WTD pairs; E02, Fig. 8a), **`bert_pretrained` (weighted NMAE = 0.1260; 30-day window = 0.1177; WTD contrast absolute error = 6.32 $\text{nmol m}^{-2}\text{ s}^{-1}$)** and **`bert_zeroshot_cal` (0.1262)** ranked **#1 and #2 among all full-coverage machine learning and deep learning models**, outperforming `bilstm_pretrained` (0.1620, contrast error 9.76), `bert_scratch` (0.1761), pooled trees (0.1846–0.1877), and single-site RF/XGB (0.365–0.367). Conversely, extreme flux evaluation (>P90, 28,912 points; Fig. 8b) revealed a universal physical bottleneck: **all 19 models attenuated high-emission peaks by −42% to −63%** (`bert_pretrained` −46.7%, `mds` −48.0%, `linear` −48.3%, `rf` −48.0%, `saits` −62.9%).

In scaling ablations (Fig. 9b), enlarging unpretrained `bert_scratch` monotonically worsened overfitting (6L 0.4347 → 12L 0.4349 → 24L 0.4431, $R^2$ −0.273). With cross-site pretraining, doubling depth alone (`12L`, 0.3613) brought no gain ($p = 0.58$), whereas jointly scaling depth and width (`24L-1024`, 302.87M) significantly improved accuracy to **0.3442** ($R^2 = 0.3949$; 12/17 wins vs. 6L, $p = 0.045$) at 6.3× GPU cost (68.2 vs. 10.9 GPU-h). On the independent 10% calibration segment (Fig. 10a), cross-site pooled/pretrained models achieved the lowest 90% Winkler interval scores (`rf_anchor_pooled` 471.4, `xgb_anchor_pooled` 473.9, `bilstm_pretrained` 480.7, `bert_pretrained` 485.8 with 94.2% point coverage and 84.5% simultaneous block coverage) versus single-site trees (523.5–535.5) and `mlp` (561.7).

---

## 4. Discussion

### 4.1 Disentangling Architecture, Pretraining, and Prior Transformer Flux Literature

A central criticism of deep learning papers in micrometeorology is that pretrained neural networks are often compared only against single-site tabular models, conflating extra data volume and boundary-anchor visibility with architectural merit. By constructing equal-information 6-dimensional anchor trees (`rf_anchor`, `xgb_anchor`), equal-data-volume 24-site pooled trees (`rf_anchor_pooled`, `xgb_anchor_pooled`), and an identically structured cross-site pretrained BiLSTM, our results cleanly partition each effect: (1) adding boundary anchors cuts single-site tree NMAE by ~0.08–0.11; (2) pooling 24 external sources cuts anchor-tree NMAE by a further ~0.11–0.14; and (3) replacing pooled trees with bidirectional masked sequence pretraining (`FluxBERT`) delivers an additional statistically significant reduction of −0.035 to −0.038 ($p \le 0.020$, Holm-significant vs. pooled RF), which widens to −0.105 (17/17 wins) under frozen zero-shot transfer and −0.063 to −0.069 under noisy Group 2 hydrological inputs.

This positions our work distinctly relative to emerging Earth-system Transformer studies. Whereas Yao et al. (2026) demonstrated that BERT-style pretraining (`BERTH`) excels at satellite-driven global water-cycle and latent-heat upscaling, and Qi et al. (2024) and Hou et al. (2025) applied site-specific Transformers to $\text{CO}_2$ and regional heat fluxes, our study establishes the specific conditions under which cross-site masked pretraining improves sub-daily tower-level $F_{\text{CH}_4}$ outage reconstruction—and directly benchmarks against both `SAITS` (Du et al., 2023) and multi-site recurrent architectures (`BiLSTM`; cf. Payrosangari et al., 2026). Notably, the complementarity between BiLSTM (slightly stronger at 0.5–18 h via local recurrent persistence) and FluxBERT (stronger at 3–7 d, central-third gap cores, zero-shot transfer, and water-table-stratified biophysical fidelity) reflects their inductive biases: multi-head self-attention connects distant left/right anchors and multi-day diurnal cycles in one step without recurrent decay.

### 4.2 Operational Hybrid Workflow: When Simple Methods Suffice vs. When FluxBERT Excels

Rather than advocating universal replacement of established tools, our gap-length and realistic-outage results define an evidence-based operational protocol for FLUXNET-CH4 processing:
- **Short gaps ($\le 6\text{ h}$)**: Linear interpolation and `REddyProc` MDS remain simple, fast, nearly unbiased, and highly accurate due to strong half-hourly persistence.
- **Medium-to-long contiguous outages ($\ge 12\text{ h}$ to 14 d)**: Linear interpolation loses diurnal and synoptic structure (+79% error inflation), while MDS loses coverage (57.6% unfilled at 7 d). Switching to `FluxBERT-Pretrained` maintains flat accuracy (+6.9% from 0.5 h to 14 d), 100% coverage, #1 central-third accuracy, and the lowest signed bias (+0.60 $\text{nmol m}^{-2}\text{ s}^{-1}$) under realistic outages.
- **Data-limited towers**: At sites with sparse multi-season records (10–50% observed days), fine-tuning FluxBERT cuts error by 22.5–24.0% over training from scratch. At newly installed towers, however, practitioners should not expect reliable local-scale calibration during the first 30–90 winter/dormant days; roughly **180 contiguous calendar days** spanning active growing-season variability are needed before frozen calibrated transfer stabilizes.

### 4.3 Ecological Attribution, Sensor Drift, and Hydrological Compensation

Pretraining benefited 15 of 17 sites, with the largest gains at short, high-drift towers (`JP-Mse` −71%, `FI-Sii` −26%, `CA-SCB` −16%). Ecosystem composition of the 24 external sources helps explain fine-tuning sensitivity: fen sites (3 similar temperate/boreal sources) achieved excellent frozen zero-shot accuracy (0.2957), whereas the tropical seasonally flooded swamp (`BR-Npw`, zero-shot 0.2279 → fine-tuned 0.1384) and managed rice paddies (`US-Twt`, 0.5028 → 0.4393; zero rice sources) required local fine-tuning to adapt to distinct inundation and drainage regimes. Permafrost bog `US-Uaf` ($\sigma = 4.50\text{ nmol m}^{-2}\text{ s}^{-1}$) plateaued near 0.72–0.74 across all models due to low signal-to-noise ratio.

Our Group 2 findings carry a critical lesson for multi-site flux modeling (Zhu et al., 2023): soil temperature and water table depth genuinely improve gap-filling when sensors are continuous and physically verified—as shown by `FI-Si2` ($R^2$ +0.248) and `FI-Sii` ($R^2$ +0.082) immediately after correcting upstream FLUXNET-CH4 `WTD` sign inversions—yet real-world `fit→test` sensor outages (`JP-Mse` 51% → 0%) and multi-year hydrological drift (`US-Myb`) penalize all nonlinear models under chronological extrapolation. Because FluxBERT retained the highest resilience to sensor shifts (+0.015 vs. +0.040–0.063 for trees) and outperformed all Group 2 baselines using only four basic meteorological variables, cross-site temporal pretraining offers a practical safeguard for wetlands lacking stable subsurface instrumentation.

### 4.4 Honest Boundaries and Limitations

Four limitations must be emphasized. First, our protocol evaluates artificial gaps inside chronologically held-out segments rather than unobserved annual carbon budgets; complete-truth emission integrals are reported separately from partial-truth spans, and we make no claim regarding annual net methane budget accuracy. Second, consistent with conditional-mean regression under half-hourly meteorological forcing, **all 19 models attenuated >P90 peaks by 42–63%**, reflecting stochastic pressure-triggered ebullition pulses that cannot be deterministically reconstructed from standard micrometeorological drivers alone. Third, our evaluation extends to 14-day contiguous outages (30-day context window); multi-month winter shutdowns remain outside scope. Fourth, empirical simultaneous block conformal coverage (~84.5% at nominal 90%) fell modestly below nominal targets because ecological time series violate exchangeability under temporal autocorrelation and seasonal drift.

---

## 5. Conclusions

By evaluating FluxBERT against 18 competing models—including `REddyProc` MDS, anchor-augmented and 24-site pooled Random Forest/XGBoost controls, SAITS, and cross-site pretrained BiLSTM—across 17 benchmark wetlands under strict >50 km external isolation and verified zero leakage, we quantitatively establish when cross-site masked pretraining improves wetland $F_{\text{CH}_4}$ gap-filling. Cross-site pretraining provides statistically significant gains beyond extra training volume alone, overtakes linear interpolation at 6–12 h, maintains 100% coverage and top accuracy through 7-day and 14-day outages where MDS collapses, preserves water-table-stratified temperature responses best among full-coverage ML models, and compensates effectively when soil and hydrological sensors are absent or non-stationary. Conversely, simple interpolation or MDS remains preferable for $\le 6\text{ h}$ gaps, newly deployed towers require ~180 calendar days to calibrate local flux scales, and stochastic >P90 ebullition peaks remain an open physical challenge for all gap-filling methods. Combining short-gap interpolation/MDS ($\le 6\text{ h}$) with cross-site pretrained FluxBERT ($\ge 12\text{ h}$) offers a transparent, physically grounded, and reproducible workflow for wetland methane flux synthesis.

---

## Data and Code Availability

All target and external source eddy covariance records were obtained from the open-access FLUXNET-CH4 Community Product (Delwiche et al., 2021; CC-BY-4.0 sites only). All frozen experimental configurations, site exclusion logs, verified soil/hydrological physical quality-control mappings (`configs/afm/feature_map_verified.csv`), training/evaluation source code, and complete audit tables (`paper_results/`) are publicly archived at `[GitHub / Zenodo DOI placeholder]`.

## CRediT Authorship Contribution Statement

`[Author contributions placeholder]`

## Declaration of Competing Interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Acknowledgements

We thank the principal investigators and site teams of the FLUXNET-CH4 network for sharing open-access eddy covariance measurements under CC-BY-4.0 licenses (`[Complete 41-site DOI and PI acknowledgement list to be inserted from FLUXNET-CH4 citation metadata]`). This work was supported by `[Funding agencies and grant numbers placeholder]`.

---

## References

- Delwiche, K.B., et al., 2021. FLUXNET-CH4: a global, multi-ecosystem dataset and analysis of methane seasonality from freshwater wetlands. *Earth Syst. Sci. Data* 13, 3607–3689. https://doi.org/10.5194/essd-13-3607-2021
- Dengel, S., et al., 2013. Testing the applicability of neural networks as a gap-filling method using CH4 flux data from high latitude wetlands. *Biogeosciences* 10, 8185–8200. https://doi.org/10.5194/bg-10-8185-2013
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K., 2019. BERT: Pre-training of deep bidirectional transformers for language understanding. *Proc. NAACL-HLT*, 4171–4186. https://doi.org/10.18653/v1/N19-1423
- Du, W., Côté, D., Liu, Y., 2023. SAITS: Self-Attention-based Imputation for Time Series. *Expert Syst. Appl.* 219, 119619. https://doi.org/10.1016/j.eswa.2023.119619
- Hou, Q., Gao, Z., Duan, Z., Yu, M., 2025. A hybrid Transformer-CNN model for interpolating meteorological data on the Tibetan Plateau. *Atmosphere* 16(4), 431. https://doi.org/10.3390/atmos16040431
- Irvin, J., et al., 2021. Gap-filling eddy covariance methane fluxes: Comparison of machine learning model predictions and uncertainties at FLUXNET-CH4 wetlands. *Agric. For. Meteorol.* 308–309, 108528. https://doi.org/10.1016/j.agrformet.2021.108528
- Kim, Y., et al., 2020. Gap-filling approaches for eddy covariance methane fluxes: A comparison of three machine learning algorithms and a traditional method with principal component analysis. *Glob. Chang. Biol.* 26, 1499–1518. https://doi.org/10.1111/gcb.14845
- Knox, S.H., et al., 2019. FLUXNET-CH4 synthesis activity: Objectives, observations, and future directions. *Bull. Am. Meteorol. Soc.* 100, 2607–2632. https://doi.org/10.1175/BAMS-D-18-0268.1
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R.J., Wasserman, L., 2018. Distribution-free predictive inference for regression. *J. Am. Stat. Assoc.* 113, 1094–1111. https://doi.org/10.1080/01621459.2017.1307116
- Lucarini, A., Lo Cascio, M., Marras, S., Sirca, C., Spano, D., 2024. Artificial intelligence and Eddy covariance: A review. *Sci. Total Environ.* 950, 175406. https://doi.org/10.1016/j.scitotenv.2024.175406
- Lucas-Moffat, A.M., Schrader, F., Herbst, M., Brümmer, C., 2022. Multiple gap-filling for eddy covariance datasets. *Agric. For. Meteorol.* 325, 109114. https://doi.org/10.1016/j.agrformet.2022.109114
- Mahabbati, A., et al., 2021. A comparison of gap-filling algorithms for eddy covariance fluxes and their drivers. *Geosci. Instrum. Method. Data Syst.* 10, 123–140. https://doi.org/10.5194/gi-10-123-2021
- Moffat, A.M., et al., 2007. Comprehensive comparison of gap-filling techniques for eddy covariance net carbon fluxes. *Agric. For. Meteorol.* 147, 209–232. https://doi.org/10.1016/j.agrformet.2007.08.011
- Payrosangari, S., Fuchs, K., Wolf, B., Kiese, R., Scheer, C., 2026. Modelling N2O emissions in fertilized grasslands using a multi-site LSTM deep learning approach. *Biogeosciences* 23, 8341–8360. https://doi.org/10.5194/bg-23-8341-2026
- Qi, J., Wu, P., Zha, T., 2024. Constructing ARformer: A deep learning model for the long-term gap-filling of carbon flux data. *Trans. CSAE*. https://doi.org/10.11975/j.issn.1002-6819.202407071
- Reichstein, M., et al., 2005. On the separation of net ecosystem exchange into assimilation and ecosystem respiration: review and improved algorithm. *Glob. Chang. Biol.* 11, 1424–1439. https://doi.org/10.1111/j.1365-2486.2005.001002.x
- Sun, Y., et al., 2025. X-MethaneWet: A cross-scale global wetland methane emission benchmark dataset for advancing science discovery with AI. *arXiv:2505.18355*. https://doi.org/10.48550/arXiv.2505.18355
- Tefera, M.L., Pirastru, M., Seddaiu, G., Awada, H., 2026. Sub-daily reconstruction of eddy-covariance energy fluxes under realistic contiguous outages: model benchmarking and energy-balance diagnostics. *Agric. For. Meteorol.* 389, 111438. https://doi.org/10.1016/j.agrformet.2026.111438
- Vekuri, H., et al., 2023. A widely-used eddy covariance gap-filling method creates systematic bias in carbon balance estimates. *Sci. Rep.* 13, 1720. https://doi.org/10.1038/s41598-023-28827-2
- Wutzler, T., et al., 2018. Basic and extensible post-processing of eddy covariance flux data with REddyProc. *Biogeosciences* 15, 5015–5030. https://doi.org/10.5194/bg-15-5015-2018
- Xiong, R., et al., 2020. On layer normalization in the Transformer architecture. *Proc. ICML (PMLR 119)*, 10524–10533. https://doi.org/10.48550/arXiv.2002.04745
- Yao, Z., et al., 2026. Transforming global water cycle observations via synergistic AI and remote sensing. *Science Advances*. https://doi.org/10.1126/sciadv.aef3610
- Zhu, S., et al., 2023. Gap-filling carbon dioxide, water, energy, and methane fluxes in challenging ecosystems: Comparing between methods, drivers, and gap-lengths. *Agric. For. Meteorol.* 332, 109365. https://doi.org/10.1016/j.agrformet.2023.109365
