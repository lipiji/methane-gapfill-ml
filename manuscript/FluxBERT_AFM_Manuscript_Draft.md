# FluxBERT: Cross-site pretraining improves gap-filling of wetland methane fluxes measured by eddy covariance

**[Author Names Placeholder]**  
*[Author Affiliations Placeholder]*  
*\*Corresponding author: [email placeholder]*  
*Target Journal: Agricultural and Forest Meteorology (AFM)*  

---

## Highlights

- Cross-site pretraining on 24 wetlands improves FluxBERT at 15 of 17 target sites.
- FluxBERT beats 24-site pooled Random Forest (p = 0.0056) and XGBoost (p = 0.020).
- Joint target mean/std scaling closes 97.7% of the zero-shot transfer gap.
- FluxBERT fills 100% of 7-day gaps (vs. 42.4% for MDS) and beats BiLSTM at 3–7 d.
- Baseline FluxBERT without soil sensors beats all baselines given TS, WTD, and SWC.

---

## Abstract

Eddy covariance measurements of wetland methane fluxes ($F_{\text{CH}_4}$) frequently suffer from prolonged instrument outages and quality-control removals that remove 30–70% of half-hourly records, undermining single-site gap-filling models when local observations are sparse or seasonally shifted. Here we present **FluxBERT**, a bidirectional Pre-LN masked time-series Transformer pretrained via contiguous-gap reconstruction across 24 geographically isolated (>50 km; minimum distance 57.2 km) non-rice natural wetlands (87.8 site-years, 224,720 valid training half-hours) and systematically evaluated across all 17 benchmark FLUXNET-CH4 sites of Irvin et al. (2021) (86.1 site-years) under strictly chronological, zero-leakage partitions (60% fit, 15% selection, 10% calibration, 15% test; verified 0.0 hidden-label permutation difference across 12 sentinel checks and 936/936 converged deep learning runs). Holding architecture and local target data identical, cross-site pretraining improved accuracy at **15 of 17 sites** (14/16 excluding 1-year `JP-Mse`), lowering 17-site mean normalized mean absolute error (NMAE) by **16.9%** from 0.4347 to **0.3610** (median paired $\Delta = -0.0223$, Holm-adjusted spatial-cluster $p = 0.0117$). Under equal 24-source plus target data and visible boundary-anchor access, FluxBERT significantly outperformed **Cross-site Random Forest** (0.3994; 12/17 sites, $p = 0.0056$, Holm $p = 0.039$) and **Cross-site XGBoost** (0.3959; 11/17 sites, $p = 0.0202$), confirming gains beyond extra training volume alone. Scaling FluxBERT from 6L (42.85M) to 24L (302.87M) further lowered NMAE to **0.3442** ($R^2 = 0.3949$, $p = 0.045$), whereas unpretrained scaling monotonically overfit. A 2×2 scale decomposition revealed a strong negative center–scale interaction (−0.9249): jointly calibrating just two target scalars $(\mu_s, \sigma_s)$ without updating network weights reduced zero-shot NMAE from 0.6382 to **0.3672** (closing 97.7% of the strict zero-shot gap and defeating frozen 24-site RF/XGB on 17/17 sites and frozen BiLSTM on 10/17 sites), while in-season meteorological permutation increased FluxBERT error across all gap lengths (+0.035 to +0.053), proving active synoptic reliance. Across gap durations, linear interpolation and `REddyProc` MDS excelled at $\le 6\text{ h}$, whereas FluxBERT crossed over between 6 h and 12 h (12 h: 0.3503 vs. 0.3802), outperformed linear interpolation at 1–7 d (14/16 sites) and 14 d (11/13 sites, 0.3710 vs. 0.4652), overtook pretrained BiLSTM at 3–7 d (11/16 sites) and in the 7-day central third (0.3882 vs. 0.4047), filled **100% (986/986)** of 7-day gaps where MDS collapsed to **42.4% (418/986)** (and beat MDS on the 418 matched gaps: 0.3586 vs. 0.3625), and outperformed linear interpolation under outage-hour-weighted realistic empirical outages (0.3248 vs. 0.3320, lowest signed bias +0.60 $\text{nmol m}^{-2}\text{ s}^{-1}$). Adding rainfall-quality-controlled soil temperature, water table depth, and soil water content improved continuous boreal peatlands (`FI-Si2` $R^2$ +0.248, `FI-Sii` $R^2$ +0.082) but degraded all 11 nonlinear models on average due to sensor discontinuities and hydrological drift; FluxBERT degraded least (+0.0152), and baseline FluxBERT without subsurface sensors outperformed every competing baseline supplied with full soil and hydrological inputs (0.4391–0.6533). Finally, FluxBERT ranked first among all full-coverage ML/DL models in preserving water-table-stratified temperature response curves across 120 biophysical cells (NMAE = 0.1260 vs. BiLSTM 0.1620 and pooled RF 0.1846), while all 19 models shared −42% to −63% attenuation on extreme ($\ge P_{90}$) ebullition peaks (FluxBERT −45.1%). These results define clear, physically grounded boundaries supporting a hybrid operational workflow: simple interpolation or MDS for $\le 6\text{ h}$ gaps and cross-site pretrained FluxBERT for $\ge 12\text{ h}$ outages.

**Keywords:** Eddy covariance; Wetland methane flux; Gap-filling; Cross-site pretraining; Bidirectional Transformer; FLUXNET-CH4; Biophysical diagnostics; Conformal prediction

---

## 1. Introduction

Wetlands constitute the largest natural source of atmospheric methane ($\text{CH}_4$) and drive substantial interannual variability in the global methane growth rate (Knox et al., 2019; Delwiche et al., 2021). Determining when wetlands emit most intensely, how fluxes respond to synoptic weather and water-table fluctuations, and how emissions accumulate across growing seasons requires continuous ecosystem-scale time series of net methane exchange ($F_{\text{CH}_4}$).

Unlike net carbon dioxide exchange, wetland $F_{\text{CH}_4}$ is governed by tightly coupled, nonlinear interactions among methanogenesis, aerobic and anaerobic methane oxidation, substrate supply, soil temperature, water table position, and competing diffusion, plant-mediated, and ebullitive transport pathways (Yuan et al., 2022). Although eddy covariance (EC) towers measure half-hourly $F_{\text{CH}_4}$ directly over ecosystem footprints, field deployments in wet, cold, or remote environments routinely lose 30–70% of half-hourly records to power failures, optical-path condensation, icing, maintenance, and low-turbulence ($u_*$) screening. While isolated half-hourly gaps are tightly anchored by immediately adjacent measurements, contiguous multi-day outages can span entire synoptic weather passages, rapid warming events, or post-rainfall water-table shifts.

Methodological benchmarks across FLUXNET-CH4 have established machine learning as the primary successor to marginal distribution sampling (MDS; Reichstein et al., 2005; Wutzler et al., 2018) for wetland $F_{\text{CH}_4}$. Irvin et al. (2021) systematically compared MDS and four machine learning algorithms across 17 benchmark wetlands, demonstrating that Random Forests (RF), gradient-boosted trees (XGBoost), and artificial neural networks outperformed look-up approaches while identifying soil temperature and water table depth as key site-level controls (see also Dengel et al., 2013; Kim et al., 2020; Mahabbati et al., 2021; Lucas-Moffat et al., 2022). Subsequent studies further documented systematic biases of MDS under uneven missingness (Vekuri et al., 2023) and demonstrated across multiple ecosystems and trace gases that gap-length thresholds established for $\text{CO}_2$ do not transfer directly to methane (Zhu et al., 2022, 2023). More recently, deep sequence architectures and transfer learning have entered micrometeorology (reviewed by Lucarini et al., 2024): deep neural networks have been applied to crop evapotranspiration gap-filling (Fine et al., 2022), general masked self-attention imputation has been formalized in SAITS (Du et al., 2023), Transformer variants have been evaluated on single-site $\text{CO}_2$ gaps (ARformer; Qi et al., 2024) and regional Tibetan Plateau heat fluxes (Transformer-CNN; Hou et al., 2025), multi-site LSTM models have been developed for grassland $\text{N}_2\text{O}$ emissions (Payrosangari et al., 2026), and process-oriented contiguous-outage benchmarking has been advanced for energy fluxes (Tefera et al., 2026). In parallel, Yao et al. (2026) introduced BERTH (Bidirectional Encoder Representations from Transformers for Hydrology) for satellite-driven global water-cycle and latent-heat upscaling, while Sun et al. (2025) released X-MethaneWet for cross-scale process-to-observation wetland methane benchmarking.

Despite these advances, three foundational gaps remain unresolved for sub-daily tower-level $F_{\text{CH}_4}$ gap-filling. First, existing single-site tabular models map environmental drivers pointwise ($X_t \mapsto \hat{y}_t$), discarding flanking flux observations on both sides of a gap and remaining vulnerable to temporal distribution shifts at short-record towers; conversely, satellite hydrological foundation models such as BERTH target spatial upscaling rather than half-hourly tower outage reconstruction conditioned on local boundary fluxes. Second, prior deep-learning gap-filling evaluations rarely separate three confounded sources of improvement: (i) access to nearby boundary flux anchors, (ii) additional cross-site training data volume, and (iii) sequence modeling architecture itself. Third, the field lacks a unified quantitative audit delineating *when* cross-site pretraining genuinely improves accuracy—across gap lengths, empirical outage distributions, local data budgets, scaling capacities, and real-world soil/hydrological sensor drift—versus *when* simpler methods such as linear interpolation or MDS suffice.

The geometry of a historical EC outage directly motivates our modeling architecture. Whereas autoregressive GPT-style models predict future tokens strictly from preceding history, BERT-style bidirectional masked modeling (Devlin et al., 2019) reconstructs masked interior spans by conditioning jointly on left and right flanking observations. Because retrospective EC gap-filling almost always retains valid $F_{\text{CH}_4}$ measurements both before and after an outage alongside continuous meteorology, we formalize this bidirectional masked reconstruction paradigm as **FluxBERT**—a single reusable Pre-LN Transformer pretrained across 24 external unmanaged natural wetlands (>50 km from all evaluation sites) and transferred to the 17 benchmark targets of Irvin et al. (2021).

In this study, we conduct a comprehensive, zero-leakage evaluation across 13 full server runs and 19 model variants to address four specific scientific objectives:
1. **Disentangle pretraining, data volume, and architecture (Sections 3.1–3.2)**: Quantify the gain of cross-site pretraining against identical-architecture single-site training, single-site and anchor-augmented trees, equal-data-volume 24-site pooled Random Forest and XGBoost, SAITS, and an identically configured cross-site pretrained BiLSTM across sites and wetland ecosystem classes.
2. **Elucidate transfer mechanisms and data efficiency (Section 3.3)**: Separate local emission-scale calibration $(\mu_s, \sigma_s)$ from parameter fine-tuning via a 2×2 affine decomposition, evaluate stratified local data efficiency (10%–100%), and test genuine day-to-day synoptic meteorological reliance via in-season permutation.
3. **Establish gap-length, realistic-outage, and scaling boundaries (Sections 3.4–3.5)**: Pinpoint the exact crossover against linear interpolation (0.5 h–14 d, including 12 h/18 h), quantify MDS 7-day fillable coverage collapse and matched-gap performance, evaluate empirical outage distributions under three weighting schemes, and assess 6L/12L/24L Transformer scaling sensitivity.
4. **Audit soil/hydrological drivers, biophysical fidelity, and uncertainty (Sections 3.5–3.6)**: Perform physical rainfall quality control on `TS`, `WTD`, and `SWC` across 45 towers, evaluate Group 1 versus Group 2 across all models under real sensor discontinuities, and audit water-table-stratified temperature responses, extreme ($\ge P_{90}$) peak attenuation, and independent conformal prediction intervals.

---

## 2. Materials and Methods

Our core task is half-hourly wetland $F_{\text{CH}_4}$ reconstruction: given valid methane observations flanking both sides of a missing span together with continuous meteorological, temporal, and optional subsurface predictors inside a fixed context window, each model reconstructs half-hourly $F_{\text{CH}_4}$ ($\text{nmol CH}_4\text{ m}^{-2}\text{ s}^{-1}$) throughout the masked interval.

### 2.1 Sites, External Source–Target Isolation, and Metadata Audit

Rather than 17-fold leave-one-site-out cross-validation (LOSO), we adopted an **independent external source-to-target transfer design** for four reasons: (1) it tests a single reusable cross-wetland pretrained model rather than 17 site-specific models; (2) it eliminates severe spatial proximity leakage present inside the 17 benchmark towers (e.g., Finnish peatlands `FI-Sii` and `FI-Si2` are 0.5 km apart; California Delta towers `US-Tw1`, `US-Tw4`, `US-Twt`, and `US-Myb` lie 0.6–10 km apart); (3) all 17 targets face an identical external source pool, supporting clean site-level and 50 km spatial-cluster inference; and (4) pretraining compute is reduced 17-fold.

All **17 target sites** from Irvin et al. (2021) were extracted directly from the FLUXNET-CH4 Community Product (Delwiche et al., 2021), totaling **86.1 site-years**, 1,508,434 half-hourly rows, 560,093 valid $F_{\text{CH}_4}$ observations, and 312,681 valid fit-segment observations (Table 1). Two metadata facts were logged automatically (`metadata_warnings.csv`) and preserved transparently: (i) `US-Twt` and `JP-Mse` are managed rice paddies (`Rice`) rather than unmanaged natural wetlands; and (ii) `FI-Sii` and `FI-Si2` (61.8°N Siikaneva peatlands, Finland) carry an erroneous `MANGROVE` entry in upstream FLUXNET-CH4 metadata and are classified by their verified boreal peatland types (`Fen` and `Bog`, respectively) following Irvin et al. (2021). Grouping towers within 50 km consolidates the 17 targets into **12 independent spatial clusters**.

From the remaining FLUXNET-CH4 archive (45 total candidates), we selected **24 independent unmanaged natural wetland source sites** (**87.8 site-years**, 1,537,470 half-hourly rows, 398,170 valid $F_{\text{CH}_4}$, **224,720 valid fit half-hours**) via six deterministic exclusion rules (`site_exclusion_log.csv`): excluding (1) all 17 targets, (2) any tower within **50 km** of any target (minimum retained distance **57.2 km**, `US-EDN` to `US-Myb`), (3) non-wetlands (upland, drained, lake), (4) managed rice paddies (`IT-Cas`, `KR-CRK`, `PH-RiF`), (5) non-CC-BY-4.0 sites (`RU-Vrk`, `SE-St1`), and (6) sites with <2,000 valid fit observations or insufficient validation gap support. The 24 external sources span wet tundra (9), swamp (4), fen (3), marsh (3), salt marsh (3), bog (1: `DE-SfN`), and mangrove (1: `HK-MPM`), with pooled source fit mean $\mu_{\text{pool}} = 71.07$ and standard deviation $\sigma_{\text{pool}} = 216.27\text{ nmol m}^{-2}\text{ s}^{-1}$. For the 30-day window (1,440-step) 14-day outage experiment, 22 source sites and 13 target sites met segment-length and primary gap-support thresholds ($\ge 5$ gaps per seed).

**Table 1.** Inventory of the 17 benchmark target sites (grouped into 12 spatial clusters at 50 km) and the 24 external unmanaged natural wetland source pool from FLUXNET-CH4.

| Site ID | Wetland Class | Lat / Lon (°) | Span (yr) | Valid $F_{\text{CH}_4}$ | Fit Valid | Fit $\mu$ / $\sigma$ ($\text{nmol m}^{-2}\text{ s}^{-1}$) | 50 km Cluster | 14d Support |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `US-Uaf` | Bog (permafrost) | 64.87 / −147.86 | 8.0 | 23,914 | 13,669 | 2.07 / **4.50** | Singleton | Yes |
| `US-Los` | Fen | 46.08 / −89.98 | 5.0 | 47,393 | 27,773 | 20.09 / 31.70 | Singleton | Yes |
| `SE-Deg` | Fen | 64.18 / 19.56 | 5.0 | 43,278 | 27,763 | 36.41 / 29.98 | Singleton | Yes |
| `FI-Sii` | Fen* (Siikaneva) | 61.83 / 24.19 | 6.0 | 46,743 | 22,249 | 40.95 / 50.05 | Finland (0.5 km) | Yes |
| `FI-Si2` | Bog* (Siikaneva) | 61.84 / 24.20 | 5.0 | 21,401 | 13,825 | 47.11 / 113.34 | Finland (0.5 km) | No |
| `CA-SCB` | Bog | 61.31 / −121.30 | 3.9 | 18,982 | 6,267 | 46.40 / 32.34 | Singleton | Yes |
| `NZ-Kop` | Bog (S. Hem.) | −37.39 / 175.55 | 4.0 | 20,629 | 13,145 | 49.86 / 27.86 | Singleton | No |
| `FI-Lom` | Fen | 68.00 / 24.21 | 5.0 | 31,458 | 18,347 | 50.74 / 50.48 | Singleton | Yes |
| `JP-BBY` | Bog | 43.32 / 141.81 | 4.0 | 11,336 | 6,752 | 54.08 / 37.12 | Singleton | Yes |
| `BR-Npw` | Swamp (tropical) | −16.50 / −56.41 | 3.1 | 21,858 | 11,696 | 83.87 / 109.92 | Singleton | Yes |
| `US-Twt` | **Rice (managed)** | 38.11 / −121.65 | 8.3 | 63,360 | 35,392 | 30.04 / 56.02 | California Delta | Yes |
| `US-Tw4` | Marsh | 38.10 / −121.64 | 6.0 | 52,355 | 27,972 | 70.04 / 58.67 | California Delta | Yes |
| `US-Myb` | Marsh | 38.05 / −121.77 | 9.0 | 88,120 | 48,682 | 172.33 / 135.85 | California Delta | Yes |
| `US-Tw1` | Marsh | 38.11 / −121.65 | 8.0 | 43,226 | 25,835 | 179.17 / 118.17 | California Delta | Yes |
| `US-WPT` | Marsh | 41.46 / −83.00 | 3.0 | 17,465 | 9,214 | 156.29 / 192.62 | Ohio (41.5 km) | Yes |
| `US-OWC` | Marsh (high flux) | 41.38 / −82.51 | 1.8 | 4,130 | 1,655 | 710.42 / **509.23** | Ohio (41.5 km) | No |
| `JP-Mse` | **Rice (1-yr)** | 36.05 / 140.03 | 1.0 | 4,445 | 2,445 | 45.94 / 39.98 | Singleton | No |
| **24 External Sources** | 9 Tundra, 4 Swamp, 3 Fen, 3 Marsh, 3 Salt marsh, 1 Bog, 1 Mangrove | Min dist **57.2 km** | **87.8** | **398,170** | **224,720** | **71.07 / 216.27** | 0 overlap | 22 sites |

*\*`FI-Sii` and `FI-Si2` carry erroneous `MANGROVE` entries in raw FLUXNET-CH4 metadata and are verified as boreal peatlands following Irvin et al. (2021).*

### 2.2 Predictors, Rainfall Physical Quality Control, and Zero-Leakage Splits

Two frozen predictor sets were evaluated. **Group 1 (`baseline`)** comprises four universally available meteorological variables (`TA_F`, `SW_IN_F`, `WS_F`, `PA_F`, matching Irvin et al.'s baseline without `VPD_F`), four binary availability masks $v_{t,j} \in \{0,1\}$, and four stationary cyclical encodings $\mathbf{c}(t) = [\sin(2\pi\phi_{\text{year}}), \cos(2\pi\phi_{\text{year}}), \sin(2\pi\phi_{\text{day}}), \cos(2\pi\phi_{\text{day}})]$ ($D_x = 12$ static features), eliminating timestamp or linear-trend leakage present in legacy scripts. **Group 2 (`baseline_soil_hydro`)** augments Group 1 with soil temperature (`TS`), water table depth (`WTD`), and soil water content (`SWC`) plus three availability masks ($D_x = 18$), enabling models to distinguish absent sensors ($v_{t,j}=0$) from true zero measurements.

Because per-site z-score standardization removes unit scale differences but **cannot repair sign inversions or seasonal phase errors**, we executed a physical consistency audit across all 45 candidate sites before running Group 2 (`configs/afm/feature_map_verified.csv`). Under non-freezing conditions ($T_a > 2\,^\circ\text{C}$), heavy 24–72 h rainfall must raise `WTD` ($\Delta\text{WTD}_{\text{rain}} > 0$ in FLUXNET-CH4's "+above surface" convention) and correlate positively with `SWC`, while `TS` must track `TA_F` seasonally. This audit uncovered and corrected four upstream FLUXNET-CH4 data errors:
- **Inverted `WTD` signs** at `FI-Sii` (24 h rainfall $r = -0.680$, summer $\text{corr}(\text{WTD},\text{SWC}) = -0.917$), `FI-Si2` ($r = -0.369$), and external source `DE-Hte` (72 h rainfall $r = -0.327$), corrected via `multiplier = -1`;
- **Six-month seasonal phase inversion in `TS_1..3`** at Arctic tundra source `US-Atq` (Jan–Mar `TS` $+6.0\,^\circ\text{C}$ at $T_a = -25\,^\circ\text{C}$; Jul–Sep `TS` $-11.5\,^\circ\text{C}$ at $T_a = +8.9\,^\circ\text{C}$, $r = -0.316$), excluded from the verified mapping.

All remaining active channels (37 `TS` in $^\circ\text{C}$, 23 `WTD` in m positive upward, 14 `SWC` in 0–100%) passed verification.

Every site time series of length $N$ (strictly verified 30-min spacing; `-9999` mapped to `NaN`) was partitioned chronologically without shuffling into four disjoint contiguous segments (Fig. 1c): **fit** $[0, \lfloor 0.60N \rfloor)$, **selection** $[\lfloor 0.60N \rfloor, \lfloor 0.75N \rfloor)$ for early stopping and hyperparameter search, **calibration** $[\lfloor 0.75N \rfloor, \lfloor 0.85N \rfloor)$ strictly reserved for independent conformal prediction intervals (Lei et al., 2018), and **test** $[\lfloor 0.85N \rfloor, N)$ held completely frozen. Note that the local flux scale calibration in Section 3.3 uses only `fit` statistics $(\mu_s, \sigma_s)$ and is completely distinct from the 10% `calibration` segment reserved for uncertainty intervals. All driver normalizations used fit-only statistics: $\tilde{X}_{t,j} = (X_{t,j} - \mu_{s,j})/\sigma_{s,j}$ when $v_{t,j}=1$, else $0$. Every evaluation window was constrained entirely within its assigned split so zero context steps crossed split boundaries. An automated hidden-label permutation audit (**E00**) on sentinel towers (`JP-Mse`, `US-Uaf`, `US-OWC`) shuffled and shifted masked test truth by $+12345.0$ and verified `0.0` maximum input and prediction difference across all 12 checks (`linear`, `xgb_anchor`, `bert_pretrained`, `bert_zeroshot_cal`).

### 2.3 FluxBERT Architecture, Mathematical Formulation, and Adaptation Pathways

![Fig. 1. Contiguous-gap reconstruction task, cross-site pretraining workflow, and zero-leakage chronological partition.](file:///e:/Workspace/jiaxing/methane-gapfill-ml/manuscript/figures/fig01_framework.png)

**Fig. 1.** *(a) Contiguous-gap reconstruction within an 8-day (384 half-hour) context window showing meteorological forcing, visible flanking $F_{\text{CH}_4}$ anchors ($m_i=1$), natural missingness (excluded from loss), experimental masked gaps, and FluxBERT's bidirectional reconstruction. (b) External pretraining across 24 geographically isolated (>50 km) natural wetlands, 26/32-dim bidirectional encoder inputs, and three target-site adaptation pathways (`0% Direct`, `0% Calibrated`, `Fine-Tuned`). (c) Zero-leakage chronological 60/15/10/15 partitioning per target site.*

For a window of length $T$ ($T = 384$ steps = 8 d in main experiments; $T = 1,440$ = 30 d for 14-day gaps) with center $c = \lfloor T/2 \rfloor$ and step offset $\Delta_i = i - c$, FluxBERT supplements static features $(\tilde{\mathbf{X}}, \mathbf{v}, \mathbf{c})$ with 12-dimensional multiscale sinusoidal relative position encodings $\mathbf{e}_{\text{rel}}(i) = [\sin(\Delta_i\omega_{0..5}), \cos(\Delta_i\omega_{0..5})]$ where $\omega_k = \exp(-k\ln(10000)/6)$ ($k = 0,\dots,5$), plus two masked flux channels—binary visibility mask $m_i = \mathbb{I}(y_i\text{ finite} \land i \notin \mathcal{Q}_{\text{masked}})$ and standardized visible flux $\tilde{y}^{\text{vis}}_i = (y_i - \mu_y)/\sigma_y$ if $m_i=1$ else $0$—forming $\mathbf{Z} \in \mathbb{R}^{T \times D_{\text{in}}}$ ($D_{\text{in}} = 26$ in Group 1; $32$ in Group 2).

The encoder projects $\mathbf{Z}$ into $d_{\text{model}}$ dimensions via $\mathbf{H}^{(0)} = \text{LayerNorm}(\mathbf{Z}\mathbf{W}_{\text{in}} + \mathbf{b}_{\text{in}})$ (Xavier uniform initialization) and stacks $L$ bidirectional Pre-LN Transformer encoder layers (`norm_first=True`, GELU activations; Xiong et al., 2020) without causal masking:

$$\tilde{\mathbf{H}}^{(\ell)} = \mathbf{H}^{(\ell-1)} + \text{Dropout}\!\Big(\text{MHSA}\big(\text{LayerNorm}(\mathbf{H}^{(\ell-1)})\big)\Big) \tag{1}$$

$$\mathbf{H}^{(\ell)} = \tilde{\mathbf{H}}^{(\ell)} + \text{Dropout}\!\Big(\text{FFN}\big(\text{LayerNorm}(\tilde{\mathbf{H}}^{(\ell)})\big)\Big) \tag{2}$$

where $\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$ ($d_k = d_{\text{model}}/h$) and $d_{\text{ff}} = 4d_{\text{model}}$. A two-layer prediction head outputs standardized reconstructions $\hat{\mathbf{y}}_{\text{norm}} = \mathbf{W}_{\text{out},2}\,\text{Dropout}(\text{GELU}(\mathbf{W}_{\text{out},1}\,\text{LayerNorm}(\mathbf{H}^{(L)}) + \mathbf{b}_{\text{out},1})) + \mathbf{b}_{\text{out},2}$, inverted to physical units via $\hat{y}_i = \hat{y}_{\text{norm},i}\sigma_y + \mu_y$. Our primary model is **FluxBERT-6L** ($L=6, d=768, h=12, d_{\text{ff}}=3,072$, **42.85M** parameters); scaling ablations additionally evaluate **FluxBERT-12L** (85.37M) and **FluxBERT-24L** ($L=24, d=1,024, h=16, d_{\text{ff}}=4,096$, **302.87M**).

During pretraining and fine-tuning, contiguous spans are sampled randomly inside valid `fit` windows (with uniform site-balanced batch sampling across the 24 external sources so long towers do not dominate). Training minimizes Masked MSE strictly over experimentally masked steps carrying observed ground truth ($\mathcal{M}$), ignoring naturally missing steps:

$$\mathcal{L}(\theta) = \frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \big(\hat{y}_{\text{norm}, i} - y_{\text{norm}, i}\big)^2 \tag{3}$$

Optimization employs fused AdamW (weight decay 0.01, gradient clip 1.0), warmup-cosine decay to 5% peak learning rate ($\eta_{\max} = 3\times 10^{-4}$ for 6L, $1.5\times 10^{-4}$ for 12L, $10^{-4}$ for 24L; warmup 300/400/500 steps), effective batch size 64, RTX 3090 `bfloat16` AMP + TF32, and validation early stopping every 100 steps on equal-gap selection NMAE (`min_steps = 1,000`, patience 10 evaluations, max 8,000 source / 4,000 target steps). Three target-site pathways are evaluated (Fig. 1b): (1) **0% Direct** (frozen weights + source $\mu_{\text{pool}}, \sigma_{\text{pool}}$), (2) **0% Calibrated** (frozen weights + target fit $\mu_s, \sigma_s$), and (3) **Fine-Tuned** (pretrained initialization, reset optimizer state, continued training on 10%, 25%, 50%, or 100% of stratified observed target fit days).

### 2.4 Competing Baselines and Artificial Gap Protocols

We benchmarked **18 competing methods** under identical splits and masked scenes:
- **Community standards**: boundary **linear interpolation** and official `REddyProc` **MDS** (Wutzler et al., 2018; restricted strictly to each scene's identical 8-day visible context window, padding external boundaries with NA rather than ground truth and logging unfilled scenes honestly as coverage loss).
- **Single-site pointwise ML (Irvin et al., 2021)**: **RF** (500 trees, tuning `min_samples_leaf` $\in\{1,5,20\}$ and `max_features` $\in\{\text{sqrt}, 0.5, 1.0\}$ over 12 trials), **XGBoost** (12 trials), and **MLP** (9 trials), using only meteorology and cyclical time.
- **Single-site anchor-augmented trees**: **RF (+Anchors)** and **XGBoost (+Anchors)** adding **6-dimensional visible anchor features** computed strictly from unmasked context $m$ (nearest left/right visible standardized flux $\tilde{y}_{L(i)}, \tilde{y}_{R(i)}$, normalized distances $(i-L(i))/T, (R(i)-i)/T$, and left/right availability indicators), trained on 1,500 simulated contiguous-gap windows per site.
- **Equal-data-volume 24-source trees**: **Cross-site RF** (`rf_anchor_pooled`) and **Cross-site XGBoost** (`xgb_anchor_pooled`), jointly combining 2,400 site-balanced windows from the 24 external sources with 1,500 target fit windows while tuning target sample weight ratio $\in\{0.5, 1, 2, 4\}$ on selection NMAE, alongside their frozen **0% Calibrated** counterparts (`24-site RF/XGB 0% Calibrated`).
- **Deep sequence baselines**: single-site **SAITS** (PyPOTS; 2-layer $d=256$; Du et al., 2023), identical-architecture **FluxBERT w/o pretraining**, and an identically configured 4-layer **BiLSTM** (`bilstm_scratch`, `bilstm_zeroshot_cal`, `bilstm_pretrained`; $d=768$, 14.50M parameters, sharing FluxBERT's exact inputs, relative encodings, prediction head, early stopping, and `bfloat16` AMP).

Two masking regimes were tested across 3 fixed random seeds (`101, 202, 303`): (i) **Fixed-length stress tests (`fixed`)** at 0.5 h (1 step), 6 h (12), 1 d (48), 3 d (144), and 7 d (336), centered inside 8-day windows with non-overlapping placement requiring $\ge 25\%$ observed truth per gap (up to 32 gaps/length/seed), supplemented by **12 h (24)** and **18 h (36)** crossover checks (E06) and **14 d (672)** outages inside a 30-day window (Exp 4); and (ii) **Realistic empirical outages (`realistic_0.1`, `realistic_0.3`; E06)** sampling gap lengths from each site's natural fit missingness distribution and masking jointly to 10% or 30% hidden test points.

### 2.5 Metrics, Biophysical Diagnostics, Conformal UQ, and Statistical Inference

Point accuracy is summarized primarily by **normalized MAE** ($\text{NMAE} = \text{MAE}/\sigma_{s,\text{fit}}$, fixing $\sigma_{s,\text{fit}}$ per site across all models and training fractions), alongside MAE, RMSE, signed Bias, and true pooled $R^2_{\text{pooled}} = 1 - \sum(y_i-\hat{y}_i)^2 / \sum(y_i-\bar{y}_{\text{test}})^2$. Complete-truth gap emission integrals are computed as $M = \sum_{i\in\text{gap}} F_i \times 1800 \times 16.04 \times 10^{-9}\text{ g CH}_4\text{ m}^{-2}$.

Mechanistic and biophysical diagnostics (**E02–E07**) include:
- **E02 (Biophysics & peaks)**: weighted error across 120 supported `(high/low WTD × 5 TA quintiles)` cells (16 sites, 48 paired WTD contrasts), relative attenuation on observations exceeding fit $P_{90}$ (28,912 peak points), and 7 d / 14 d central-third gap NMAE.
- **E03 (2×2 scale decomposition)**: swapping source vs. target $(\mu, \sigma)$ independently in frozen source weights (`A`–`D`) versus fine-tuning (`E`).
- **E04 (In-season meteorological permutation)**: shuffling whole 48-step calendar days of meteorology within each season (DJF/MAM/JJA/SON) while keeping diurnal structure and flanking flux anchors intact.
- **Independent Conformal UQ**: on the held-out 10% `calibration` segment, computing block-maximum absolute residuals $R_k = \max_{i\in\text{gap}_k}|\hat{y}_i - y_i|$ ($k=1,\dots,m$) and taking the $\lceil (m+1)(1-\alpha) \rceil$ order statistic $q_{1-\alpha}$ (Lei et al., 2018) to form $[\hat{y}_i - q_{1-\alpha}, \hat{y}_i + q_{1-\alpha}]$, evaluated by point coverage, simultaneous block coverage, width $W=2q_{1-\alpha}$, and Winkler interval score $\text{IS}_\alpha = W + \frac{2}{\alpha}(l-y)_+ + \frac{2}{\alpha}(y-u)_+$.
- **E07 (Statistical inference)**: site-level ($n=17$) and 50 km spatial-cluster ($n=12$) paired differences with 10,000-resample bootstrap 95% CIs, two-sided Wilcoxon signed-rank tests, Holm family-wise adjustments, and 17-fold leave-one-site-out (LOO) worst-case $p$-values.

---

## 3. Results

### 3.1 Convergence Audit and Overall 18-Model Benchmark (Group 1)

Across all nine deep learning runs spanning 936 individual model trajectories (FluxBERT 6L/12L/24L, Group 2, Few-Shot, 14-day, and BiLSTM), **0 / 936 (0.0%)** reached their best validation score at the final step (`932 / 936 = 99.6%` triggered clean early stopping), `unsupported_splits = 0`, `NaN = 0`, and all 12 E00 hidden-label permutation checks yielded exact `0.0` differences.

Table 2 and Fig. 2 summarize Group 1 performance across all 19 model variants (18 competitors plus FluxBERT-6L). Results establish a clear three-stage progression cleanly separating boundary context, cross-site training volume, and sequence representation:
1. **Boundary anchor information**: Augmenting single-site Irvin et al. (2021) baselines (`rf`: 0.6195, `xgb`: 0.6148, `mlp`: 0.6384) with 6-dimensional visible flux anchors cut error by 0.08–0.11 (`rf_anchor`: 0.5067, `xgb_anchor`: 0.5346).
2. **External 24-site data volume**: Pooling the 24 external natural wetlands with target fit data lowered anchor-tree error by a further 0.11–0.14 (`rf_anchor_pooled`: 0.3994, `xgb_anchor_pooled`: 0.3959).
3. **Bidirectional sequence pretraining beyond data volume**: With identical 24-source plus target data and anchor access, **FluxBERT (6L, 42.85M; NMAE = 0.3610, median = 0.3161, $R^2 = 0.3554$)** significantly outperformed **Cross-site RF** ($\Delta = -0.0383$, 12/17 sites, 95% CI $[-0.0752, -0.0121]$, $p = 0.0056$, $p_{\text{Holm}} = 0.039$, LOO max $p = 0.011$) and **Cross-site XGBoost** ($\Delta = -0.0349$, 11/17 sites, 95% CI $[-0.0693, -0.0104]$, $p = 0.0202$, LOO max $p = 0.039$).

**Table 2.** Comprehensive Group 1 (baseline meteorology, 19 variants) and Group 2 (`+TS, WTD, SWC`, 12 models) benchmark across 17 target sites (16-site mean excluding `JP-Mse` in parentheses), 7-day coverage, and E07 10,000-bootstrap paired tests relative to `FluxBERT (6L)`.

| Model | Class | G1 NMAE (17 / 16) | G1 $R^2$ (Mean / Med) | 7d Cov. | G1 Paired $\Delta$ vs. FB-6L ($p_{\text{site}}$, Wins, LOO max $p$) | G2 Soil NMAE (17 / 16) | G2 − G1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `mds` (`REddyProc`)* | Standard | 0.3254* (0.3350*) | 0.432* / 0.498* | **42.4%** | +0.0357* (0.020, 4/17)* | — | — |
| `FluxBERT-24L` (Scaling) | 302.9M Transf. | **0.3442 (0.3477)** | **0.395 / 0.453** | **100%** | +0.0168 (0.045 vs 6L, 12/17 24L) | — | — |
| `bilstm_pretrained` (4L) | 14.5M Cross-RNN | 0.3535 (0.3609) | 0.361 / 0.410 | 100% | +0.0075 (0.644, 9/17 FB, 0.94) | — | — |
| **`FluxBERT (6L)`** | **42.8M Hero** | **0.3610 (0.3638)** | **0.355 / 0.403** | **100% (#1)** | **Reference** | **0.3762 (0.3765)** | **+0.0152** |
| `bert_zeroshot_cal` | Frozen 0% Cal | 0.3672 (0.3710) | 0.303 / 0.400 | 100% | −0.0062 (0.678, 9/17, 0.98) | 0.4291 (0.4284) | +0.0619 |
| `bilstm_zeroshot_cal` | Frozen BiLSTM | 0.3855 (0.3844) | 0.252 / 0.385 | 100% | −0.0244 (0.098, 10/17, 0.18) | — | — |
| `linear` | Interpolation | 0.3882 (0.3974) | 0.007 / 0.382 | 100% | −0.0272 (0.284, 9/17; 3d/7d $p\le 0.0006$) | 0.3882 (0.3974) | 0.0000 |
| `xgb_anchor_pooled` | 24-site XGB (+A) | 0.3959 (0.3842) | 0.167 / 0.366 | 100% | **−0.0349 (0.020, 11/17, 0.039)** | 0.4449 (0.4328) | +0.0489 |
| `rf_anchor_pooled` | 24-site RF (+A) | 0.3994 (0.3870) | 0.158 / 0.354 | 100% | **−0.0383 (0.0056, 12/17, 0.011)** | 0.4391 (0.4262) | +0.0397 |
| `bert_scratch` (6L) | Single-site Transf. | 0.4347 (0.3928) | −0.170 / 0.284 | 100% | **−0.0736 (0.00015, 15/17, 0.0003)** | 0.4759 (0.4656) | +0.0412 |
| `rf_anchor_zeroshot_cal` | 24-site ZS RF | 0.4660 (0.4531) | −0.239 / 0.300 | 100% | **−0.1049 (0.00002, 17/17, 0.00003)** | 0.5290 (0.5234) | +0.0631 |
| `xgb_anchor_zeroshot_cal` | 24-site ZS XGB | 0.4676 (0.4571) | −0.250 / 0.283 | 100% | **−0.1066 (0.00002, 17/17, 0.00003)** | — | — |
| `rf_anchor` (500 trees) | Single RF (+A) | 0.5067 (0.4178) | −1.296 / 0.229 | 100% | **−0.1457 (0.00002, 17/17, 0.00003)** | 0.5681 (0.4852) | +0.0614 |
| `bilstm_scratch` (4L) | Single BiLSTM | 0.5094 (0.4341) | −1.264 / 0.262 | 100% | **−0.1484 (0.00005, 16/17, 0.00009)** | — | — |
| `saits` (PyPOTS) | Single Imputer | 0.5114 (0.5238) | −0.106 / −0.012 | 100% | **−0.1504 (0.00021, 14/17, 0.00043)** | — | — |
| `xgb_anchor` | Single XGB (+A) | 0.5346 (0.4150) | −2.176 / 0.262 | 100% | **−0.1736 (0.00003, 16/17, 0.00006)** | 0.5980 (0.4997) | +0.0634 |
| `xgb` / `rf` / `mlp` | Irvin Single-site | 0.615–0.638 | −2.06 to −2.54 | 100% | **−0.254 to −0.277 (≤5e-5, 16–17/17)** | 0.648–0.653 | +0.029–0.039 |
| `bert_zeroshot` | 0% Direct (src) | 0.6382 (0.6515) | −0.955 / 0.154 | 100% | **−0.2772 (0.00002, 17/17, 0.00003)** | 1.0666 (1.0929) | +0.4284 |

*\*`mds` aggregate score suffers severe survivor bias (57.6% of 7-day gaps unfilled); matched-gap comparisons are given in Section 3.4.*

Pretrained **BiLSTM** (0.3535) also gained dramatically from cross-site pretraining (`0.5094 → 0.3535`, 15/17 sites, $p = 0.00015$), proving cross-wetland pretraining generalizes across sequence architectures. Aggregate differences between 6L FluxBERT and 4L BiLSTM were statistically non-significant ($p = 0.644$, median paired $\Delta = -0.0012$ favoring FluxBERT on 9/17 sites), while FluxBERT outperformed BiLSTM on frozen zero-shot calibration (Section 3.3), multi-day 3–7 d outages and 7-day central-third cores (Section 3.4), and biophysical `TA×WTD` fidelity (Section 3.6); moreover, **FluxBERT-24L** reached **0.3442**, surpassing BiLSTM on aggregate as well.

![Fig. 2. Comprehensive 18-model Group 1 benchmark leaderboard and E07 10,000-bootstrap paired forest plot.](file:///e:/Workspace/jiaxing/methane-gapfill-ml/manuscript/figures/fig02_benchmark_and_forest.png)

**Fig. 2.** *(a) Group 1 all-model benchmark across 17 target sites (bars) and 16 sites excluding `JP-Mse` (diamonds), grouped by unified method families. (b) E07 10,000-bootstrap paired difference forest plot ($\Delta\text{NMAE} = \text{FluxBERT} - \text{Comparator}$; 95% CIs, win counts, and two-sided Wilcoxon significance: \*$p<0.05$, \*\*$p<0.01$, \*\*\*$p<0.001$).*

### 3.2 Site-Level Pretraining Gains and Ecosystem Transferability

Holding architecture and local training data identical (`FluxBERT` vs. `FluxBERT w/o pretraining`), cross-site pretraining improved **15 of 17 sites** (median $\Delta = -0.0223$, $p_{\text{site}} = 0.00015$, Holm-adjusted spatial-cluster $p = 0.0117$; Fig. 3a). Only two sites showed negligible positive differences (`US-Tw4` +0.0025; `BR-Npw` +0.0049), demonstrating absence of strong negative transfer.

Contrasting the two managed rice paddies—despite **zero rice sites** in the external pretraining pool—reveals how local record structure mediates gain. At 1-year `JP-Mse` (which only satisfied scoring thresholds on 0.5 h–1 d gaps), pretraining averted chronological seasonal-extrapolation collapse, slashing NMAE from **1.1045 to 0.3161** (−71.4%), whereas at 8.3-year `US-Twt` NMAE improved more modestly from **0.4555 to 0.4393**. Excluding `JP-Mse` still left **14 of 16 sites improved** (16-site mean 0.3928 → 0.3638, $p = 0.00031$).

Stratifying by wetland class (Fig. 3b) connects transfer behavior directly to source-pool ecological coverage:
- **Fen (4 targets / 3 external sources)** achieved remarkable frozen zero-shot transfer (**0.2957**, beating scratch 0.3583 by −17.5%) and strong fine-tuned accuracy (6L 0.3169, 24L 0.3014).
- **Marsh (5 targets / 3 sources)** improved consistently (`Scratch` 0.4007 → `6L` 0.3811 → `24L` **0.3464**), with 24L notably conquering high-variability `US-Tw4` (0.642 → 0.551) and `US-OWC` (0.507 → 0.454).
- **Bog (5 targets / only 1 external source, `DE-SfN`)** still gained −8.3% (`0.4519 → 0.4142`), led by `FI-Si2`, `CA-SCB`, and `JP-BBY`, while permafrost bog `US-Uaf` ($\sigma = 4.50\text{ nmol m}^{-2}\text{ s}^{-1}$) plateaued near 0.72–0.74 across all 19 models due to instrument signal-to-noise ceiling.
- **Swamp (`BR-Npw`, tropical seasonally flooded)** showed weak frozen zero-shot transfer (0.2279) due to unique tropical flood-pulse phenology, but local fine-tuning rapidly converged to 0.1384 (24L: **0.1278**).

![Fig. 3. Site-level pretraining gains across all 17 sites and wetland ecosystem-class transferability.](file:///e:/Workspace/jiaxing/methane-gapfill-ml/manuscript/figures/fig03_site_and_ecosystem.png)

**Fig. 3.** *(a) Paired site-level pretraining gain ($\Delta\text{NMAE} = \text{FluxBERT} - \text{FluxBERT w/o pretraining}$) across all 17 sites (`JP-Mse` truncated visually at −0.18). (b) Transferability across five wetland classes comparing unpretrained `Scratch`, frozen `0% Calibrated`, `FluxBERT-6L`, and `FluxBERT-24L` alongside target/source tower counts.*

### 3.3 Local Flux Scaling, 2×2 Scale Decomposition, Few-Shot Efficiency, and Meteorological Reliance

The E03 2×2 affine scale decomposition on frozen source weights (Fig. 4a) yielded 17-site NMAE of **0.6417** (`A`: source $\mu$, source $\sigma$), **0.6572** (`B`: target $\mu$, source $\sigma$), **1.2806** (`C`: source $\mu$, target $\sigma$), **0.3712** (`D`: joint target $\mu$ and $\sigma$), and **0.3581** (`E`: full fine-tuning), exposing a striking negative center–scale interaction (**−0.9249** across 17 sites; **−0.1379** across 15 non-extreme sites excluding `US-Uaf` and `US-OWC`). Replacing only $\sigma$ while retaining $\mu_{\text{pool}} = 71.07$ shifted standardized inputs at low-flux `US-Uaf` ($\mu_s = 2.07, \sigma_s = 4.50$) to $-15.3\sigma$, causing single-site explosion (NMAE = 14.55). Jointly calibrating both $(\mu_s, \sigma_s)$ without updating any network parameter closed **97.7%** of the strict zero-shot gap (`0.6382 → 0.3672`, improving 15/17 sites; `0.4748 → 0.3443` excluding `US-Uaf`; Table 3), beating frozen `BiLSTM 0% Calibrated` (0.3855, 10/17 sites, 95% CI $[-0.0480, -0.0021]$) and frozen `24-site RF/XGB 0% Calibrated` (0.4660/0.4676, **17/17 sites**, $p = 1.5\times 10^{-5}$).

**Table 3.** Site-by-site test NMAE across six target-site adaptation regimes evaluated on identical frozen test gaps.

| Site | 0% Direct | 0% Calibrated* | 10% Fine-Tune | 25% Fine-Tune | 50% Fine-Tune | 100% Fine-Tune |
|---|---:|---:|---:|---:|---:|---:|
| `BR-Npw` | 0.3674 | 0.2279 | 0.1351 | 0.1318 | 0.1320 | 0.1384 |
| `CA-SCB` | 0.4999 | 0.3471 | 0.3497 | 0.4033 | 0.3664 | 0.3914 |
| `FI-Lom` | 0.3325 | 0.2094 | 0.2754 | 0.2433 | 0.2316 | 0.2077 |
| `FI-Si2` | 0.2678 | 0.2430 | 0.3109 | 0.2419 | 0.2434 | 0.2515 |
| `FI-Sii` | 0.3611 | 0.2264 | 0.2959 | 0.3039 | 0.2338 | 0.2642 |
| `JP-BBY` | 0.4585 | 0.3868 | 0.3971 | 0.4340 | 0.4145 | 0.3705 |
| `JP-Mse` | 0.4262 | 0.3070 | 0.4046 | 0.1728 | 0.2742 | 0.3161 |
| `NZ-Kop` | 0.7604 | 0.3682 | 0.3770 | 0.3896 | 0.3519 | 0.3295 |
| `SE-Deg` | 0.5088 | 0.2220 | 0.2538 | 0.3056 | 0.2673 | 0.2575 |
| `US-Los` | 0.6980 | 0.5251 | 0.5693 | 0.5709 | 0.5310 | 0.5381 |
| `US-Myb` | 0.2783 | 0.2794 | 0.2599 | 0.2432 | 0.2583 | 0.2642 |
| `US-OWC` | 0.6646 | 0.4901 | 0.7439 | 0.5897 | 0.5225 | 0.5072 |
| `US-Tw1` | 0.3876 | 0.3195 | 0.3039 | 0.2658 | 0.2373 | 0.2469 |
| `US-Tw4` | 0.6740 | 0.5709 | 0.6510 | 0.6489 | 0.5860 | 0.6421 |
| `US-Twt` | 0.6473 | 0.5028 | 0.5829 | 0.4670 | 0.4664 | 0.4393 |
| `US-Uaf` | 3.2527 | 0.7331 | 0.7431 | 0.7341 | 0.7244 | 0.7281 |
| `US-WPT` | 0.2650 | 0.2836 | 0.2889 | 0.2392 | 0.2385 | 0.2450 |
| **17-Site Mean** | **0.6382** | **0.3672** | **0.4084** | **0.3756** | **0.3576** | **0.3610** |

*\*Both 0% columns involve zero parameter updates (`0% Direct` uses source pooled $\mu, \sigma$; `0% Calibrated` uses full target fit-period $\mu_s, \sigma_s$). By contrast, `10%–100%` estimate target scale strictly from retained stratified fit days, so `0% Calibrated` and `10%` use distinct local information budgets and are separated visually in Fig. 4b.*

Across stratified observed local fit days (`10%, 25%, 50%, 100%`; Fig. 4b), pretraining cut NMAE relative to training from scratch by **−24.0%** at 10% (0.5372 → **0.4084**, 16/17 sites, $p = 0.00002$), **−22.5%** at 25% (0.4845 → **0.3756**, 15/17, $p = 0.0008$), and **−22.9%** at 50% (0.4637 → **0.3576**, **17/17**, $p = 0.00002$). With only **25% local days**, fine-tuned FluxBERT already surpassed 100%-data Cross-site RF (0.3994) and XGBoost (0.3959); at **50%**, it matched 100% fine-tuning ($p = 0.68$). Comparing `0% Calibrated` (0.3672) against `100% Fine-Tune` (0.3610) split 9 improved sites (`BR-Npw` −0.090, `US-Tw1` −0.073, `US-Twt` −0.064) versus 8 slightly higher (`US-Tw4` +0.071).

Finally, E04 in-season whole-day meteorological permutation (Fig. 4c) degraded `FluxBERT` across **all five gap durations** by **+0.0347 to +0.0532** (mean **+0.0419**, exceeding `xgb_anchor`'s **+0.0295**), conclusively confirming active exploitation of day-to-day synoptic meteorology rather than mere boundary smoothing or climatology.

![Fig. 4. Transfer mechanisms: 2x2 scale decomposition, 0% vs. 10-100% fine-tuning efficiency, and in-season meteorological permutation.](file:///e:/Workspace/jiaxing/methane-gapfill-ml/manuscript/figures/fig04_transfer_mechanisms.png)

**Fig. 4.** *(a) E03 2×2 affine scale decomposition (`A`–`E`) for all 17 sites and 15 non-extreme sites, revealing a strong negative center–scale interaction (−0.925). (b) Target-site transfer comparing zero-update regimes (`0% Direct` vs. `0% Calibrated*`, left band) separately from stratified fine-tuning curves (`10%–100%`, right). (c) E04 error inflation ($\Delta\text{NMAE}_{\text{perm}}$) under in-season whole-day meteorological shuffling.*

### 3.4 Gap-Duration Crossover (0.5 h–14 d), MDS Coverage Collapse, and Realistic Empirical Outages

Evaluating contiguous outages from 0.5 h to 14 d exposed sharp, actionable operational boundaries (Table 4; Fig. 5):
- **Exact 6–12 h crossover over linear interpolation**: Linear interpolation led at 0.5 h (0.2759; 16-site 0.2841) and 6 h (0.3350; 16-site 0.3418), but by **12 h (24 steps, E06)** both `bilstm_pretrained` (**0.3460**) and `FluxBERT` (**0.3503**) crossed decisively below `linear` (0.3802), widening sharply at 18 h (0.3608 vs. 0.4173), 1 d (0.3657 vs. 0.4408), 3 d (0.3603 vs. 0.4548), and 7 d (0.3784 vs. 0.4619; winning **14 of 16 sites** at 1 d, 3 d, and 7 d; Fig. 5a).
- **FluxBERT vs. BiLSTM scale complementarity**: While Pretrained BiLSTM held a modest short-gap advantage at 0.5 h–18 h via local recurrent smoothing, **FluxBERT overtook BiLSTM on multi-day gaps** at **3 d (0.3603 vs. 0.3684; 11/16 sites)**, **7 d (0.3784 vs. 0.3940; 11/16 sites)**, and in the **7-day gap central third** furthest from boundary anchors (**0.3882**, #1 of all 18 models vs. BiLSTM 0.4047 and pooled RF 0.4342).
- **MDS fillable coverage collapse and matched-gap reversal (Fig. 5b)**: Within the identical 8-day window, `REddyProc` MDS achieved top matched accuracy at 0.5 h–1 d (0.3090–0.3497, 98.5–99.8% coverage), fell to 92.9% coverage at 3 d (where FluxBERT already beat MDS on matched gaps: **0.3614 vs. 0.3638**), and collapsed to **42.4% (418/986 gaps; 0/51 splits meeting primary support)** at **7 d**, whereas FluxBERT filled **100% (986/986)** and beat MDS even on the 418 mutually filled gaps (**0.3586 vs. 0.3625**).
- **14-day extreme outages (Exp 4, 30-day context, 13 common sites; Fig. 5c)**: FluxBERT degraded by only **+6.9%** from 0.5 h (0.3471) to **14 d (0.3710; central-third 0.3657)**, whereas linear interpolation collapsed by **+78.8%** (0.2602 → 0.4652). At 14 d, FluxBERT won **13/13 sites** over `xgb_anchor` ($p = 0.00024$), **11/13** over `linear` ($p = 0.00244$), and **10/13** over `bert_scratch` ($p = 0.0171$).

**Table 4.** Performance by contiguous gap duration (0.5 h–7 d across 17 sites; 14 d across 13 common sites in 30-day window), 7-day central-third core, and realistic empirical outages (`realistic_0.1`, 1,500 gaps, three weighting schemes).

| Model | 0.5 h | 6 h | 12 h (E06) | 1 d | 3 d | 7 d (Cov.) | 7d Mid-1/3 | 14 d (13 sites) | `real_0.1` Site / Point | `real_0.1` Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mds` (`REddyProc`)* | 0.3091 | **0.3329** | — | **0.3446** | 0.3598 | 0.3845 (**42%**) | 0.4063* | — | — | — |
| `linear` | **0.2759** | 0.3350 | 0.3802 | 0.4408 | 0.4548 | 0.4619 (100%) | 0.4702 | 0.4652 | **0.3031** / 0.3320 | −0.79 |
| `bilstm_pretrained` | 0.3230 | 0.3366 | **0.3460** | 0.3604 | 0.3684 | 0.3940 (100%) | 0.4047 | — | 0.3184 / **0.3066** | +2.53 |
| **`FluxBERT (6L)`** | 0.3545 | 0.3514 | **0.3503** | 0.3657 | **0.3603** | **0.3784 (#1)** | **0.3882 (#1)** | **0.3710 (#1)** | 0.3497 / **0.3248** | **+0.60** |
| `rf_anchor_pooled` | 0.3611 | 0.3863 | 0.3968 | 0.4130 | 0.4161 | 0.4429 (100%) | 0.4342 | — | 0.3658 / 0.3588 | +6.13 |
| `xgb_anchor_pooled` | 0.3442 | 0.3814 | 0.3948 | 0.4131 | 0.4188 | 0.4381 (100%) | 0.4360 | — | 0.3568 / 0.3527 | +6.33 |
| `bert_scratch` | 0.4354 | 0.4264 | 0.4303 | 0.4402 | 0.4327 | 0.4423 (100%) | 0.4128 | 0.4203 | 0.4241 / 0.3598 | +0.31 |
| `xgb_anchor` (single) | 0.5177 | 0.5284 | — | 0.5514 | 0.5559 | 0.5621 (100%) | 0.5112 | 0.4461 | 0.5117 / 0.4047 | +8.99 |

Under **realistic empirical outages (`realistic_0.1`, 1,500 joint gaps; Fig. 6a)**, because >75% of natural field gaps span only 0.5–3 h, `linear` ranked lowest under equal-site (0.3031) and equal-gap (0.3028) averaging. However, under **equal-point weighting**—which weights each masked half-hour equally and thus reflects the actual fraction of missing time contributed by multi-day outages—both **`bilstm_pretrained` (0.3066)** and **`FluxBERT` (0.3248, lowest signed bias +0.60 $\text{nmol m}^{-2}\text{ s}^{-1}$)** outperformed `linear` (0.3320) and cross-site pooled trees (0.353–0.359).

![Fig. 5. Gap-duration crossover (0.5 h-7 d with 12 h/18 h), MDS coverage collapse, and 14-day extreme outages.](file:///e:/Workspace/jiaxing/methane-gapfill-ml/manuscript/figures/fig05_gap_duration_mds_14d.png)

**Fig. 5.** *(a) Mean NMAE across 0.5 h–7 d including E06 12 h and 18 h checks (shaded 6–12 h crossover band), showing FluxBERT overtaking linear interpolation by 12 h and Pretrained BiLSTM at 3–7 d. (b) Official `REddyProc` MDS fillable coverage collapse (red, right axis) and matched-gap NMAE reversal at 3–7 d. (c) Exp 4 14-day outages inside a 30-day window across 13 common sites (FluxBERT +6.9% vs. linear +78.8%).*

### 3.5 Model Scaling Sensitivity and Group 2 Soil/Hydrological Predictors

Pre-LN Transformer scaling sensitivity (`6L 42.85M`, `12L 85.37M`, `24L 302.87M`; Fig. 6b) revealed opposing trajectories with and without pretraining. Without pretraining, enlarging capacity monotonically worsened single-site overfitting (`6L` 0.4347 → `12L` 0.4349 → `24L` 0.4431, $R^2$ falling to −0.273). With cross-site pretraining, doubling depth alone (`12L`: 0.3613) brought no improvement ($p = 0.58$), whereas jointly scaling depth and width (`24L-1024`) significantly lowered NMAE to **0.3442** ($R^2 = 0.3949$, winning 12/17 sites vs. 6L, $p = 0.045$, expanding the pretraining gain over scratch to −0.0988 on 16/17 sites) at 6.3× GPU cost (68.2 vs. 10.9 GPU-h). FluxBERT-6L therefore captures the majority of achievable gain at one-sixth the compute.

![Fig. 6. Realistic empirical outage weighting sensitivity and 6L/12L/24L Transformer scaling.](file:///e:/Workspace/jiaxing/methane-gapfill-ml/manuscript/figures/fig06_realistic_and_scaling.png)

**Fig. 6.** *(a) E06 realistic empirical outages (`realistic_0.1`, 1,500 gaps) under equal-site, equal-gap, and equal-point weighting (dotted vertical line: linear equal-point NMAE 0.332). (b) Scaling sensitivity across 6L (42.8M), 12L (85.4M), and 24L (302.9M) showing scratch overfitting versus pretrained 24L breakthrough to 0.344.*

Auditing Group 2 (`+TS, WTD, SWC`) revealed stark training-period coverage asymmetry: across all training rows, `TS`, `WTD`, and `SWC` covered **54.3%, 21.2%, and 26.9%** of the 24 external sources (only 9/24 sources recording `WTD`), versus **76.2%, 74.1%, and 20.2%** across the 17 targets (Fig. 7b). Across all 12 Group 2 models (Table 2; Fig. 7a), **every single one of the 11 nonlinear models degraded on 17-site mean NMAE**, yet **FluxBERT degraded least (+0.0152 → 0.3762)**—less than one-third the drop of Cross-site RF (+0.0397 → 0.4391), Cross-site XGBoost (+0.0489 → 0.4449), or single-site anchor trees (+0.0614–0.0634)—widening FluxBERT's Group 2 dominance to 15/17 over pooled RF ($p = 0.00015$) and 16/17 over pooled XGB ($p = 0.00015$). Strikingly, **Group 1 baseline FluxBERT using only four meteorological variables (0.3610) outperformed every competing model supplied with full soil and hydrological observations (0.4391–0.6533)**!

Aligned site-level coverage and $\Delta\text{NMAE}$ maps (Fig. 7b–c) pinpoint the exact physical causes: FluxBERT improved **7 of 17 sites** (lifting median $R^2$ from 0.4030 to **0.4719**), led by the two Finnish boreal peatlands whose `WTD` sign inversions were fixed by our rainfall QC—**`FI-Si2` (−0.030, $R^2$ +0.248)** and **`FI-Sii` (−0.025, $R^2$ +0.082)**, the only two sites improving at all five gap lengths—alongside `CA-SCB` (−0.013), `US-Twt` (−0.009), and `SE-Deg` (−0.005). Conversely, major degradations tracked abrupt fit-to-test sensor discontinuities or hydrological drift: `JP-Mse` (+0.056; `WTD` **51% → 0%** in test), `US-OWC` (+0.031; `TS` **10% → 70%**), and restored marsh `US-Myb` (+0.127; `TS` 51% → 95% amid 9-year water-level drift).

![Fig. 7. Group 1 vs. Group 2 12-model comparison and aligned 17-site sensor coverage vs. error shift.](file:///e:/Workspace/jiaxing/methane-gapfill-ml/manuscript/figures/fig07_group2_soil_hydro.png)

**Fig. 7.** *(a) Group 1 (baseline met) vs. Group 2 (`+TS, WTD, SWC`) 17-site NMAE across 11 models (dashed line: Group 1 FluxBERT 0.361 beats every Group 2 baseline). (b) Per-site target `TS` and `WTD` coverage (%) in fit versus test segments. (c) Corresponding FluxBERT site-level $\Delta\text{NMAE}$ highlighting boreal peatland gains versus sensor-discontinuity/drift penalties.*

### 3.6 Biophysical Fidelity, Peak Attenuation, and Independent Conformal Uncertainty

Across 120 supported `(high/low WTD × 5 TA)` cells spanning 16 sites and 48 paired water-table contrasts (E02; Fig. 8a), **`FluxBERT (6L)` (weighted NMAE = 0.1260; 30-day Exp 4 = 0.1177; WTD contrast absolute error = 6.32 $\text{nmol m}^{-2}\text{ s}^{-1}$)** and **`FluxBERT 0% Calibrated` (0.1262, WTD contrast error = 6.33)** ranked **#1 and #2 among all full-coverage ML/DL models**, substantially outperforming `Pretrained BiLSTM` (0.1620, contrast error 9.76), `FluxBERT w/o pretraining` (0.1761), Cross-site RF/XGB (0.1846–0.1877), single-site anchor trees (0.2248–0.2324), and Irvin pointwise models (0.360–0.379).

Extreme-emission diagnostics across 28,912 observations exceeding each site's fit $P_{90}$ (Fig. 8b) revealed a universal physical boundary: **all 19 models attenuated extreme methane peaks by −42% to −63%**, including `FluxBERT` (**−45.1%** 17-site mean; pooled −46.7%), `MDS` (−48.0%), `linear` (−47.8%), `RF` (−48.0%), `Cross-site RF` (−48.4%), `Pretrained BiLSTM` (−43.9%), and `SAITS` (−62.9%).

Finally, independent 90% simultaneous block conformal calibration on the held-out 10% `calibration` segment (Fig. 8c) confirmed that cross-site models deliver the tightest, best-scored intervals: `Cross-site RF` (Winkler IS = 471, point coverage 94.1%), `Cross-site XGB` (474, 93.9%), `Pretrained BiLSTM` (481, 95.0%), and **`FluxBERT` (486, width 442.4, point coverage 94.2%, simultaneous block coverage 84.5%)** all clearly outperformed `linear` (505), single-site anchor RF (523), `SAITS` (528), and single-site RF/XGB (531–535).

![Fig. 8. E02 biophysical TA x WTD response fidelity, universal >P90 peak attenuation, and independent conformal UQ.](file:///e:/Workspace/jiaxing/methane-gapfill-ml/manuscript/figures/fig08_biophysics_peaks_uq.png)

**Fig. 8.** *(a) E02 biophysical response fidelity across 120 water-table-stratified temperature cells (FluxBERT #1 full-coverage ML/DL; $\Delta\text{WTD}$ contrast error annotated). (b) Universal relative attenuation on extreme ($\ge P_{90}$) fluxes across all models (−42% to −63%). (c) Independent 10% calibration-split 90% simultaneous block conformal Winkler interval score and point coverage (all 936 DL runs 100% converged).*

---

## 4. Discussion

### 4.1 Cross-Site Learning Beyond Data Volume and Positioning Against Prior Flux Transformers

Previous wetland methane gap-filling syntheses restricted evaluation to long, well-instrumented towers (Irvin et al., 2021; Delwiche et al., 2021). Our external isolation protocol demonstrates that incomplete, heterogeneous records from 24 external wetlands (224,720 valid half-hours) provide highly transferable temporal priors when harnessed through contiguous-gap masked pretraining. Crucially, our controlled benchmark ladder disentangles what previous deep learning flux studies left confounded: adding boundary anchors improves single-site trees by ~0.11, adding 24 external wetlands improves anchor trees by another ~0.11, and bidirectional masked sequence modeling (`FluxBERT`) yields an additional statistically significant reduction over equal-data-volume Cross-site RF ($p = 0.0056$, Holm $p = 0.039$) and XGBoost ($p = 0.0202$), expanding to −0.105 (17/17 wins) under frozen zero-shot transfer and −0.063 to −0.069 under Group 2 hydrological shifts.

This cleanly distinguishes FluxBERT from concurrent Earth-system Transformer efforts. Whereas Yao et al. (2026) (`BERTH`) showed that BERT-style pretraining excels at satellite-driven global water-cycle and latent-heat upscaling, and Qi et al. (2024) (`ARformer`) and Hou et al. (2025) (`Transformer-CNN`) targeted site-specific $\text{CO}_2$ and regional heat fluxes, our study establishes the quantitative operating regime of cross-site masked pretraining for sub-daily tower-level wetland $F_{\text{CH}_4}$ outage reconstruction—while directly benchmarking against `SAITS` (Du et al., 2023) and multi-site `BiLSTM` (cf. Payrosangari et al., 2026). Even on managed rice paddies absent from pretraining (`JP-Mse` and `US-Twt`), natural-wetland priors prevented catastrophic seasonal extrapolation at 1-year `JP-Mse` (−71.4%) while permitting local fine-tuning to capture artificial irrigation–drainage regimes at 8.3-year `US-Twt`.

### 4.2 Biophysical Meaning of Local Flux Scaling

Ecologically, the two target parameters governing zero-shot calibration carry transparent physical meaning: the site mean ($\mu_s$) encodes baseline methane source strength (regulated by peat chemistry, substrate availability, and mean inundation), whereas the standard deviation ($\sigma_s$) encodes dynamic emission amplitude. Our 2×2 scale decomposition proves mathematically why both must be calibrated jointly (interaction = −0.925): scaling variance without recentering destroys the standardized input geometry at extreme-magnitude wetlands like `US-Uaf`. Once jointly aligned into normalized space, frozen FluxBERT captures 97.7% of the strict zero-shot gap and outperforms frozen BiLSTM and 24-site trees—supporting a unifying biophysical insight: **wetlands across contrasting climates share transferable normalized temporal dynamics (diurnal cycles, synoptic meteorological responses, and gap-boundary relaxation), whereas absolute emission magnitude remains strongly site-specific.**

For flux networks, this separates two operational scenarios: data-sparse towers with multi-season observations (where 25% stratified days already surpass 100%-data cross-site trees) versus newly installed towers lacking baseline seasonal coverage. Practitioners deploying frozen calibrated transfer should verify that local records span representative seasonal and hydrological states; determining the minimal field sampling window required to stabilize $(\mu_s, \sigma_s)$ warrants dedicated future investigation.

### 4.3 Multi-Day Synoptic Context and Hybrid Operational Workflow

Immediately flanking measurements tightly govern short gaps ($\le 6\text{ h}$), explaining why linear interpolation and MDS excel over sub-diurnal horizons (Fig. 5). Beyond 12 h, however, similar boundary fluxes can span sharply contrasting intervening radiation, temperature, and synoptic frontal regimes. Our E04 whole-day meteorological permutation test (+0.035 to +0.053 across all durations) proves directly that FluxBERT reconstructs multi-day interiors using continuous synoptic meteorology rather than boundary smoothing alone.

This mechanistic division yields a clear, evidence-based operational guideline for wetland EC processing:
- **Short gaps ($\le 6\text{ h}$)**: Linear interpolation or `REddyProc` MDS remains fast, simple, nearly unbiased, and highly accurate.
- **Multi-day outages ($\ge 12\text{ h}$ to 14 d)**: Cross-site pretrained **FluxBERT** should be preferred—maintaining flat accuracy (+6.9% from 0.5 h to 14 d vs. +78.8% linear collapse), 100% fillable coverage where 8-day MDS collapses to 42.4%, #1 central-third core accuracy (0.3882), lowest bias under realistic outages (+0.60 $\text{nmol m}^{-2}\text{ s}^{-1}$), and superior multi-day attention over recurrent BiLSTM (11/16 sites at 3–7 d). Note that MDS's 7-day coverage limit is explicitly scoped to the identical 8-day visible context enforced for strict parity; wider MDS search windows trade seasonal locality for higher fill rate.

### 4.4 Hydrological Predictors, Rainfall Quality Control, and Cross-Site Compensation

Our Group 2 findings reconcile an apparent paradox in wetland methane modeling (Zhu et al., 2023). Subsurface temperature and water-table dynamics clearly control methanogenesis and oxidation—evidenced by `FI-Si2` ($R^2$ +0.248) and `FI-Sii` ($R^2$ +0.082) improving across all five gap lengths immediately after correcting their upstream FLUXNET-CH4 `WTD` sign inversions. Yet across 17 heterogeneous sites, all 11 nonlinear models degraded on average due to sparse source-pool hydrological coverage (`WTD` 21.2%), abrupt fit-to-test sensor outages (`JP-Mse` 51% → 0%; `US-OWC` `TS` 10% → 70%), and multi-year water-level drift (`US-Myb`).

Consequently, subsurface predictors should be included **conditionally per site** only after verifying: (i) physical datum and sign consistency via rainfall-response checks, (ii) sensor continuity across training and outage periods, and (iii) absence of abrupt availability shifts. Where soil or hydrological instrumentation is absent or non-stationary, **baseline cross-site pretrained FluxBERT provides powerful information compensation**, beating every soil-augmented baseline while ranking #1 among full-coverage ML/DL models in preserving water-table-stratified thermal responses (Fig. 8a).

### 4.5 Scaling Economics and Honest Physical Limitations

Scaling from 6L (42.85M, 10.9 GPU-h) to 24L (302.87M, 68.2 GPU-h) confirms that cross-site pretraining unlocks genuine capacity gains (0.3610 → 0.3442, $p = 0.045$) impossible under single-site training (where 24L overfits to 0.4431), while 6L offers the optimal accuracy-to-compute frontier for operational deployment.

Four limitations bound our claims. First, **all 19 models attenuated extreme ($\ge P_{90}$) fluxes by −42% to −63%** (FluxBERT −45.1%, MDS −48.0%, linear −47.8%, RF −48.0%), reflecting stochastic pressure-triggered ebullition pulses that cannot be deterministically recovered by conditional-mean regression from half-hourly meteorology alone. Second, our evaluation scores artificial gaps inside held-out segments rather than unobserved annual budgets; complete-truth multi-day spans are scarce in field records, and seasonal/annual methane budgets require dedicated validation. Third, our longest evaluated outage is 14 days (30-day window); multi-month winter shutdowns remain outside scope. Fourth, simultaneous 90% block conformal coverage (~84.5%) falls modestly below nominal targets because ecological time series violate exchangeability under temporal autocorrelation and seasonal drift.

---

## 5. Conclusions

Cross-site masked pretraining across 24 geographically isolated natural wetlands consistently improves bidirectional Transformer gap-filling of eddy covariance wetland $F_{\text{CH}_4}$, reducing error at 15 of 17 benchmark sites, outperforming equal-data-volume cross-site pooled Random Forest and XGBoost, and preserving water-table-stratified biophysical responses best among full-coverage machine learning models. Decomposing transfer reveals that jointly calibrating two local flux-scale parameters ($\mu_s, \sigma_s$) captures 97.7% of the zero-shot gain while local fine-tuning adapts effectively to distinct inundation and management regimes. Practically, we recommend a hybrid operational protocol: applying linear interpolation or MDS for short ($\le 6\text{ h}$) gaps, switching to cross-site pretrained FluxBERT for medium-to-long ($\ge 12\text{ h}$ to 14 d) outages where MDS coverage collapses and linear interpolation fails, and incorporating soil or water-table predictors only after verifying physical sign consistency and training-to-outage sensor continuity.

---

## Data and Code Availability

All target and external source eddy covariance records are publicly available from the FLUXNET-CH4 Community Product (Delwiche et al., 2021; CC-BY-4.0 sites only). Frozen experiment configurations, site-exclusion logs, verified physical quality-control mappings (`configs/afm/feature_map_verified.csv`), source code, and complete audit tables (`paper_results/`) are archived at `[Repository / Zenodo DOI placeholder]`.

## CRediT Authorship Contribution Statement

`[Author contributions placeholder]`

## Declaration of Competing Interest

The authors declare no competing financial or personal interests that could have influenced this work.

## Acknowledgements

We gratefully acknowledge the principal investigators and site teams of the FLUXNET-CH4 network for sharing open-access eddy covariance observations under CC-BY-4.0 licenses (`[Complete 41-site DOI and PI acknowledgement list placeholder]`). This research was supported by `[Funding agencies and grant numbers placeholder]`.

---

## References

- Delwiche, K.B., et al., 2021. FLUXNET-CH4: a global, multi-ecosystem dataset and analysis of methane seasonality from freshwater wetlands. *Earth Syst. Sci. Data* 13, 3607–3689. https://doi.org/10.5194/essd-13-3607-2021
- Dengel, S., et al., 2013. Testing the applicability of neural networks as a gap-filling method using CH4 flux data from high latitude wetlands. *Biogeosciences* 10, 8185–8200. https://doi.org/10.5194/bg-10-8185-2013
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K., 2019. BERT: Pre-training of deep bidirectional transformers for language understanding. *Proc. NAACL-HLT*, 4171–4186. https://doi.org/10.18653/v1/N19-1423
- Du, W., Côté, D., Liu, Y., 2023. SAITS: Self-Attention-based Imputation for Time Series. *Expert Syst. Appl.* 219, 119619. https://doi.org/10.1016/j.eswa.2023.119619
- Fine, L., Richard, A., Tanny, J., Pradalier, C., Rosa, R., Rozenstein, O., 2022. Introducing state-of-the-art deep learning technique for gap-filling of eddy covariance crop evapotranspiration data. *Water* 14(5), 763. https://doi.org/10.3390/w14050763
- Hou, Q., Gao, Z., Duan, Z., Yu, M., 2025. A hybrid Transformer-CNN model for interpolating meteorological data on the Tibetan Plateau. *Atmosphere* 16(4), 431. https://doi.org/10.3390/atmos16040431
- Irvin, J., et al., 2021. Gap-filling eddy covariance methane fluxes: Comparison of machine learning model predictions and uncertainties at FLUXNET-CH4 wetlands. *Agric. For. Meteorol.* 308–309, 108528. https://doi.org/10.1016/j.agrformet.2021.108528
- Kim, Y., et al., 2020. Gap-filling approaches for eddy covariance methane fluxes: A comparison of three machine learning algorithms and a traditional method with principal component analysis. *Glob. Chang. Biol.* 26, 1499–1518. https://doi.org/10.1111/gcb.14845
- Knox, S.H., et al., 2019. FLUXNET-CH4 synthesis activity: Objectives, observations, and future directions. *Bull. Am. Meteorol. Soc.* 100, 2607–2632. https://doi.org/10.1175/BAMS-D-18-0268.1
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R.J., Wasserman, L., 2018. Distribution-free predictive inference for regression. *J. Am. Stat. Assoc.* 113, 1094–1111. https://doi.org/10.1080/01621459.2017.1307116
- Lucarini, A., Lo Cascio, M., Marras, S., Sirca, C., Spano, D., 2024. Artificial intelligence and Eddy covariance: A review. *Sci. Total Environ.* 950, 175406. https://doi.org/10.1016/j.scitotenv.2024.175406
- Lucas-Moffat, A.M., Schrader, F., Herbst, M., Brümmer, C., 2022. Multiple gap-filling for eddy covariance datasets. *Agric. For. Meteorol.* 325, 109114. https://doi.org/10.1016/j.agrformet.2022.109114
- Mahabbati, A., et al., 2021. A comparison of gap-filling algorithms for eddy covariance fluxes and their drivers. *Geosci. Instrum. Method. Data Syst.* 10, 123–140. https://doi.org/10.5194/gi-10-123-2021
- Payrosangari, S., Fuchs, K., Wolf, B., Kiese, R., Scheer, C., 2026. Modelling N2O emissions in fertilized grasslands using a multi-site LSTM deep learning approach. *Biogeosciences* 23, 8341–8360. https://doi.org/10.5194/bg-23-8341-2026
- Qi, J., Wu, P., Zha, T., 2024. Constructing ARformer: A deep learning model for the long-term gap-filling of carbon flux data. *Trans. CSAE*. https://doi.org/10.11975/j.issn.1002-6819.202407071
- Reichstein, M., et al., 2005. On the separation of net ecosystem exchange into assimilation and ecosystem respiration: review and improved algorithm. *Glob. Chang. Biol.* 11, 1424–1439. https://doi.org/10.1111/j.1365-2486.2005.001002.x
- Sun, Y., et al., 2025. X-MethaneWet: A cross-scale global wetland methane emission benchmark dataset for advancing science discovery with AI. *arXiv:2505.18355*. https://doi.org/10.48550/arXiv.2505.18355
- Tefera, M.L., Pirastru, M., Seddaiu, G., Awada, H., 2026. Sub-daily reconstruction of eddy-covariance energy fluxes under realistic contiguous outages: model benchmarking and energy-balance diagnostics. *Agric. For. Meteorol.* 389, 111438. https://doi.org/10.1016/j.agrformet.2026.111438
- Vekuri, H., et al., 2023. A widely-used eddy covariance gap-filling method creates systematic bias in carbon balance estimates. *Sci. Rep.* 13, 1720. https://doi.org/10.1038/s41598-023-28827-2
- Wutzler, T., et al., 2018. Basic and extensible post-processing of eddy covariance flux data with REddyProc. *Biogeosciences* 15, 5015–5030. https://doi.org/10.5194/bg-15-5015-2018
- Xiong, R., et al., 2020. On layer normalization in the Transformer architecture. *Proc. ICML (PMLR 119)*, 10524–10533. https://doi.org/10.48550/arXiv.2002.04745
- Yao, Z., et al., 2026. Transforming global water cycle observations via synergistic AI and remote sensing. *Science Advances*. https://doi.org/10.1126/sciadv.aef3610
- Yuan, K., et al., 2022. Causality guided machine learning model on wetland CH4 emissions across global wetlands. *Agric. For. Meteorol.* 324, 109115. https://doi.org/10.1016/j.agrformet.2022.109115
- Zhu, S., Clement, R., McCalmont, J., Davies, C.A., Hill, T., 2022. Stable gap-filling for longer eddy covariance data gaps: A globally validated machine-learning approach for carbon dioxide, water, and energy fluxes. *Agric. For. Meteorol.* 314, 108777. https://doi.org/10.1016/j.agrformet.2021.108777
- Zhu, S., et al., 2023. Gap-filling carbon dioxide, water, energy, and methane fluxes in challenging ecosystems: Comparing between methods, drivers, and gap-lengths. *Agric. For. Meteorol.* 332, 109365. https://doi.org/10.1016/j.agrformet.2023.109365
