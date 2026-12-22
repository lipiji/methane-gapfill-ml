# FluxBERT: Cross-site pretraining improves gap filling of wetland methane fluxes measured by eddy covariance

**[Author Names Placeholder]**<sup>a,*</sup>

<sup>a</sup> *[Author Affiliations Placeholder]*  
<sup>*</sup> *Corresponding author: [email placeholder]*  
*Target journal: Agricultural and Forest Meteorology*

---

## Highlights

- Cross-site pretraining across 24 external wetlands reduced FluxBERT gap-filling error at 15 of 17 benchmark sites.
- Adjusting only target-site flux mean and standard deviation lowered zero-shot error from 0.6382 to 0.3672 across 17 sites.
- Linear interpolation and MDS excelled at ≤6 h gaps, whereas FluxBERT led at 1–7 d outages (14 of 16 sites).
- Inside an identical 8-day window, FluxBERT filled all 986 7-day gaps where MDS filled 418 (42.4%).
- Soil and water-table variables improved gap filling only at sites with consistent, continuous subsurface records.

---

## Abstract

Eddy covariance measurements of wetland methane fluxes ($F_{\text{CH4}}$) frequently contain extended gaps caused by instrument outages, low turbulence, and quality-control screening, which limits single-site gap-filling models when local observations are sparse or seasonally incomplete. To quantify how much missing information can be transferred from other wetlands and which information still requires local measurement, we pretrained a bidirectional masked time-series model (FluxBERT) on contiguous gaps across 24 external unmanaged wetlands (87.8 site-years, >50 km from all evaluation towers) and evaluated it across the 17 benchmark FLUXNET-CH4 sites of Irvin et al. (2021) (86.1 site-years) under chronological, non-overlapping partitions. Holding model architecture and local training data identical, cross-site pretraining reduced normalized mean absolute error (NMAE) at 15 of 17 target sites, lowering the 17-site mean from 0.4347 to 0.3610 (median paired difference −0.0223; spatial-cluster Holm-adjusted *p* = 0.0117), and also outperformed 24-site pooled Random Forest (0.3994) and XGBoost (0.3959). Keeping pretrained parameters fixed and calibrating only two local statistics—the training-period flux mean and standard deviation—lowered zero-shot NMAE from 0.6382 to 0.3672 (improving 15 of 17 sites), whereas local fine-tuning further adapted to sites with distinct seasonal or inundation dynamics. Across gap durations, linear interpolation and marginal distribution sampling (MDS) produced lower errors at ≤6 h gaps, whereas FluxBERT outperformed linear interpolation at 14 of 16 sites on 1 d, 3 d, and 7 d gaps; within the same 8-day window, MDS filled 418 of 986 7-day gaps (42.4%) while FluxBERT filled all 986 (100%), with matched-gap errors of 0.363 and 0.359, respectively. Adding soil temperature, water table depth, and soil water content improved FluxBERT at 7 of 17 sites (mean NMAE 0.3610 to 0.3762), showing that subsurface predictors add value selectively depending on datum consistency and measurement continuity across training and gap periods.

**Keywords:** Eddy covariance; Wetland methane flux; Gap filling; Cross-site pretraining; FLUXNET-CH4; Soil and hydrological predictors

---

## 1. Introduction

Wetlands are the largest natural source of atmospheric methane ($\text{CH}_4$) and a primary driver of interannual variability in the global methane budget (Knox et al., 2019; Delwiche et al., 2021). Quantifying when wetland ecosystems emit most intensely, how fluxes respond to synoptic weather and water-table changes, and how cumulative seasonal totals evolve requires continuous time series of ecosystem-scale net methane exchange ($F_{\text{CH4}}$).

Wetland $F_{\text{CH4}}$ is controlled by coupled interactions among temperature, water table position, substrate availability, and vegetation-mediated transport and oxidation pathways (Yuan et al., 2022). Eddy covariance (EC) towers track these fluxes continuously at half-hourly resolution, yet power interruptions, sensor maintenance, optical contamination, low-turbulence ($u_*$) filtering, and quality-control screening routinely leave substantial gaps in wetland records. Short half-hourly gaps are tightly constrained by immediately adjacent observations, whereas multi-day outages can span entire synoptic weather transitions or post-rainfall water-table shifts.

Methodological syntheses across FLUXNET-CH4 have established machine learning as a widely used alternative to marginal distribution sampling (MDS; Reichstein et al., 2005; Wutzler et al., 2018) for wetland $F_{\text{CH4}}$ gap filling. Irvin et al. (2021) systematically compared MDS and four machine learning algorithms across 17 wetland sites, demonstrating the strong performance of tree ensembles alongside the site-level importance of environmental drivers (see also Dengel et al., 2013; Kim et al., 2020; Mahabbati et al., 2021; Lucas-Moffat et al., 2022). Subsequent multi-site comparisons across trace gases, predictors, and gap lengths showed that gap-filling behavior and duration thresholds established for $\text{CO}_2$ do not transfer directly to wetland $\text{CH}_4$ (Zhu et al., 2022, 2023; Vekuri et al., 2023; Tefera et al., 2026). Deep neural approaches have also been introduced for flux gap filling, including crop evapotranspiration reconstruction (Fine et al., 2022), masked time-series imputation (Du et al., 2023), and recent hydrological Transformer pretraining for remote-sensing upscaling (Yao et al., 2026; reviewed by Lucarini et al., 2024). Nevertheless, one practical question for wetland monitoring remains only partially quantified: when a tower has limited local observations, to what extent can measurements from other wetlands compensate for sparse local training records, and which properties must still be measured locally?

The temporal structure of an eddy covariance gap directly informs the choice of sequence-learning paradigm. Autoregressive models (such as GPT-style architectures) predict future steps strictly from preceding observations, whereas bidirectional masked models (such as BERT; Devlin et al., 2019) reconstruct a masked interior segment by drawing simultaneously on observations before and after the gap. Historical EC time series typically retain valid $F_{\text{CH4}}$ observations flanking both ends of a missing period together with continuous meteorological measurements. Motivated by this bidirectional gap geometry, we introduce FluxBERT, a masked sequence model pretrained on contiguous gaps across multiple external wetlands and transferred to target towers.

In this study, we address four objectives corresponding directly to our four experimental evaluations: (1) quantify the contribution of cross-site pretraining to wetland $F_{\text{CH4}}$ gap filling across 17 benchmark sites relative to identical single-site training and major comparator methods; (2) distinguish the roles of local emission-scale calibration and local parameter fine-tuning across varying levels of local data availability; (3) compare gap-filling error and fillable coverage across short to multi-day contiguous gaps; and (4) assess the site-dependent added value of soil temperature, water table depth, and soil water content under realistic differences in measurement completeness.

---

## 2. Materials and methods

The gap-filling task takes valid $F_{\text{CH4}}$ observations flanking both sides of a missing span together with continuous meteorological variables and cyclical time encodings inside a fixed time window, and outputs half-hourly $F_{\text{CH4}}$ estimates ($\text{nmol CH}_4\text{ m}^{-2}\text{ s}^{-1}$) across the missing interval.

### 2.1 Sites and observations

We evaluated all 17 target sites assembled by Irvin et al. (2021) from the FLUXNET-CH4 Community Product (Delwiche et al., 2021), encompassing boreal and temperate peatlands (fens and bogs), freshwater marshes, a seasonally flooded tropical swamp (BR-Npw), and two managed rice paddies (US-Twt and JP-Mse). Each target site provided at least one calendar year of half-hourly eddy covariance observations and comprehensive meteorological records; valid half-hours, record spans, and missing rates were recomputed consistently under our unified processing pipeline, totaling 86.1 site-years, 1,508,434 half-hourly rows, 560,093 valid $F_{\text{CH4}}$ observations, and 312,681 valid training-segment observations (site inventory in Table S1). Following Irvin et al. (2021), FI-Sii and FI-Si2—which carry an erroneous mangrove label in upstream FLUXNET-CH4 metadata—were treated as boreal Siikaneva peatlands (fen and bog, respectively).

From the remaining FLUXNET-CH4 archive, we selected 24 independent external source wetlands (87.8 site-years, 1,537,470 half-hourly rows, 398,170 valid $F_{\text{CH4}}$ observations, and 224,720 valid training half-hours; Table S1). Source sites were required to be unmanaged non-rice natural wetlands licensed under CC-BY-4.0, located more than 50 km from every target tower (minimum separation 57.2 km, between US-EDN and US-Myb), and to contain at least 2,000 valid training-segment $F_{\text{CH4}}$ observations and sufficient validation gap support. The 24 source sites span wet tundra (9), swamp (4), fen (3), marsh (3), salt marsh (3), bog (1, DE-SfN), and mangrove (1, HK-MPM), with heterogeneous subsurface instrumentation (only 9 of 24 source sites recorded water table depth, covering 21.2% of source training rows). Retaining these partially incomplete external sites directly tests whether heterogeneous wetland records contribute transferable information for gap filling.

### 2.2 Predictors and data partitioning

Two nested predictor sets were evaluated. The baseline set includes four widely measured meteorological drivers—air temperature (`TA_F`), incoming shortwave radiation (`SW_IN_F`), wind speed (`WS_F`), and atmospheric pressure (`PA_F`)—alongside binary availability indicators for each driver and four cyclical time-of-year and time-of-day encodings ($\sin/\cos$ of annual and diurnal phase), avoiding non-stationary timestamp indices. The extended set adds soil temperature (`TS`), water table depth (`WTD`), and soil water content (`SWC`), together with binary availability masks that allow models to distinguish an absent sensor from a true zero value. Under the FLUXNET-CH4 convention, positive WTD denotes water above the soil surface and negative values denote water below the surface. Prior to extended-set experiments, physical consistency checks against non-freezing rainfall events and seasonal air-temperature cycles identified inverted WTD signs at FI-Sii, FI-Si2, and source site DE-Hte (corrected by sign reversal) and a six-month seasonal phase inversion in TS at source site US-Atq (excluded from the verified mapping; details in Table S1).

Each site record (verified 30-min spacing; missing values coded as NaN) was partitioned chronologically without shuffling into four contiguous segments (Fig. 1c): training/fit (first 60%), validation/selection (next 15%) for early stopping and hyperparameter tuning, an independent interval-calibration segment (next 10%) reserved strictly for conformal prediction intervals (reported in Supporting Information), and a held-out test segment (final 15%). All predictor and target normalizations used training-segment statistics exclusively, and every input window lay entirely within its assigned segment so that no context observations crossed segment boundaries. Importantly, the local flux scale calibration evaluated in Section 3.2 uses only the training-segment flux mean and standard deviation ($\mu_s, \sigma_s$) and is completely separate from the 10% interval-calibration segment.

### 2.3 FluxBERT framework

Figure 1 illustrates the bidirectional gap-reconstruction problem and cross-site transfer workflow. Inside each 8-day (384 half-hour) context window, meteorological forcing and time cycles are supplied across the window while observed $F_{\text{CH4}}$ values flank a central missing span (Fig. 1a). Natural missingness already present in the field record is distinguished visually and numerically from the experimentally masked gap so that models neither receive withheld ground truth nor compute errors on unobserved steps.

![Fig. 1](figures/fig01_framework.png)

**Fig. 1.** Conceptual overview of FluxBERT. (a) Bidirectional contiguous-gap reconstruction inside an 8-day (384 half-hour) context window showing continuous meteorological forcing, observed flanking $F_{\text{CH4}}$, natural missingness (excluded from training and evaluation), experimentally masked gaps, and FluxBERT reconstruction. (b) External pretraining across 24 unmanaged natural wetlands (>50 km from target sites) and three target-site adaptation pathways (0% direct transfer, 0% local scale calibration, and local fine-tuning). (c) Chronological 60%/15%/10%/15% partitioning per target site with all context windows confined strictly within each segment.

During cross-site pretraining across the 24 external wetlands, contiguous spans within observed training periods are masked and FluxBERT is trained with bidirectional self-attention to reconstruct the masked half-hourly flux series using both flanking observations and meteorological trajectories (Fig. 1b). Training minimizes masked mean squared error strictly over experimentally masked steps that possess valid observed $F_{\text{CH4}}$ ($M$), ignoring naturally missing timestamps:

$$L(\theta) = \frac{1}{|M|} \sum_{i \in M} \left(\hat{y}_{\text{norm}, i} - y_{\text{norm}, i}\right)^2 \qquad (1)$$

where $y_{\text{norm}, i} = (y_i - \mu_y)/\sigma_y$ denotes standardized flux and $\hat{y}_{\text{norm}, i}$ is the corresponding model estimate inverted back to physical units via $\hat{y}_i = \hat{y}_{\text{norm}, i}\sigma_y + \mu_y$. Complete network architecture and optimization settings are provided in Table S1.

When applying the single pretrained model to a target wetland, we evaluate three pathways (Fig. 1b): (1) **0% Direct**, applying frozen pretrained parameters with the pooled source flux mean and standard deviation ($\mu_{\text{pool}} = 71.07$, $\sigma_{\text{pool}} = 216.27\text{ nmol m}^{-2}\text{ s}^{-1}$); (2) **0% Calibrated**, keeping pretrained parameters frozen while replacing only the flux normalization statistics with the target site's training-period mean and standard deviation ($\mu_s, \sigma_s$); and (3) **Local fine-tuning**, continuing parameter updates on 10%, 25%, 50%, or 100% of stratified observed target training days. Comparing the second and third pathways separates the contribution of local emission magnitude from local temporal dynamics.

### 2.4 Experimental design and evaluation

We compared FluxBERT against four families of gap-filling methods evaluated on identical chronological partitions and masked test scenes: (i) boundary **linear interpolation** and official **REddyProc MDS** (Wutzler et al., 2018), where MDS operated strictly within each scene's identical 8-day visible context window (external boundaries padded as missing and unfilled gaps recorded explicitly as coverage loss); (ii) **single-site pointwise machine learning** following Irvin et al. (2021)—Random Forest (RF), XGBoost, and multilayer perceptron (MLP)—trained solely on instantaneous predictors without flanking flux context; (iii) **boundary-aware and cross-site tree ensembles**—single-site RF and XGBoost augmented with nearest left/right visible flux values, distances, and availability indicators, plus **Cross-site RF** and **Cross-site XGBoost** trained jointly on the same 24 external wetlands and target site; and (iv) **sequence models**—single-site SAITS (Du et al., 2023), a cross-site pretrained bidirectional LSTM (**Pretrained BiLSTM**) sharing FluxBERT's exact inputs and 8-day window, and an identical-architecture **FluxBERT w/o pretraining** trained solely on each target site.

To evaluate performance across gap lengths, artificial contiguous gaps of 0.5 h (1 step), 6 h (12 steps), 1 d (48 steps), 3 d (144 steps), and 7 d (336 steps) were centered within 8-day windows in the test segment across three fixed random seeds (101, 202, 303), scoring strictly on masked positions with valid observed $F_{\text{CH4}}$ (requiring ≥25% observed truth within each gap). For local data-efficiency tests (Section 3.2), 10%, 25%, and 50% of observed training days were sampled with seasonal stratification while keeping the test gaps strictly unchanged. An extended 14-day gap experiment (30-day window; 13 target sites and 22 source sites meeting segment-length requirements) as well as 12 h and 18 h crossover checks and empirical outage sampling are summarized in Section 3.3 and detailed in Supporting Information (Fig. S1).

The primary accuracy metric is normalized mean absolute error ($\text{NMAE} = \text{MAE}/\sigma_{s,\text{fit}}$), where MAE is divided by each site's fixed training-segment $F_{\text{CH4}}$ standard deviation so errors are comparable across wetlands spanning two orders of magnitude in flux intensity (lower is better). Metrics were first averaged within each site and then averaged equally across sites. We additionally report fillable coverage (proportion of test gaps successfully filled), matched-gap error on gaps filled by competing methods, and paired site-level contrasts. Because geographically proximate towers are not statistically independent (e.g., FI-Sii and FI-Si2 lie 0.5 km apart; four California Delta towers lie within 0.6–10 km), the 17 targets were grouped into 12 spatial clusters (>50 km separation) for two-sided Wilcoxon signed-rank tests with Holm multiplicity correction (additional leave-one-site-out and bootstrap confidence intervals are provided in Table S2).

---

## 3. Results

### 3.1 Overall gap-filling performance across 17 wetland sites

Table 1 and Figure 2 summarize baseline gap-filling accuracy across the 17 benchmark wetlands. Traditional linear interpolation achieved a 17-site mean NMAE of 0.3882. Single-site pointwise models using instantaneous meteorology alone yielded higher errors (Random Forest 0.6195, XGBoost 0.6148, MLP 0.6384), while providing nearest left and right boundary flux values reduced single-site tree errors to 0.5067 (RF) and 0.5346 (XGBoost). Jointly training boundary-aware trees on the 24 external wetlands plus the target site further lowered error to 0.3994 (Cross-site RF) and 0.3959 (Cross-site XGBoost). Among sequence models, single-site SAITS averaged 0.5114, whereas Pretrained BiLSTM reached 0.3535, slightly below FluxBERT's 17-site mean of 0.3610 (paired difference not significant; Table S2). Official REddyProc MDS yielded a lower nominal average (0.3254*), but MDS only scored gaps it could fill and left 57.6% of 7-day gaps unfilled; matched-gap accuracy and fillable coverage are evaluated directly in Section 3.3.

**Table 1.** Baseline gap-filling NMAE across all 17 benchmark wetland sites (lower is better). Methods are listed in rows, with the controlled single-site vs. cross-site pretrained FluxBERT comparison placed in the final two adjacent rows. Panel A shows the first nine sites alphabetically; Panel B shows the remaining eight sites together with the 17-site mean and the 16-site mean excluding 1-year JP-Mse.

*Panel A (Sites BR-Npw to SE-Deg)*

| Method / Setting | BR-Npw | CA-SCB | FI-Lom | FI-Si2 | FI-Sii | JP-BBY | JP-Mse | NZ-Kop | SE-Deg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear interpolation | 0.150 | 0.367 | 0.202 | 0.363 | 0.244 | 0.395 | 0.242 | 0.410 | 0.209 |
| MDS (REddyProc)* | 0.115 | 0.353 | 0.178 | 0.232 | 0.207 | 0.404 | 0.171 | 0.332 | 0.224 |
| Random Forest (single-site) | 0.164 | 0.475 | 0.310 | 0.346 | 0.493 | 0.599 | 2.269 | 0.392 | 0.444 |
| XGBoost (single-site) | 0.182 | 0.467 | 0.312 | 0.315 | 0.487 | 0.558 | 2.176 | 0.388 | 0.432 |
| Random Forest (+boundaries) | 0.170 | 0.426 | 0.225 | 0.332 | 0.327 | 0.465 | 1.930 | 0.349 | 0.283 |
| XGBoost (+boundaries) | 0.161 | 0.439 | 0.230 | 0.296 | 0.376 | 0.441 | 2.448 | 0.357 | 0.273 |
| Cross-site RF (+boundaries) | 0.179 | 0.391 | 0.203 | 0.294 | 0.256 | 0.398 | 0.597 | 0.345 | 0.236 |
| Cross-site XGB (+boundaries) | 0.174 | 0.384 | 0.196 | 0.290 | 0.260 | 0.400 | 0.583 | 0.342 | 0.240 |
| SAITS (single-site) | 0.201 | 0.615 | 0.408 | 0.248 | 0.457 | 0.482 | 0.314 | 0.429 | 0.387 |
| Pretrained BiLSTM | 0.131 | 0.336 | 0.225 | 0.274 | 0.236 | 0.381 | 0.236 | 0.380 | 0.245 |
| **FluxBERT w/o pretraining** | 0.133 | 0.464 | 0.236 | 0.280 | 0.357 | 0.435 | 1.104 | 0.342 | 0.260 |
| **FluxBERT (pretrained)** | **0.138** | **0.391** | **0.208** | **0.252** | **0.264** | **0.371** | **0.316** | **0.330** | **0.258** |

*Panel B (Sites US-Los to US-WPT and Site Means)*

| Method / Setting | US-Los | US-Myb | US-OWC | US-Tw1 | US-Tw4 | US-Twt | US-Uaf | US-WPT | 17-Site Mean | 16-Site Mean† |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear interpolation | 0.724 | 0.255 | 0.534 | 0.294 | 0.580 | 0.479 | 0.908 | 0.242 | 0.3882 | 0.3974 |
| MDS (REddyProc)* | 0.570 | 0.206 | 0.469 | 0.201 | 0.452 | 0.393 | 0.781 | 0.242 | 0.3254* | 0.3350* |
| Random Forest (single-site) | 0.615 | 0.641 | 0.489 | 0.546 | 1.001 | 0.732 | 0.732 | 0.283 | 0.6195 | 0.5164 |
| XGBoost (single-site) | 0.622 | 0.670 | 0.507 | 0.555 | 0.998 | 0.756 | 0.731 | 0.294 | 0.6148 | 0.5172 |
| Random Forest (+boundaries) | 0.584 | 0.367 | 0.583 | 0.306 | 0.786 | 0.491 | 0.730 | 0.260 | 0.5067 | 0.4178 |
| XGBoost (+boundaries) | 0.606 | 0.373 | 0.502 | 0.302 | 0.800 | 0.484 | 0.736 | 0.265 | 0.5346 | 0.4150 |
| Cross-site RF (+boundaries) | 0.547 | 0.332 | 0.516 | 0.300 | 0.747 | 0.477 | 0.722 | 0.252 | 0.3994 | 0.3870 |
| Cross-site XGB (+boundaries) | 0.579 | 0.333 | 0.502 | 0.283 | 0.721 | 0.473 | 0.729 | 0.241 | 0.3959 | 0.3842 |
| SAITS (single-site) | 0.634 | 0.600 | 0.497 | 0.572 | 1.035 | 0.721 | 0.741 | 0.355 | 0.5114 | 0.5238 |
| Pretrained BiLSTM | 0.539 | 0.268 | 0.476 | 0.267 | 0.582 | 0.452 | 0.726 | 0.257 | 0.3535 | 0.3609 |
| **FluxBERT w/o pretraining** | 0.580 | 0.307 | 0.524 | 0.265 | 0.640 | 0.456 | 0.738 | 0.267 | 0.4347 | 0.3928 |
| **FluxBERT (pretrained)** | **0.538** | **0.264** | **0.507** | **0.247** | **0.642** | **0.439** | **0.728** | **0.245** | **0.3610** | **0.3638** |

*\*MDS evaluates only fillable gaps (42.4% coverage at 7 d inside the 8-day window); matched-gap comparisons are given in Section 3.3. †16-site mean excludes 1-year JP-Mse.*

The most direct test of cross-site pretraining compares the final two rows of Table 1, where model architecture and local training data are held identical and only prior learning from the 24 external wetlands differs. Cross-site pretraining lowered NMAE at 15 of 17 sites, reducing the 17-site mean by 16.9% from 0.4347 to 0.3610 (median paired difference −0.0223; Fig. 2a). Grouping proximate towers into 12 spatial clusters and applying Holm multiplicity correction confirmed statistical significance (*p* = 0.0117). Only two sites showed slight increases after pretraining (US-Tw4 +0.0025; BR-Npw +0.0049). Under equal access to the 24 external sites and local data, FluxBERT also outperformed Cross-site RF at 12 of 17 sites (0.3610 vs. 0.3994, *p* = 0.0056) and Cross-site XGBoost at 11 of 17 sites (0.3610 vs. 0.3959, *p* = 0.0202; Fig. 2b, Table S2).

![Fig. 2](figures/fig02_pretraining_gain.png)

**Fig. 2.** Overall gap-filling accuracy and site-level contribution of cross-site pretraining. (a) Paired site-level difference $\Delta\text{NMAE} = \text{FluxBERT} - \text{FluxBERT w/o pretraining}$ across all 17 target sites (15 of 17 improved; JP-Mse off-scale at −0.788). (b) 17-site mean NMAE (bars) and 16-site mean excluding JP-Mse (diamonds) across comparator families in Table 1, with the controlled single-site vs. pretrained FluxBERT comparison shaded at the bottom.

Contrasting the two managed rice paddies—neither of which was represented in the natural-wetland pretraining pool—illustrates how strongly the magnitude of improvement varied across sites. At JP-Mse, which had only one year of measurements and met primary gap-support criteria only on the shorter gap lengths (0.5 h to 1 d), cross-site pretraining lowered NMAE from 1.1045 to 0.3161. At US-Twt, which spanned 8.3 years, error decreased more modestly from 0.4555 to 0.4393. Removing JP-Mse still left 14 of 16 sites improved, with the 16-site mean decreasing from 0.3928 to 0.3638 (leave-one-site-out sensitivity in Table S2). Ecological and sampling reasons for this contrast are examined in Section 4.1.

### 3.2 Transfer performance under varying levels of local data availability

Keeping the pretrained FluxBERT parameters completely frozen and replacing only the pooled source flux mean and standard deviation with each target site's training-period statistics reduced 17-site mean NMAE from 0.6382 (0% Direct) to 0.3672 (0% Calibrated), improving 15 of 17 sites (Table 2; Fig. 3a). Excluding the extreme low-flux permafrost bog US-Uaf ($\mu_s = 2.07$, $\sigma_s = 4.50\text{ nmol m}^{-2}\text{ s}^{-1}$), where direct source scaling caused severe mismatch (NMAE = 3.2527), local scale calibration still lowered the 16-site mean from 0.4748 to 0.3443. Under identical frozen-weight local scale calibration, FluxBERT (0.3672) outperformed frozen Pretrained BiLSTM (0.3855, 10 of 17 sites) and frozen 24-site RF/XGBoost (0.4660/0.4676, 17 of 17 sites).

Subsampling observed local training days across seasons from 10% to 25% and 50% progressively reduced fine-tuned FluxBERT error from 0.4084 to 0.3756 and 0.3576, closely matching the 100% fine-tuned error of 0.3610 (Table 2; Fig. 3a). Note that 0% Calibrated draws its two scale statistics from the full target training period, whereas the 10%–50% fine-tuning curves estimate target scale solely from the retained subset of days; accordingly, Figure 3a separates the two zero-update regimes from the stratified fine-tuning curves starting at 10%. Relative to training FluxBERT from scratch on the same reduced local records (0.5372 at 10%, 0.4845 at 25%, 0.4637 at 50%), cross-site pretraining reduced error by 22.5%–24.0% across all subsampled regimes, and fine-tuning with 25% of local days (0.3756) already produced lower mean error than 100%-data Cross-site RF (0.3994) and XGBoost (0.3959).

**Table 2.** Site-by-site test NMAE of FluxBERT across six local data-availability settings evaluated on identical held-out test gaps. Both 0% settings keep pretrained parameters fixed; 10%–100% fine-tune parameters using seasonally stratified subsets of observed local training days.

| Site | 0% Direct | 0% Calibrated* | 10% Fine-Tune | 25% Fine-Tune | 50% Fine-Tune | 100% Fine-Tune |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BR-Npw | 0.3674 | 0.2279 | 0.1351 | 0.1318 | 0.1320 | 0.1384 |
| CA-SCB | 0.4999 | 0.3471 | 0.3497 | 0.4033 | 0.3664 | 0.3914 |
| FI-Lom | 0.3325 | 0.2094 | 0.2754 | 0.2433 | 0.2316 | 0.2077 |
| FI-Si2 | 0.2678 | 0.2430 | 0.3109 | 0.2419 | 0.2434 | 0.2515 |
| FI-Sii | 0.3611 | 0.2264 | 0.2959 | 0.3039 | 0.2338 | 0.2642 |
| JP-BBY | 0.4585 | 0.3868 | 0.3971 | 0.4340 | 0.4145 | 0.3705 |
| JP-Mse | 0.4262 | 0.3070 | 0.4046 | 0.1728 | 0.2742 | 0.3161 |
| NZ-Kop | 0.7604 | 0.3682 | 0.3770 | 0.3896 | 0.3519 | 0.3295 |
| SE-Deg | 0.5088 | 0.2220 | 0.2538 | 0.3056 | 0.2673 | 0.2575 |
| US-Los | 0.6980 | 0.5251 | 0.5693 | 0.5709 | 0.5310 | 0.5381 |
| US-Myb | 0.2783 | 0.2794 | 0.2599 | 0.2432 | 0.2583 | 0.2642 |
| US-OWC | 0.6646 | 0.4901 | 0.7439 | 0.5897 | 0.5225 | 0.5072 |
| US-Tw1 | 0.3876 | 0.3195 | 0.3039 | 0.2658 | 0.2373 | 0.2469 |
| US-Tw4 | 0.6740 | 0.5709 | 0.6510 | 0.6489 | 0.5860 | 0.6421 |
| US-Twt | 0.6473 | 0.5028 | 0.5829 | 0.4670 | 0.4664 | 0.4393 |
| US-Uaf | 3.2527 | 0.7331 | 0.7431 | 0.7341 | 0.7244 | 0.7281 |
| US-WPT | 0.2650 | 0.2836 | 0.2889 | 0.2392 | 0.2385 | 0.2450 |
| **17-Site Mean** | **0.6382** | **0.3672** | **0.4084** | **0.3756** | **0.3576** | **0.3610** |

*\*0% Calibrated uses the full target training-segment mean and standard deviation without updating model weights, whereas 10%–100% estimate target scale strictly from the retained local training days.*

Although 0% Calibrated (0.3672) and 100% Fine-Tune (0.3610) yielded very similar 17-site averages, inspecting individual towers revealed contrasting local responses (Fig. 3b). Local fine-tuning reduced error at 9 sites and increased error at 8 sites. Specifically, fine-tuning produced substantial gains at sites whose seasonal or management regimes diverged from the temperate/boreal source pool—such as tropical swamp BR-Npw (0.2279 to 0.1384), marsh US-Tw1 (0.3195 to 0.2469), and managed rice paddy US-Twt (0.5028 to 0.4393)—whereas error increased at several sites already well matched by the frozen model, notably US-Tw4 (0.5709 to 0.6421) and CA-SCB (0.3471 to 0.3914).

![Fig. 3](figures/fig03_local_data_transfer.png)

**Fig. 3.** Transfer performance across local data availability. (a) Comparison separating zero-update scale calibration (left band: 0% Direct vs. 0% Calibrated using full training-segment $\mu, \sigma$) from seasonally stratified local fine-tuning curves (10%–100% of observed training days, right band). (b) Site-level change from 0% Calibrated to 100% Fine-Tuned across all 17 sites (9 improved, 8 higher), illustrating site heterogeneity beneath similar overall means.

### 3.3 Performance by gap duration

Comparing contiguous gap lengths across the 16 sites scorable on all five durations (excluding 1-year JP-Mse) revealed a clear transition between sub-daily and multi-day gaps (Table 3; Fig. 4a). At 0.5 h and 6 h, linear interpolation achieved lower 16-site mean NMAE (0.2841 and 0.3418) than FluxBERT (0.3574 and 0.3540). By 1 d, however, linear interpolation error rose sharply to 0.4462 and remained elevated at 3 d (0.4577) and 7 d (0.4570), whereas FluxBERT maintained nearly flat error across 1 d (0.3679), 3 d (0.3619), and 7 d (0.3780), outperforming linear interpolation at 14 of 16 sites at 1 d, 3 d, and 7 d. Pretrained BiLSTM closely tracked FluxBERT at 6 h–1 d (0.3433–0.3671) before showing higher error than FluxBERT at 3 d (0.3724) and 7 d (0.3924).

**Table 3.** Mean NMAE across five contiguous gap durations (0.5 h to 7 d) inside an 8-day window for the 16 sites scorable at all five durations, alongside matched-gap comparison with REddyProc MDS across all 17 sites.

| Method | 0.5 h | 6 h | 1 d | 3 d | 7 d |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *16-site equal-site mean (100% fillable coverage)* | | | | | |
| Linear interpolation | **0.2841** | **0.3418** | 0.4462 | 0.4577 | 0.4570 |
| Cross-site RF (+boundaries) | 0.3484 | 0.3735 | 0.3991 | 0.3994 | 0.4148 |
| Cross-site XGB (+boundaries) | 0.3330 | 0.3681 | 0.3995 | 0.4041 | 0.4165 |
| Pretrained BiLSTM | 0.3292 | 0.3433 | **0.3671** | 0.3724 | 0.3924 |
| FluxBERT w/o pretraining | 0.3961 | 0.3837 | 0.3963 | 0.3876 | 0.4003 |
| **FluxBERT (pretrained)** | 0.3574 | 0.3540 | 0.3679 | **0.3619** | **0.3780** |
| *Matched-gap comparison (all 17 sites, identical 8-day window)* | | | | | |
| MDS fillable coverage (gaps filled / total) | 99.8% (1629/1632) | 99.1% (1617/1632) | 98.5% (1547/1570) | 92.9% (1304/1403) | **42.4% (418/986)** |
| Linear interpolation (matched gaps) | **0.2763** | 0.3360 | 0.4449 | 0.4518 | 0.4076 |
| MDS (REddyProc, matched gaps) | 0.3090 | **0.3335** | **0.3497** | 0.3638 | 0.3625 |
| **FluxBERT (matched gaps)** | 0.3546 | 0.3518 | 0.3650 | **0.3614** | **0.3586** |

Evaluating linear interpolation, REddyProc MDS, and FluxBERT strictly on mutually filled gaps within the identical 8-day visible window clarified the practical trade-off between accuracy and fillable coverage (Table 3; Fig. 4b). MDS filled 98.5%–99.8% of gaps at 0.5 h–1 d and achieved the lowest matched-gap error at 6 h (0.3335) and 1 d (0.3497). At 3 d, MDS coverage declined to 92.9% (1,304 of 1,403 gaps) and FluxBERT edged ahead on matched gaps (0.3614 vs. 0.3638). At 7 d, MDS filled only 418 of 986 gaps (42.4%), whereas FluxBERT filled all 986 gaps (100%); even on the 418 gaps that both methods filled, FluxBERT averaged slightly lower error than MDS (0.3586 vs. 0.3625).

![Fig. 4](figures/fig04_gap_duration_mds.png)

**Fig. 4.** Gap-filling accuracy and fillable coverage across contiguous gap durations. (a) Mean NMAE from 0.5 h to 7 d across the 16 sites scorable on all five durations, showing the transition from linear interpolation at ≤6 h to FluxBERT at 1–7 d. (b) Official REddyProc MDS fillable coverage (red curve, right axis) and matched-gap NMAE for linear interpolation, MDS, and FluxBERT inside the identical 8-day visible window.

In the extended 14-day gap experiment (30-day context window; 13 target sites and 22 source sites meeting segment-length requirements), the multi-day pattern persisted: FluxBERT outperformed linear interpolation at 11 of 13 sites on 14-day gaps (mean NMAE 0.3710 vs. 0.4652). Fine-grained 12 h and 18 h crossover checks (showing crossover between 6 h and 12 h), complete 14-day curves, and empirical outage weighting results are provided in Figure S1.

### 3.4 Site-dependent contributions of soil and hydrological predictors to methane flux gap filling

Subsurface predictor availability differed markedly between the external source pool and target sites as well as between local training and test periods (Table 4; Fig. 5a). Only 9 of the 24 external source wetlands measured water table depth, resulting in training-period coverage of 54.3% for soil temperature, 21.2% for water table depth, and 26.9% for soil water content across source sites. By contrast, all 17 target sites recorded water table depth and soil temperature, with mean training-period coverage of 76.2% (TS), 74.1% (WTD), and 20.2% (SWC). Even among target sites possessing the same sensor type, continuous measurement coverage varied widely from training to test periods.

**Table 4.** Training-segment coverage of soil and hydrological predictors across the 24 external source sites and 17 target sites, and resulting 17-site mean NMAE before (Baseline) and after (Extended) adding TS, WTD, and SWC jointly.

| Predictor coverage (training segment) | Soil temperature (TS) | Water table depth (WTD) | Soil water content (SWC) |
| :--- | :---: | :---: | :---: |
| 24 external source sites (9 with WTD) | 54.3% | 21.2% | 26.9% |
| 17 target sites (17 with TS and WTD) | 76.2% | 74.1% | 20.2% |

| Model (17-site mean NMAE) | Baseline meteorology | Extended (+TS, WTD, SWC) | Change (Extended − Baseline) | Sites improved |
| :--- | :---: | :---: | :---: | :---: |
| **FluxBERT (pretrained)** | **0.3610** | **0.3762** | **+0.0152** | 7 / 17 |
| Cross-site RF (+boundaries) | 0.3994 | 0.4391 | +0.0397 | 5 / 17 |
| Cross-site XGB (+boundaries) | 0.3959 | 0.4449 | +0.0489 | 3 / 17 |
| FluxBERT w/o pretraining | 0.4347 | 0.4759 | +0.0412 | 5 / 17 |
| Single-site RF (+boundaries) | 0.5067 | 0.5681 | +0.0614 | 5 / 17 |
| Single-site RF (Irvin baseline) | 0.6195 | 0.6484 | +0.0289 | 10 / 17 |

Adding soil temperature, water table depth, and soil water content together shifted the 17-site mean FluxBERT NMAE from 0.3610 to 0.3762 (+0.0152), improving 7 of 17 sites (Table 4). Because the three subsurface variables were introduced jointly, this experiment evaluates the combined suite rather than individual sensors. Every nonlinear comparator experienced a larger average error increase under the extended suite (+0.0289 to +0.0634), and baseline FluxBERT using meteorology alone (0.3610) maintained lower error than every competing model supplied with subsurface variables (0.4391–0.6533).

![Fig. 5](figures/fig05_soil_hydro_sites.png)

**Fig. 5.** Relationship between subsurface measurement completeness and FluxBERT gap-filling response across all 17 target sites. (a) Soil temperature (TS) and water table depth (WTD) availability (%) in the 24-source pretraining pool (top reference row) and in each target site's training and test segments. (b) Corresponding site-level change in FluxBERT NMAE after adding TS, WTD, and SWC (7 of 17 sites improved).

Aligning site-level availability with error changes highlights two contrasting site groups (Fig. 5). Among the 16 sites scorable across all five gap lengths, only the two Finnish boreal peatlands—FI-Si2 (−0.030) and FI-Sii (−0.025), where physical sign checks had corrected inverted WTD records—improved consistently at every gap duration from 0.5 h to 7 d, alongside modest improvements at CA-SCB (−0.013), US-Twt (−0.009), and SE-Deg (−0.005). Conversely, the largest error increases occurred either where subsurface records shifted abruptly between training and test periods—such as JP-Mse (+0.056, where WTD availability dropped from 51% in training to 0% in testing) and US-OWC (+0.031, where TS availability jumped from 10% to 70%)—or at restored marsh US-Myb (+0.127), where error rose despite complete test-period WTD coverage.

---

## 4. Discussion

### 4.1 Cross-site learning from incomplete wetland records

Previous multi-site methane gap-filling syntheses prioritized towers with long, nearly complete records to ensure fair within-site comparisons (Irvin et al., 2021; Delwiche et al., 2021). Our results show that partially incomplete wetland records excluded from standard single-site benchmarks still hold substantial operational value when pooled for cross-site pretraining. The 24 external wetlands contributed 224,720 valid training half-hours across diverse climates and wetland types, exposing FluxBERT to synoptic weather transitions and seasonal flux trajectories that any single tower may sample sparsely. Because cross-site pretraining improved 15 of 17 target sites over an identical single-site model—and outperformed 24-site pooled Random Forest and XGBoost given the same external sites and boundary flux inputs—the benefit reflects both expanded multi-site data coverage and bidirectional sequence representation.

The two managed rice paddies (JP-Mse and US-Twt) illustrate that priors learned exclusively from unmanaged natural wetlands can still transfer usefully once adapted locally, while highlighting three factors that govern gain magnitude. At JP-Mse, the single-year record severely limited single-site training, causing catastrophic seasonal extrapolation error without pretraining (1.1045) that cross-site initialization reduced to 0.3161. At US-Twt, 8.3 years of local observations already constrained the single-site model well (0.4555), leaving a smaller margin for pretraining gain (0.4393). Furthermore, artificial irrigation and drainage cycles distinguish rice paddies from natural peatlands and marshes, and JP-Mse was scorable only on 0.5 h–1 d gaps; interpreting cross-site gains therefore requires considering record length, management regime, and scorable gap durations jointly.

### 4.2 Local flux scaling

The two local statistics adjusted in the 0% Calibrated pathway carry direct ecological meaning: the site mean ($\mu_s$) reflects baseline methane source strength regulated by substrate quality, peat type, and mean inundation state, whereas the standard deviation ($\sigma_s$) reflects the amplitude of seasonal and synoptic variability. Replacing only these two scalars while holding all pretrained parameters fixed lowered 17-site error from 0.6382 to 0.3672 (a 2×2 decomposition in Fig. S2a confirms that mean and standard deviation must be calibrated jointly to avoid input-scale distortion at extreme low-flux sites such as US-Uaf). Ecologically, this finding supports a clear interpretation: wetlands across contrasting climates share partially transferable normalized temporal dynamics—such as diurnal cycling, short-term meteorological responses, and gap-boundary relaxation—whereas absolute emission magnitude remains strongly site-specific.

For wetland monitoring networks, this distinction separates two practical situations: towers with sparse but multi-season local measurements versus newly deployed towers lacking seasonal coverage. Where observations already span representative growing-season and non-growing-season hydrological states, local scale calibration or modest local fine-tuning (25%–50% of local training days) recovers nearly all achievable accuracy. Conversely, where local records miss entire seasons or inundation regimes, sample estimates of $\mu_s$ and $\sigma_s$ may be biased; practitioners should first verify seasonal and hydrological representativeness before applying scale calibration, and determining the minimal observational duration needed to stabilize local scale estimates remains an important subject for future field-oriented study.

### 4.3 Multi-day gaps require continuous meteorological context

Immediately flanking $F_{\text{CH4}}$ measurements strongly constrain short gaps (≤6 h), explaining why simple linear interpolation and MDS perform best over sub-daily intervals. Once an outage spans across diurnal cycles and synoptic weather passages, however, similar flux values at the start and end of a gap can bracket markedly different radiation, air temperature, and plant-transport conditions. An auxiliary meteorological permutation test shuffling whole calendar days within each season while keeping flanking fluxes intact increased FluxBERT error across all five gap durations (+0.035 to +0.053; Fig. S2b), confirming that the model actively relies on continuous meteorological trajectories rather than boundary smoothing alone.

These results support a pragmatic, duration-dependent gap-filling strategy. For short gaps (≤6 h), adjacent-observation methods such as linear interpolation or MDS remain simple, transparent, and highly accurate. For multi-day outages (1–7 d and up to 14 d; Fig. S1), practitioners should evaluate both fillable coverage and matched-gap error jointly rather than relying on nominal averages over partial subsets. Here, REddyProc MDS's coverage drop to 42.4% at 7 d is explicitly scoped to the identical 8-day information window enforced across all methods; wider MDS search windows increase fill rates at the expense of seasonal locality (Wutzler et al., 2018; Vekuri et al., 2023). Within a uniform local window, cross-site pretrained sequence models maintain 100% fillable coverage with competitive or lower matched-gap error.

### 4.4 Hydrological information and site-specific verification

Water table position regulates soil aeration and shifts the balance between anaerobic methanogenesis and aerobic methane oxidation, making subsurface hydrology a fundamental control on wetland $F_{\text{CH4}}$ (Yuan et al., 2022; Zhu et al., 2023). Yet adding soil temperature, water table depth, and soil water content together improved FluxBERT at only 7 of 17 sites. Two observational factors explain this result. First, meteorological variables and flanking $F_{\text{CH4}}$ observations already capture a substantial share of seasonal and synoptic co-variation, while sparse water-table coverage across the 24 source towers (21.2%) restricts how reliably cross-site pretraining can learn generalizable hydrological sensitivities. Second, site-level contrasts between FI-Sii/FI-Si2 and US-Myb demonstrate that subsurface predictors only help when sensor measurements remain consistent across training and test periods: FI-Sii and FI-Si2 improved across every gap length once datum signs were physically verified, whereas JP-Mse suffered a test-period WTD sensor dropout (51% to 0%) and US-Myb underwent multi-year hydrological drift in a restored marsh.

Consequently, soil and water-table variables should not be added blindly across multi-site wetland networks. Before incorporating subsurface predictors into a gap-filling workflow, site PIs should verify water-table reference datum and sign conventions (e.g., against rainfall responses), check sensor continuity, and inspect coverage shifts between training periods and target outages. Where continuous, verified subsurface sensors are unavailable, baseline cross-site pretrained FluxBERT provides robust compensation—and warm-season water-table-stratified diagnostics confirm that baseline FluxBERT preserves within-site temperature–water-table flux contrasts more faithfully than competing full-coverage machine learning baselines (Fig. S3a).

### 4.5 High emissions and cumulative uncertainty

Two physical and observational limitations bound the interpretation of these results. First, during held-out half-hours reaching or exceeding each site's training-period 90th percentile ($P_{90}$), FluxBERT systematically underestimated peak fluxes with a 17-site mean relative attenuation of −45.1%—a limitation shared across all competing methods (−42.8% to −62.9%; Fig. S3b). This attenuation describes high-emission periods specifically and reflects episodic ebullition or pressure-triggered methane pulses that are not uniquely determined by smooth half-hourly meteorology. Second, complete uninterrupted reference observations spanning multi-day outages are scarce in field eddy covariance records, and our evaluation focuses on artificial gaps inside held-out segments rather than unobserved full-year totals (independent conformal prediction intervals are summarized in Fig. S3c). Validating seasonal and annual cumulative $\text{CH}_4$ budgets—particularly under extreme emission episodes or winter shutdowns longer than 14 days—requires dedicated observational benchmarks.

---

## 5. Conclusions

Cross-site pretraining across 24 external unmanaged wetlands consistently improves bidirectional Transformer gap filling of eddy covariance wetland $F_{\text{CH4}}$, reducing error at 15 of 17 benchmark sites relative to single-site training and outperforming cross-site pooled tree ensembles. Separating transfer components shows that adjusting only local flux mean and standard deviation accounts for most of the zero-shot gain, while local fine-tuning further adapts to sites with distinct seasonal or management dynamics. In practice, gap-filling methods should be selected by gap duration—using linear interpolation or MDS for short gaps (≤6 h) and cross-site pretrained FluxBERT for multi-day outages (1–7 d and beyond)—and soil or hydrological predictors should be included selectively only after verifying datum consistency and continuous coverage across training and gap periods.

---

## Data and Code Availability

All target and external source eddy covariance records are publicly available from the FLUXNET-CH4 Community Product (Delwiche et al., 2021; CC-BY-4.0 sites only). Frozen experiment configurations, site-exclusion logs, verified predictor mappings (`configs/afm/feature_map_verified.csv`), source code, and result tables are archived at `[Repository / Zenodo DOI placeholder]`.

## Acknowledgements

We gratefully acknowledge the principal investigators and site teams of the FLUXNET-CH4 network for sharing open-access eddy covariance measurements under CC-BY-4.0 licenses (`[Complete 41-site DOI and PI acknowledgement list placeholder]`). This work was supported by `[Funding agencies and grant numbers placeholder]`.

---

## References

- Delwiche, K.B., Knox, S.H., Malhotra, A., Fluet-Chouinard, E., McNicol, G., Feron, S., et al., 2021. FLUXNET-CH4: a global, multi-ecosystem dataset and analysis of methane seasonality from freshwater wetlands. *Earth Syst. Sci. Data* 13, 3607–3689. https://doi.org/10.5194/essd-13-3607-2021
- Dengel, S., Zona, D., Sachs, T., Aurela, M., Jammet, M., Parmentier, F.J.W., Wille, C., Oberbauer, S.F., 2013. Testing the applicability of neural networks as a gap-filling method using $\text{CH}_4$ flux data from high latitude wetlands. *Biogeosciences* 10, 8185–8200. https://doi.org/10.5194/bg-10-8185-2013
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K., 2019. BERT: Pre-training of deep bidirectional transformers for language understanding. *Proc. NAACL-HLT*, 4171–4186. https://doi.org/10.18653/v1/N19-1423
- Du, W., Côté, D., Liu, Y., 2023. SAITS: Self-Attention-based Imputation for Time Series. *Expert Syst. Appl.* 219, 119619. https://doi.org/10.1016/j.eswa.2023.119619
- Fine, L., Richard, A., Tanny, J., Pradalier, C., Rosa, R., Rozenstein, O., 2022. Introducing state-of-the-art deep learning technique for gap-filling of eddy covariance crop evapotranspiration data. *Water* 14(5), 763. https://doi.org/10.3390/w14050763
- Irvin, J., Zhou, S., McNicol, G., Lu, F., Liu, V., Fluet-Chouinard, E., et al., 2021. Gap-filling eddy covariance methane fluxes: Comparison of machine learning model predictions and uncertainties at FLUXNET-CH4 wetlands. *Agric. For. Meteorol.* 308–309, 108528. https://doi.org/10.1016/j.agrformet.2021.108528
- Kim, Y., Johnson, M.S., Knox, S.H., Black, T.A., Dalmagro, H.J., Kang, M., Kim, J., Baldocchi, D., 2020. Gap-filling approaches for eddy covariance methane fluxes: A comparison of three machine learning algorithms and a traditional method with principal component analysis. *Glob. Chang. Biol.* 26, 1499–1518. https://doi.org/10.1111/gcb.14845
- Knox, S.H., Jackson, R.B., Poulter, B., McNicol, G., Fluet-Chouinard, E., Zhang, Z., et al., 2019. FLUXNET-CH4 synthesis activity: Objectives, observations, and future directions. *Bull. Am. Meteorol. Soc.* 100, 2607–2632. https://doi.org/10.1175/BAMS-D-18-0268.1
- Lucas-Moffat, A.M., Schrader, F., Herbst, M., Brümmer, C., 2022. Multiple gap-filling for eddy covariance datasets. *Agric. For. Meteorol.* 325, 109114. https://doi.org/10.1016/j.agrformet.2022.109114
- Lucarini, A., Lo Cascio, M., Marras, S., Sirca, C., Spano, D., 2024. Artificial intelligence and Eddy covariance: A review. *Sci. Total Environ.* 950, 175406. https://doi.org/10.1016/j.scitotenv.2024.175406
- Mahabbati, A., Beringer, J., Leopold, M., McHugh, I., Cleverly, J., Isaac, P., Izady, A., 2021. A comparison of gap-filling algorithms for eddy covariance fluxes and their drivers. *Geosci. Instrum. Method. Data Syst.* 10, 123–140. https://doi.org/10.5194/gi-10-123-2021
- Reichstein, M., Falge, E., Baldocchi, D., Papale, D., Aubinet, M., Berbigier, P., et al., 2005. On the separation of net ecosystem exchange into assimilation and ecosystem respiration: review and improved algorithm. *Glob. Chang. Biol.* 11, 1424–1439. https://doi.org/10.1111/j.1365-2486.2005.001002.x
- Tefera, M.L., Pirastru, M., Seddaiu, G., Awada, H., 2026. Sub-daily reconstruction of eddy-covariance energy fluxes under realistic contiguous outages: model benchmarking and energy-balance diagnostics. *Agric. For. Meteorol.* 389, 111438. https://doi.org/10.1016/j.agrformet.2026.111438
- Vekuri, H., Tuovinen, J.-P., Kulmala, L., Papale, D., Kolari, P., Aurela, M., Laurila, T., Liski, J., Lohila, A., 2023. A widely-used eddy covariance gap-filling method creates systematic bias in carbon balance estimates. *Sci. Rep.* 13, 1720. https://doi.org/10.1038/s41598-023-28827-2
- Wutzler, T., Lucas-Moffat, A., Migliavacca, M., Knauer, J., Sickel, K., Šigut, L., Menzer, O., Reichstein, M., 2018. Basic and extensible post-processing of eddy covariance flux data with REddyProc. *Biogeosciences* 15, 5015–5030. https://doi.org/10.5194/bg-15-5015-2018
- Yao, Z., et al., 2026. Transforming global water cycle observations via synergistic AI and remote sensing. *Science Advances*. https://doi.org/10.1126/sciadv.aef3610
- Yuan, K., Li, F., McNicol, G., Chen, M., Hoyt, A., Knox, S., Riley, W.J., Jackson, R., Zhu, Q., 2022. Causality guided machine learning model on wetland $\text{CH}_4$ emissions across global wetlands. *Agric. For. Meteorol.* 324, 109115. https://doi.org/10.1016/j.agrformet.2022.109115
- Zhu, S., Clement, R., McCalmont, J., Davies, C.A., Hill, T., 2022. Stable gap-filling for longer eddy covariance data gaps: A globally validated machine-learning approach for carbon dioxide, water, and energy fluxes. *Agric. For. Meteorol.* 314, 108777. https://doi.org/10.1016/j.agrformet.2021.108777
- Zhu, S., McCalmont, J., Cardenas, L.M., Cunliffe, A.M., Olde, L., Signori-Müller, C., Litvak, M.E., Hill, T., 2023. Gap-filling carbon dioxide, water, energy, and methane fluxes in challenging ecosystems: Comparing between methods, drivers, and gap-lengths. *Agric. For. Meteorol.* 332, 109365. https://doi.org/10.1016/j.agrformet.2023.109365
