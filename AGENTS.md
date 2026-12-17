# AGENTS.md — FluxBERT 论文决策记录、实验规范与写作核查清单

> 本文档为本项目（`methane-gapfill-ml`）面向 AI 助手与开发者的权威备忘，记录 **FluxBERT 第一篇论文** 的范围边界、冻结实验协议、已修复隐患、Discussion 亮点以及服务器跑完后的验收与写作核查清单。任何后续实验改动、结果审计或论文撰稿均须先核对本文件。

---

## 1. 论文定位与分篇边界

- **第一篇论文（当前主线）**：只写 **FluxBERT**（双向掩码时序 Transformer + 跨湿地预训练）。
  - 核心问题：*跨湿地预训练能否学习可迁移的甲烷通量时序规律，在严格零样本与少样本（本地数据效率）条件下提升填补精度，并在不同连续缺口尺度与变量条件下明确其收益边界？*
  - **不包含** FluxGPT / FluxCausal（旧代码里的因果注意力不是真正递归自回归生成）；**FluxGPT + LLM 明确留给第二篇论文**。
- **最终论文数字唯一来源**：`fluxgapfill/experiments/`（`--protocol external`）冻结协议及 `configs/afm/fluxbert_*.json`。
  - **禁止**把旧脚本（`step01~04`、`data/results/test.csv`、旧 Word 报告 `report/FluxBERT_FluxGPT_*.docx`）的随机切分/旧口径数字拼接进新论文表格。
  - `fluxgapfill/models/` 中新增的 `bert2*` 与 `*_c` 仅作为原 CLI 兼容保留，不作为本篇主协议。

---

## 2. 冻结实验协议与实测数据规模

| 维度 | 冻结设定与已核验事实 |
|---|---|
| **目标站点（17 站）** | 完全沿用 Irvin et al. (2021) 17 站（`data/<SiteID>/raw.csv`，与 `data/FLUXNET_CH4/` 中对应 ZIP 一致）：共 **86.1 站年**、1,508,434 行、560,093 条有效 FCH₄、fit 段 312,681 条。 |
| **目标站属性核查** | `US-Twt`、`JP-Mse` 为管理性稻田（`Rice`，文中须如实标注，不得统称为“自然/非管理湿地”）；`FI-Sii`、`FI-Si2` 在 FLUXNET-CH4 原始元数据中存在误标（北纬 61.8° 标为 `MANGROVE`），程序保留 `metadata_warnings.csv` 审计记录，论文中如实说明其为芬兰 Siikaneva 泥炭地。 |
| **预训练源站池（24 站）** | 来自 `data/FLUXNET_CH4/`：严格排除 17 目标站（`target_or_excluded`）、距任一目标站 `< 50 km` 站点（`near_target`，如 `US-BZB/BZF/Sne/Srr/Tw5`）、非湿地（`Upland/Drained/Lake`）、管理性稻田（`IT-Cas/KR-CRK/PH-RiF`）、非 CC-BY-4.0 站点（`RU-Vrk/SE-St1`）及观测不足站。最终 **24 个独立非管理自然湿地源站**：**87.8 站年**、1,537,470 行、398,170 条有效 FCH₄、fit 段 224,720 条；最近目标站距离 **57.2 km（>50 km）**。 |
| **源站生态型构成** | `Wet tundra: 9`, `Swamp: 4`, `Fen: 3`, `Salt marsh: 3`, `Marsh: 3`, `Bog: 1` (`DE-SfN`), `Mangrove: 1` (`HK-MPM`)。 |
| **为什么用 24 外部源站（1 个统一模型）而非 17 折 LOSO** | 1) 契合“构建单个可复用跨湿地预训练 FluxBERT”的初衷；2) 严格外部源-目标分离（`Independent external source-to-target transfer`），零重合且避开目标站内部近邻抱团（`US-Tw1/Tw4/Twt/Myb` 相距 0.6–10 km、`FI-Sii/Si2` 相距 0.5 km）；3) 源站池统一，站点级统计推断无重叠池偏差；4) 算力省 17 倍（3 种子仅预训练 3 次而非 51 次）。**条件性备选**：仅在正式结果发现某生态型（如 Bog）因源站稀缺表现不足时，再补一项按 50 km 聚类的 Leave-Cluster-Out 敏感性实验。 |
| **两组预测变量（不设第三组）** | Group 1 `baseline`：`TA_F, SW_IN_F, WS_F, PA_F` + 缺失指示位 + 年/日周期 sin/cos（共 12 维，严格对应 Irvin Baseline，不含 `VPD_F`）。<br>Group 2 `baseline_soil_hydro`：Group 1 + 经人工核验的 `TS, WTD, SWC`（待核对 `configs/afm/feature_map_draft.csv` 存为 `feature_map_verified.csv`）。取消 `Temporal-only`、`Knox`、`All`。 |
| **数据切分与种子** | 按时间顺序 **fit 60% / selection 15% / calibration 10% / test 15%**；固定 3 个随机种子 `[101, 202, 303]`；测试段不参与训练、标准化、早停或区间标定。 |
| **四大核心实验 + 规模消融** | - **Exp 1（100% 基准对比）**：`linear`, `xgb`, `xgb_anchor`, `saits`（可选）, `bert_scratch`, `bert_pretrained`。<br>- **Exp 2（Zero-Shot 迁移）**：`bert_zeroshot`（严格零样本：仅用源站池 `source_y_stats.json` 均值/标准差做输入输出归一化，目标站 FCH₄ 零参与）vs `bert_zeroshot_cal`（无微调，仅用目标站 fit 尺度校准）。<br>- **Exp 3（Few-Shot 数据效率）**：目标站 fit 段 **10% / 25% / 50% / 100%**（`stratified_observed_days` 按有观测天数时间分层抽样），自动通过 `--source-run-id` 复用 Exp 1 的 24 源站预训练权重。<br>- **Exp 4（14 天连续缺口）**：窗口 1440 步（30 天），缺口 `[1, 12, 48, 144, 336, 672]`（0.5h–14d）；实测 22 个源站、13/17 目标站满足 14 天主统计支持（≥5 缺口/种子），`unsupported_splits = 0`。30 天缺口因需 60 天窗口且仅 10 站达标，本轮不做。<br>- **标准 BERT 规模层级（Pre-LN + GELU）**：**主模型 FluxBERT-6L**（`L=6, d=768, h=12, ff=3072`, **42.85M**）用于 Exp 1–4；Scaling 消融对比 **FluxBERT-12L**（标准 BERT-Base：`L=12, d=768, h=12, ff=3072`, **85.37M**）与 **FluxBERT-24L**（标准 BERT-Large：`L=24, d=1024, h=16, ff=4096`, **302.87M**）。 |
| **训练收敛与加速** | `warmup_cosine`（6L/12L/24L 对应 300/400/500 步 warmup，lr `2e-4 / 1.5e-4 / 1e-4`，余弦衰减至 `0.05*lr`）+ Pre-LN (`norm_first=True`) + GELU + 早停（`patience_validations=10`, `min_steps=1000`）+ `source_steps=8000`, `target_steps=4000` + CUDA AMP (`bfloat16`/`fp16` 兼容) + 训练完成后自动清理大体积 `last.pt`（保留 `best.pt`）；自动生成 `convergence_audit.csv`。 |
| **评价与统计口径** | 主指标 `NMAE`（统一除以目标站 fit 段 `y_std`），同时报 `MAE`, `RMSE`, `Bias`, `R²`（`r2_pooled`）；不确定度独立在 10% calibration 段拟合，报 `point_coverage`, `block_covered`, `width`, `interval_score`；缺口记录 `left_anchor_steps`, `right_anchor_steps`, `anchor_sides`, `truth_fraction`；以 **17 个站点**为统计单位，报站点配对差、95% Bootstrap CI、50 km 空间聚类敏感性、Wilcoxon + Holm（`F1`–`F8`）。 |

---

## 3. 论文写作与 Discussion 必备亮点（防遗漏）

在撰写 Results / Discussion 时，重点围绕以下 **7 个高价值科学讨论点** 展开，确保每条都有数据表或图支撑：

1. **为什么 FluxBERT 有效（信息控制后的结构优势）**
   - 明确区分“邻近通量锚点信息”与“双向序列建模能力”：通过对比 `xgb`（无锚点）→ `xgb_anchor`（给左右最近锚点与距离）→ `linear`（纯插值）→ `saits` → `bert_scratch` / `bert_pretrained`，把审稿人最容易攻击的“信息不对等”直接转化为核心论据。
2. **Few-Shot 本地数据效率（整篇论文核心卖点，Fig. 5）**
   - 量化 `NMAE_scratch - NMAE_pretrained` 在 10% / 25% / 50% / 100% 本地数据下的变化曲线：重点展示新建通量塔仅用 10%–25% 本地数据时，跨站预训练能挽回多少精度损失（或相当于节约多少本地观测时间）。
3. **严格 Zero-Shot vs 目标站尺度校准（拆解“尺度漂移”与“时序规律迁移”，Fig. 4）**
   - 对比 `bert_zeroshot`（源站全局尺度）与 `bert_zeroshot_cal`（仅校准目标站均值/方差，不更新网络权重）：
     - 二者差距直接量化**跨湿地通量量级差异（flux magnitude shift）**对零样本部署的制约；
     - `bert_zeroshot_cal` 与 `bert_scratch` 的差距则反映**预训练学到的相对时序动力学（日循环、气象响应、缺口前后形态）**本身的可迁移性。
4. **负迁移与生态型覆盖度归因（顶刊级 Discussion 亮点）**
   - 结合冻结源站构成（`Wet tundra 9 / Swamp 4 / Fen 3 / Salt marsh 3 / Marsh 3 / Bog 1 / Mangrove 1`），系统分析 17 个目标站中预训练收益高低甚至负迁移的生态学原因：
     - 源站丰富的类型（Fen / Marsh）vs 源站稀缺的类型（**Bog 仅 1 个源站 `DE-SfN`**，目标站却有 4 个 Bog）；
     - 域外管理型站点（**稻田 `US-Twt`、`JP-Mse`** 的人工灌排水节律）与热带季节性泛滥湿地（`BR-Npw`）为何迁移受限；
     - 检验站点观测缺失率、通量变异系数、季节分布与迁移收益的关系（不凭排名主观臆测）。
5. **缺口时间尺度边界与锚点距离衰减（Fig. 7）**
   - 利用 0.5h → 6h → 1d → 3d → 7d → 14d 曲线 + `left_anchor_steps` / `right_anchor_steps` 诊断：
     - 说明极短缺口（0.5h–6h）下线性插值已很强，FluxBERT 与预训练的真正战场在中长缺口（1d–14d）；
     - 诚实界定“两侧锚点信息衰减到什么时长后，模型退化为依赖气象驱动，以及预训练在 7–14 天长缺口下是否仍能提供额外稳健性”。
6. **物理可解释性补充图（强烈建议结果出来后补画 1 张）**
   - 选取 1–2 个典型 1d/7d 缺口案例，绘制 FluxBERT 对历史/未来各时间步的注意力权重或预测曲线对比，直观展示模型同时利用“缺口边界锚点”与“24 小时（48 步）日循环周期”，消除地学审稿人对深度学习黑盒的顾虑。
7. **模型规模敏感性（Scaling 消融）与成本透明披露**
   - 汇报 `6L (42.8M) / 12L (85.4M) / 24L (302.9M)` 的参数量、预训练/微调步数、GPU 耗时与精度拐点，说明在当前 40+ 站数据量级下标准宽度 6L/12L/24L 的缩放行为与过拟合边界；同时诚实披露 `Pretrained` 额外使用了 24 个外部源站与预训练算力。
8. **诚实的范围界定与局限性（主动堵死审稿人退稿理由）**
   - 明确不声称年度真实碳预算精度（`complete_integrated_error` 仅在整段缺口全程有真值时计算，部分真值单列为 `observed_support_integrated_error`）；
   - 不涵盖 30 天以上缺口、跨季节/冷季专项；
   - 独立 conformal 区间受时间自相关与分布漂移影响，不保证理论精确覆盖率；
   - 如实报告 `US-Twt`/`JP-Mse` 稻田属性及 `FI-Sii`/`FI-Si2` 原始元数据 `MANGROVE` 标注异常。

---

## 4. 已修复的重大 Bug 与绝对不能复发的历史坑

1. **旧 `all` 变量组泄漏时间索引**：旧 `add_all_predictors` 未排除 `TIMESTAMP_END` 和 `year`，导致树模型靠时间戳插值；本协议仅用 `baseline` 与 `baseline_soil_hydro`，彻底规避。
2. **旧 `get_temporal_predictors` 的 `delta` 随输入表首行漂移**：本协议改用纯周期 sin/cos + 相对时间步编码，彻底规避。
3. **测试集内标定（in-test calibration）**：旧 `test.py` 在同一测试集上拟合并报覆盖率；本协议严格独立使用 10% `calibration` 段并报 `interval_score`。
4. **`pr²` 误称决定系数 `R²`**：旧稿把 Pearson $r^2$ 写成 `predictive R²`；本协议统一报 `NMAE / MAE / RMSE / Bias / r2_pooled`。
5. **Transformer 训练未收敛**：旧稿 420 条曲线中 163 条在最后记录点仍为最低验证误差（原 `network.py` 是恒定学习率 + 1000 步无早停）；现已改为 `warmup_cosine` + 早停 + 4000/8000 步 + `convergence_audit.csv`。
6. **旧 `EnsembleModel` 混入残留 `model6–10.pkl`**：外部协议按 manifest 任务网格精确加载，绝不 glob 扫描目录。
7. **Windows → Linux `.sh` 换行符事故**：已配置 `.gitattributes` 强制 `*.sh` 为 LF。

---

## 5. 实验后验收与投稿前核查清单（后续检查用）

### A. 服务器跑完后必查（实验遗漏检查）
- [x] `target_sites.csv`（17 站）、`source_sites.csv`（24 站；14 天实验 22 站）、`site_exclusion_log.csv`、`unsupported_splits.csv`（0 行）完整冻结（Baseline 全量 8 Run 已验收，`docs/FLUXBERT_RESULTS_AUDIT_REPORT.md`）；
- [x] 所有 run 的 `convergence_audit.csv`：`best_at_last_eval == 0 / 726 (0.0%)`，早停率 `722 / 726 (99.4%)`；
- [x] `metrics_by_site.csv`、`metrics_by_gap.csv`、`metrics_by_scene.csv`、`paired_contrasts.csv`、`intervals_by_scene.csv` 全部无 NaN 或缺失模型；
- [x] Exp 3 的 `10% / 25% / 50%` 均复用同一份 `EXP12` 预训练权重（153 个任务 `initialization_checkpoint_sha256` 逐位一致）；
- [x] `saits` 已完整运行（`paper_results/fluxbert_exp1_saits_baseline_v1`）；
- [ ] **Group 2（`Baseline + Soil/Hydrology`）待服务器运行**：已完成全量 45 站物理核验并冻结 `configs/afm/feature_map_verified.csv`（修正 `FI-Sii`/`FI-Si2`/`DE-Hte` WTD 倒置、`US-Atq` TS 6 个月相位倒置），并在 `fluxbert_exp1_2_soil.json` 中同步纳入全部核心基线（`linear`, `rf`, `rf_anchor`, `xgb`, `xgb_anchor`, `xgb_anchor_pooled`, `rf_anchor_zeroshot_cal`, `rf_anchor_pooled`, `bert_scratch`, `bert_zeroshot`, `bert_zeroshot_cal`, `bert_pretrained`）。服务器执行 `bash run_fluxbert_paper.sh soil` 即可跑完 Group 2。
- [ ] **审稿人补充基线（待服务器运行）**：已新增 3 套独立附加配置（复用同一冻结协议与 17 站/24 源站，不重跑已有 8 Run）：
  - `extra_ml`（纯 CPU，`fluxbert_extra_ml_baselines.json`）：`rf`、`rf_anchor`（500 树 E01 搜索空间）、`mlp`（Irvin 2021 ANN）、`xgb_anchor_zeroshot_cal` & `rf_anchor_zeroshot_cal`（24 源站零样本校准）、`xgb_anchor_pooled` & `rf_anchor_pooled`（24 源站 + 目标站跨站联合训练，正面拆解“数据量 vs Transformer 架构”贡献）；
  - `bilstm`（单卡 GPU，`fluxbert_extra_bilstm.json`）：`bilstm_scratch` / `bilstm_zeroshot_cal` / `bilstm_pretrained`（4L-768, 14.50M，同布局跨站预训练循环网络对照）；
  - `mds`（纯 CPU + R/`REddyProc`，`fluxbert_extra_mds.json`）：官方 `REddyProc` MDS 行业标准基线。
- [ ] **AFM 零重训物理与统计诊断套件（E00–E07，待服务器运行）**：已实现 `fluxgapfill/experiments/afm_diagnostics.py` 与 `run_afm_diagnostics.py`（入口 `bash run_fluxbert_paper.sh afm_diag`），零重训一键产出 E00 隐藏标签置乱泄漏检测与数据预算表、E02 高/低水位×气温响应曲线保真度 + P90 峰值衰减 + 缺口中央 1/3 误差、E03 2×2 尺度分解（A/B/C/D/E）、E04 同季节整日气象置换、E05 连续 7/30/90/180 日历日新站验证、E06 12h/18h 拐点与真实经验缺口分布（三口径加权）、E07 10,000 次 Bootstrap 总表与逐站留一敏感性。

### B. 论文写作必查（写作遗漏检查）
- [ ] 核实全文不再残留旧 Word 稿（`pr² = 0.698 / 0.363`、`all` 组 `0.760 / 0.790`、测试内标定、FluxGPT）数字与说法；
- [ ] 核实所有 7 张主图齐备（Fig. 1 站点分布与筛选流程、Fig. 2 FluxBERT 架构与连续缺口掩码、Fig. 3 Exp 1 多模型基准对比、Fig. 4 Exp 2 严格 Zero-Shot 与 Target-Scale 对比、Fig. 5 Exp 3 数据效率学习曲线、Fig. 6 Baseline vs Soil/Hydrology 增量、Fig. 7 缺口长度 0.5h–14d 曲线 + 可选注意力可解释性图）；
- [ ] 核实作者、单位、基金、致谢（FLUXNET-CH4 数据政策 CC-BY-4.0 与站点 PI 致谢）、代码与数据可用性声明已替换占位符；
- [ ] 核实整理可复现补充材料包：最终配置 JSON、站点筛选日志、`feature_map_verified.csv`、随机种子、软件版本（`training_environment.json`）与 `convergence_audit.csv`。

---

## 6. 关键文件与运行入口速查

- **服务器 `tmux` 一键总脚本**：`run_fluxbert_paper.sh`（默认 `bash run_fluxbert_paper.sh` 顺序执行预检 → 自检 → 冻结校验 → Exp 1+2 → Exp 3 → Exp 4 → SAITS → Scaling → Soil → 汇总）
- **详细运行手册**：`docs/FLUXBERT_PAPER_RUNBOOK.md`
- **配置文件目录**：`configs/afm/fluxbert_*.json`、`configs/afm/feature_map_draft.csv`
- **核心代码**：`fluxgapfill/experiments/{config,data,scenes,network,baselines,runner,evaluation,report}.py`、`fluxgapfill/models/transformer.py`、`run_afm.py`
- **自动化测试**：`tests/test_fluxbert_paper.py`（全量 `pytest tests` 81/81 通过）
