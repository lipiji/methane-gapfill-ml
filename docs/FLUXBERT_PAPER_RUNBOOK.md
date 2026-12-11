# FluxBERT 论文实验执行手册（外部源站冻结协议）

对应实验任务方案：模型比较（Exp 1）、跨站点零样本迁移（Exp 2）、本地数据效率 few-shot（Exp 3）、不同连续缺口长度含 14 天（Exp 4）及规模消融（Scaling）。全部聚焦 **FluxBERT**，不含 FluxGPT/FluxCausal。

---

## 1. 冻结边界与口径

| 项目 | 冻结设置 |
|---|---|
| 目标站点 | Irvin et al. (2021) 17 站；`US-Twt`/`JP-Mse` 为稻田（如实报告）；`FI-Sii`/`FI-Si2` 原始元数据误标 `MANGROVE`，在 `metadata_warnings.csv` 中保留审计记录，文中按芬兰 Siikaneva 泥炭地如实说明 |
| 源站点 | `data/FLUXNET_CH4/` 中非管理性自然湿地（**已排除 `Rice`**、`Upland`、`Drained`、`Lake`、非 CCBY4.0 及距任一目标站 `< 50 km` 站点），共 **24 个独立自然湿地源站**；所有产物固化在 `target_sites.csv`、`source_sites.csv`、`site_exclusion_log.csv` |
| 变量组 | Group 1：`baseline`（`TA_F, SW_IN_F, WS_F, PA_F` + 缺失指示位 + 年/日周期 sin/cos）；Group 2：`baseline_soil_hydro`（Group 1 + 人工核验 `TS, WTD, SWC`） |
| 数据切分 | 按时间顺序 60% fit / 15% selection / 10% calibration / 15% test；测试集不参与训练、早停或标定 |
| 随机种子 | `[101, 202, 303]`；数据效率抽样采用 `stratified_observed_days`（按有观测天数时间分层抽样，保证跨季节覆盖） |
| 收敛与加速 | `warmup_cosine` 学习率调度（200 步 warmup）+ 早停（`patience_validations=10`，`min_steps=1000`）+ `source_steps=8000` / `target_steps=4000` + CUDA AMP (`bfloat16`)；自动输出 `convergence_audit.csv` |
| 零样本口径 | `bert_zeroshot`（严格零样本：仅用源站池 FCH₄ 均值/标准差做输入输出归一化，目标站 FCH₄ 零参与）；`bert_zeroshot_cal`（目标站尺度校准：无参数微调，仅用目标站 fit 段均值/标准差归一化） |
| 评价指标 | NMAE（主指标）、MAE、RMSE、Bias、R²（`r2_pooled`）、站点级宏平均与配对 Bootstrap/Cluster Bootstrap + Wilcoxon/Holm；不确定度报告 `block_covered`、`point_coverage`、`width`、`interval_score`；缺口记录 `left_anchor_steps`、`right_anchor_steps`、`truth_fraction` |

---

## 2. 配置文件一览（`configs/afm/`）

| 配置文件 | 对应实验 | 说明 |
|---|---|---|
| `fluxbert_smoke.json` | 本地 CPU 冒烟 | 2 目标站 × 2 源站，快速验证全链路 |
| `fluxbert_exp1_2_baseline.json` | **Exp 1 + Exp 2** | 100% 本地数据对比（`linear, xgb, xgb_anchor, bert_scratch, bert_zeroshot, bert_zeroshot_cal, bert_pretrained`） |
| `fluxbert_exp1_saits.json` | Exp 1（SAITS） | 需服务器安装 `pypots`（`requirements-afm-optional.txt`） |
| `fluxbert_exp3_frac10.json` | **Exp 3 (10%)** | 自动复用 `exp1_2` 的 24 源站预训练权重（`source_run_id`），省去重复预训练 |
| `fluxbert_exp3_frac25.json` | **Exp 3 (25%)** | 同上 |
| `fluxbert_exp3_frac50.json` | **Exp 3 (50%)** | 同上（100% 直接取自 `exp1_2`） |
| `fluxbert_exp4_14d.json` | **Exp 4 (14 天)** | 窗口 1440 步（30 天），缺口 `[1, 12, 48, 144, 336, 672]`（0.5h–14d），开启 CUDA AMP |
| `fluxbert_scaling_12l.json` / `24l.json` | 规模消融 | 标准 BERT-Base（12L, d=768, 85.4M）与 BERT-Large（24L, d=1024, 302.9M），对照主模型 FluxBERT-6L（6L, d=768, 42.8M） |
| `fluxbert_exp1_2_soil.json` | Group 2 | `baseline_soil_hydro`，需先人工核验 `configs/afm/feature_map_verified.csv` |

---

## 3. 服务器操作步骤（tmux 一键全流程，无需 nohup）

```bash
cd /data/pjli/workspace/jiaxing/methane-gapfill-ml
git pull

# 启动 tmux 会话并一键跑完全部步骤（实时输出 + 自动写入 logs/fluxbert_all_*.log）
tmux new -s fluxbert
bash run_fluxbert_paper.sh
```

说明：
- 默认 `bash run_fluxbert_paper.sh`（等同 `bash run_fluxbert_paper.sh all`）按顺序自动执行：
  1. 环境与 GPU 预检（`nvidia-smi` + PyTorch CUDA/bf16 检查）；
  2. 核心单元测试（`pytest tests/test_fluxbert_paper.py`）；
  3. 17 目标站 + 24 非管理性自然湿地源站冻结校验；
  4. **Exp 1 + Exp 2**（100% 基准对比 + 严格 Zero-Shot + Target-Scale）；
  5. **Exp 3**（Few-Shot 10% / 25% / 50%，自动通过 `--source-run-id` 复用 Exp 12 的 24 源站预训练权重）；
  6. **Exp 4**（14 天缺口，30 天窗口 = 1440 步，CUDA AMP）；
  7. **SAITS**（检测到 `pypots` 自动跑，未安装则自动跳过不中断）；
  8. **规模消融**（FluxBERT-12L 85.4M + FluxBERT-24L 302.9M，均开启 Pre-LN + GELU + bf16 AMP）；
  9. **Group 2 Soil/Hydrology**（检测到 `configs/afm/feature_map_verified.csv` 自动跑，否则提示跳过）；
  10. **自动汇总**各 run 的 `convergence_audit.csv` 与 `metrics_by_site.csv`。
- 离开 tmux 保持后台运行：`Ctrl+b` 然后按 `d`；重新进入：`tmux attach -t fluxbert`。
- 中断续跑：在 tmux 里重新执行 `bash run_fluxbert_paper.sh` 即可，已完成的 `sources/` 和 `tasks/` 按 SHA-256 自动跳过。
- 常用环境变量覆盖示例：
  - 指定 GPU：`CUDA_VISIBLE_DEVICES=0 bash run_fluxbert_paper.sh`
  - 只跑核心 Exp 1+2+3+4（先跳过 Scaling）：`RUN_SCALING=0 bash run_fluxbert_paper.sh`
  - 单独跑某一阶段：`bash run_fluxbert_paper.sh [check|exp12|exp3|exp4|saits|scaling|soil|smoke]`

### 步骤 3：验收检查清单
每个 run 完成后检查输出目录：
1. `convergence_audit.csv`：确认 `best_at_last_eval == True` 的比例接近 0（若仍有较多未收敛，说明还需加大 `target_steps`/`source_steps`）。
2. `metrics_by_site.csv`、`metrics_by_gap.csv`、`paired_contrasts.csv`：核对 `F1`、`F5_zeroshot`、`F6_scratch`、`F7_long_gap` 统计结果。
3. `intervals_by_scene.csv`：核对 `point_coverage`、`block_covered`、`width`、`interval_score`。
4. `REPORT.txt` 与 `figures/`：检查所有自动出图与摘要。
