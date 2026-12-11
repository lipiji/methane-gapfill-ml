# FluxBERT v2：本地冒烟 → 服务器正式训练

适用范围：只涉及 `bert2*`（FluxBERT v2）和 `*_c`（清洁特征基线）。旧的 `bert/gpt/lasso/ann/rf/xgb`、旧模型目录和 `data/results/test.csv` 都不会被改动，也不影响服务器上正在跑的 `run_afm.py`。

## 1. 这次改了什么

| 类别 | 改动 | 位置 |
|---|---|---|
| bug | `all` 变量组不再包含 `TIMESTAMP_END`、`year`（只对 `*_c` 和 `bert2*` 生效） | `predictors/process.py`, `models/base.py` |
| bug | 时间趋势列 `delta` 改用全局原点 2000-01-01，不再依赖每张表的第一行 | 同上 |
| bug | `test` 的 train/valid 评估原来只保留最后一折，现在对所有折取均值 | `test/test.py` |
| bug | `predictors`/`predictors_paths` 条件 `and` 改为 `or` | `test.py`, `gapfill.py` |
| bug | 集成只加载 `model1..n_train`，忽略残留的 `model6-10.pkl` | `models/ensemble.py` |
| 优化 | 测试时只预测一次（原来两次），新增独立标定指标 `*_crossfit` | `test/test.py` |
| 优化 | `bert2`：用 valid 集做早停（和推理条件一致）、每折独立种子、缺失标记通道、快速遮挡采样、可选 Huber 损失 | `models/transformer.py` |
| 优化 | `gapfill --full_anchors True`：填补时把 raw.csv 里全部观测当上下文（不需要重训） | `gapfill/gapfill.py` |
| 工具 | `--model_kwargs` 覆盖 FluxBERT 超参；`--results_tag` 结果另存 | `train/train.py`, `test/test.py` |

## 2. 模型名（缩放预设）

| 名称 | d_model | 头数 | 层数 | FF | 窗口 | lr |
|---|---|---|---|---|---|---|
| `bert2_s` | 64 | 4 | 2 | 128 | 64 | 5e-4 |
| `bert2` / `bert2_m` | 96 | 4 | 3 | 192 | 64 | 5e-4 |
| `bert2_l` | 192 | 8 | 6 | 384 | 64 | 3e-4 |
| `bert2_xl` | 384 | 8 | 8 | 768 | 64 | 2e-4 |
| `bert2_m_ctx128` | 96 | 4 | 3 | 192 | 128 | 5e-4 |
| `bert2_m_ctx256` | 96 | 4 | 3 | 192 | 256 | 5e-4 |

其他超参可用 `--model_kwargs '{"epochs":200,"loss":"huber","dropout":0.2}'` 临时覆盖。想加新预设，在 `transformer.py` 末尾仿照 `FluxBERTv2_L` 加一个类，再在 `models.py` 的 `get_model_class` 里登记名字。

清洁基线：`lasso_c`、`ann_c`、`rf_c`、`xgb_c`，用于和 `bert2*` 在同一特征定义下对比。

## 3. 本地冒烟

在项目根目录执行。先用一个站、很小的网络和 2 个 epoch，只验证流程能跑通：

```powershell
python -m pytest tests/test_bert2_pipeline.py -q

python -m fluxgapfill.main train --data_dir data --sites NZ-Kop --models bert2_s `
  --predictors_paths fluxgapfill/predictors/meteorological.txt `
  --model_kwargs "{'epochs':2,'d_model':16,'nhead':2,'num_layers':1,'dim_feedforward':32,'max_windows_per_epoch':256}" `
  --n_jobs 1 --overwrite_existing_models True

python -m fluxgapfill.main test --data_dir data --sites NZ-Kop --models bert2_s `
  --predictors_paths fluxgapfill/predictors/meteorological.txt `
  --split test --results_tag smoke --overwrite_results True

python -m fluxgapfill.main gapfill --data_dir data --sites NZ-Kop --models bert2_s `
  --predictors_paths fluxgapfill/predictors/meteorological.txt --full_anchors True
```

检查 `data/results/test_smoke.csv`，应有 `calibration_crossfit` 等列且数值有限。冒烟结束后删除本地的 `data/NZ-Kop/models/bert2_s/` 和 `data/results/test_smoke*`。

## 4. 服务器操作

前提：服务器 `data/<站点>/` 已有原来的 `raw.csv`、`training/`、`test.csv`、`gap.csv`、`args.json`、`gap_dist.npy`（即原来的 preprocess 已跑完）。不需要再跑 preprocess。

> [!WARNING]
> 服务器上 `run_afm.py` 如果仍在运行，先不要 `git pull`。Python 已经导入的代码不会变，但续跑或重启时会读到新代码。等它结束，或在另一个目录里 `git clone` 一份再跑（数据目录用软链接或 `DATA_DIR=/data/pjli/workspace/jiaxing/methane-gapfill-ml/data`）。

```bash
cd /data/pjli/workspace/jiaxing/methane-gapfill-ml
git pull
python -m pytest tests/test_bert2_pipeline.py -q      # 约 1 分钟，先确认环境
nvidia-smi                                            # 确认 GPU 空闲
```

先用一个站做试跑，确认速度和显存：

```bash
SITES=NZ-Kop MODELS=bert2_m TAG=trial bash run_bert2.sh train
```

正式训练（建议用 `nohup`，日志写到文件）：

```bash
# 默认大小，17 站，meteorological
nohup env MODELS=bert2_m TAG=v2_m bash run_bert2.sh all > logs_bert2_m.txt 2>&1 &

# 不同缩放（一次一个，GPU 不够就串行）
nohup env MODELS=bert2_s,bert2_m,bert2_l TAG=v2_scale bash run_bert2.sh all > logs_bert2_scale.txt 2>&1 &

# 其他变量组
PREDS=fluxgapfill/predictors/temporal.txt,fluxgapfill/predictors/meteorological.txt,fluxgapfill/predictors/knox.txt,fluxgapfill/predictors/all.txt \
  MODELS=bert2_m,xgb_c,rf_c,lasso_c,ann_c TAG=v2_clean bash run_bert2.sh all
```

要点：
- 训练是断点友好的：已存在 `model{i}.pkl` 的折会跳过，中断后原命令重跑即可。**不要**加 `--overwrite_existing_models`。
- 每个模型名一个独立目录：`data/<站>/models/<模型名>/<变量组>/`。
- 结果在 `data/results/test_<TAG>.csv`；`data/results/test.csv`（旧结果）不会被覆盖。
- 填补结果在 `data/<站>/gapfilled/<模型名>_<变量组>_laplace.csv`。
- 同一个模型名换了 `MODEL_KWARGS` 重跑，会因参数不一致而报错保护；确实要换请换模型名或删旧目录。
- 正式实验记得重跑旧的 `all` 组基线：用 `xgb_c,rf_c,lasso_c,ann_c`，不要再用旧的 `xgb` 等（旧的包含时间索引）。

## 5. 结果怎么读

`test_<TAG>.csv` 里：
- `pr2` 是 Pearson 相关系数平方，不是 R²；论文里同时报 `r2`、`mae`、`nmae`。
- `calibration`/`sharpness`：未标定。`*_scaled`：在测试集内标定（仅供对照）。`*_crossfit`：交叉拟合的标定，可以写进论文。
- 对比 `bert2_*` 与 `*_c` 基线时，统计单位是站点（17），不是折数。

## 6. 还没做（需要你决定的）
- 窗口按行不按时间距离，长缺口的上下文问题只能通过 `ctx128/256` 预设缓解，没有改结构。
- 异方差输出头 / conformal 区间；需要改网络，建议等基础结果出来再做。
- 带锚点特征的 XGB、线性插值、MDS 等基线，尚未实现。
