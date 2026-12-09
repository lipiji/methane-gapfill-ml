# AFM 外部源站协议：历史运行指南

本文描述另需 ZIP/元数据的外部源站与新时间划分协议，已不是默认入口。本文中所有 `python run_afm.py` 命令须增加 `--protocol external`。默认 17 站原实验复用请看 [当前运行指南](AFM_RUNBOOK.md)。以下验证记录保留其当时的协议含义。

## 日常只用这一条命令

在已安装项目依赖和 GPU PyTorch 的服务器上：

```bash
python run_afm.py
```

本机和服务器按相同的项目相对目录放置数据，默认无需修改脚本、JSON 或环境变量：

```text
methane-gapfill-ml/
├── run_afm.py
└── data/
    ├── US-Myb/raw.csv          # 以及其他目标站目录
    ├── FLUXNET_CH4/
    │   ├── FLX_*_FLUXNET-CH4_*.zip
    │   └── FLX_*_CH4-META_*.csv
    └── afm_runs/              # 自动生成的实验结果
```

本机已准备 81 个源数据 ZIP、1 份元数据和原始 README（共约 655 MiB），复制后逐文件校验 SHA-256 一致。源站筛选仍由实验协议执行。`data/FLUXNET_CH4/` 已加入 Git 忽略，服务器需随数据目录同步，单独拉取代码不包含这些压缩包。元数据自动识别；如使用其他布局，仍可传 `--data-dir` / `--metadata-path`，或设置 `AFM_ARCHIVE_ROOT` / `AFM_METADATA_PATH`。

脚本自动完成：环境检查 → 数据准备 → 保存实验配置 → 训练 → 预测 → 校准评估 → 出图。**不用手动运行 doctor、pilot 或 freeze，也不会中途等确认。** 使用当前配置的训练预算直接运行。

- 本机小测试：同一命令加 `--smoke`，默认 CPU。
- 重跑/续跑：再次执行原命令，已完成且配置一致的 AFM 模型自动复用。
- 结果：结束时打印完整路径，表格和 `figures/` 放在同一个结果目录，日志为 `run.log`。
- 更新代码或配置：自动换结果目录并保留已有文件；不用日常手动命名 run ID。

已有基础实验结果保留。旧版划分与掩码下的模型不能直接混入新的配对比较；同一 AFM 配置下已经完成的训练会自动跳过。CPU 小测试不产生正式论文证据，正式默认使用 GPU。

以下是需要调整实验时才用的详细说明，日常运行无需逐步照做。

本模块基于本仓库开发，老师稿件仅用于问题设计；没有导入老师的模型、结果或结论。一键入口是 `run_afm.py`，分步入口 `python -m fluxgapfill.experiments` 继续保留。旧 `train/test/gapfill` 入口保留，与 AFM 共用原 FluxBERT/FluxGPT 实现。AFM 的日历特征、数据划分和校准仍由补充实验协议管理。`AFM_EXPERIMENT_PLAN.md` 和 `afm_protocol_draft.json` 是较早的研究计划，后者不能直接作为运行配置。

## 1. 已实现范围

| 优先级 | 实现 | 主要代码 |
|---|---|---|
| P0 | 60/15/10/15 时间划分；完整半小时时间轴；fit-only 预处理；源站/目标站及 50 km 邻近排除；配置、数据、掩码、代码校验 | `config.py`、`data.py`、`io.py`、`runner.py` |
| P1 | 固定长度连续缺口；所有方法共享场景；完整 query 遮挡；自然缺测保留；支持数量审计 | `scenes.py` |
| P1 | 线性插值、XGBoost、XGBoost+锚点、可选 RF；跨站预训练、目标站适配、从头训练、加长训练、联合训练 | `baselines.py`、`network.py` |
| P2 | 原始单位 MAE/RMSE/bias、fit 标准差归一化 NMAE、pooled R²/相关系数；配对站点差值、bootstrap、Holm、空间簇敏感性 | `evaluation.py` |
| P3 | calibration 段独立校准；测试覆盖率、区间评分；完整真值缺口积分和部分观测支持积分分开 | `evaluation.py` |
| P3 | PNG/PDF 图、作图数据、学习曲线、环境与耗时记录；显式任务清单和断点恢复 | `report.py`、`runner.py` |
| P4 | 原生 SAITS / REddyProc 接口；真实缺口长度分布联合遮挡；50% 真值覆盖敏感性；标签比例与因果注意力配置 | `baselines.py`、`mds_bridge.R`、`scenes.py` |

序列模型直接实例化 `fluxgapfill.models.transformer.FluxBERT` 和 `FluxGPT`，网络均为原 `_SeqEncoderModule`。`experiments/network.py` 只负责训练调度与状态恢复，已移除之前独立实现的 `GapEncoder`。模型仍为本项目的小型序列模型，不能称为基础大模型。RF、SAITS、MDS 需要在对应配置启用。

### 原模型复用与补充实验接口

| AFM 方法 | 实际调用的原模型 | 训练方式 |
|---|---|---|
| `bert_scratch` / `bert_pretrained` | `FluxBERT` | 从头训练 / 源站预训练后目标站适配 |
| `bert_scratch_long` / `bert_joint` | `FluxBERT` | 匹配更新预算 / 源站与目标站联合训练 |
| `gpt_scratch` / `gpt_pretrained` | `FluxGPT` | 从头训练 / 源站预训练后目标站适配 |

- **共享实现**：原网络结构与初始化、相对半小时时间编码、FCH4 值与观测标志通道、masked MSE 目标、前向预测。原入口和 AFM 都调用这些共同方法。`training_summary.json` 及 checkpoint 的 `model_spec` 写入实际类名、网络名和结构参数。
- **补充实验接口**：原 `fit/predict` 使用单站拟合及保存的训练锚点。AFM 向原类的 `window_arrays` / `predict_windows` 传入 fit-only 标准化后的完整时间窗和可见锚点，按站点采样、有效更新数训练、selection NMAE 选模。AFM 不调用原单站 `fit` 的内部划分和按 epoch 早停。损失使用原 masked MSE（按批内有效标签平均）；selection 和站点统计仍按缺口/站点等权。
- **窗口语义**：所有方法使用同一批缺口及窗口，整段 query 一次隐藏、整段输出。时间编码的参考位置沿用原类：FluxBERT 为窗口中心，FluxGPT 为窗口末端；FluxGPT 因果注意力限制每个输出只能访问此前输入。它没有递归回填预测。`causal_scratch` / `causal_pretrained` 保留为调用 FluxGPT 的旧配置别名，默认使用 `gpt_*`。
- **已有权重**：旧实验的 `.pkl` 继续由原入口加载。其输入列、标准化、窗口和训练观测须与待评估协议兼容，不能仅凭类名相同混入新配对结果。AFM 预训练权重在相同 feature/seed 下共享，并在适配时重置优化器；checkpoint 同时校验模型类别，避免混用 BERT/GPT 或旧 GapEncoder。

## 2. 本机 CPU 小数据测试

在仓库根目录，Python ≥3.10：

```powershell
python -m pip install -r requirements-afm.txt
python -m pytest tests/test_afm_experiments.py tests/test_afm_launcher.py -q
python run_afm.py --smoke
```

`smoke.json` 使用 US-Myb、SE-Deg，2 个源站、1 个种子、短窗口与少量更新。原始文件可能含仪器安装前的多年空段，因此 `max_rows` 的 smoke 截取从首次有限 FCH4 所在日开始，保留连续时间轴；正式 `publication=true` 配置禁止截取和源站数量上限。smoke 图上标有非论文结果。US-Uaf 的短截取会遇到整段冬季无观测，所以本机 smoke 不采用该站；正式 17 站名单不变。

重跑同一命令会校验并复用完成任务。修改代码、配置或原始数据后，应换 `--run-id`；没有覆盖已有结果的开关。进程异常退出可能留下 `.lock`，先确认该 run 没有仍在运行的进程，再手动移除该锁。不要并发运行同一个 run ID。

## 3. 服务器环境与 GPU 验证

从仓库根目录运行。先建立独立环境，按服务器 CUDA 驱动安装适配的 PyTorch，再安装其余依赖。不要直接复制本机 CPU PyTorch 环境。环境文件仅给兼容范围；每次运行记录实际包版本，续跑不允许相关包版本静默变化。

```bash
python -m pip install -r requirements-afm.txt
python -m fluxgapfill.experiments doctor --config configs/afm/gpu_smoke.json
python -m pytest tests/test_afm_experiments.py -q
python -m fluxgapfill.experiments run --config configs/afm/gpu_smoke.json
python -m pip freeze > afm-environment-lock.txt
```

GPU smoke 使用正式 384 步窗口、96 维/3 层模型和有效 batch=16，训练更新数仍很少。检查 `training_summary.json` 的 `peak_cuda_allocated_bytes`、`elapsed_seconds`、`parameters` 和学习曲线。`doctor` 在请求 CUDA 但不可用时直接失败，不会转成 CPU 正式训练。正式运行默认单进程、单 GPU；多 GPU 分发和 Slurm 调度不在当前入口中。

分步命令支持 `--target-root`、`--archive-root`、`--metadata-path`、`--output-root`、`--feature-map`、`--run-id`、`--device`。一键入口的数据路径始终相对**脚本所在项目目录**解析，从其他工作目录启动也一致；分步命令相对当前工作目录解析，建议在项目根目录执行。JSON 的 `extends` 相对配置文件解析。路径优先级为显式参数、环境变量、JSON 默认值。

## 4. 可选：单独调整预算与分步执行

已有预算时直接使用上面的一键脚本，本节不是运行前置步骤。只有需要重新确定预算时，才单独做 selection-only pilot：

```bash
python -m fluxgapfill.experiments prepare --config configs/afm/pilot.json
python -m fluxgapfill.experiments train --config configs/afm/pilot.json
```

`train` 只访问 fit/selection 做优化与模型选择，不计算 calibration/test 预测。先检查库存、各段支持数和学习曲线，确定训练预算；如果调整预算，另建配置和 run ID。预训练默认为 4000 次有效更新、适配 1000 次，加长从头训练与联合训练各 5000 次。这是预算起点，不是已证实收敛。预训练 checkpoint 在同一 feature/seed 下供所有目标站共享。

```bash
python -m fluxgapfill.experiments doctor --config configs/afm/main.json
python -m fluxgapfill.experiments prepare --config configs/afm/main.json
# 检查 inventory.csv、splits.csv、support.csv；把 pilot 预算决定写进研究记录。
python -m fluxgapfill.experiments freeze --config configs/afm/main.json
python -m fluxgapfill.experiments run --config configs/afm/main.json
```

`freeze` 保存协议指纹。正式 `train/predict/score` 要求已冻结。`run` 按 prepare → train → predict → score → report 执行，已有正确完成的训练/预测任务复用。也可逐项执行 `train`、`predict`、`score`、`report`。`score` 内部依次独立校准和测试评分，始终从 calibration 标签拟合区间，不允许用 test 标签调尺度。

默认 `main.json`：17 站 × 3 种子 × 1 气象组 × 9 方法 = **459 个目标任务**，另有 **6 个**共享源站预训练任务（FluxBERT/FluxGPT 各 3 个种子）。9 方法包括两个 FluxBERT 计算/数据访问对照，以及 FluxGPT 从头训练和预训练适配。默认不运行依赖更重的 SAITS、MDS；完整对照配置为 `full_baselines.json`。实际源站数量由库存审计决定，不固定为参考稿的 37 站。

## 5. 其他实验配置

| 配置 | 用途 | 前置条件 |
|---|---|---|
| `full_baselines.json` | 加入 SAITS、MDS | 下述独立依赖验证 |
| `soil_hydro.json` | 气象组 + 扩展组 | 核验所有入选目标/源站的传感器映射 |
| `truth50.json` | 真值覆盖阈值 25% → 50% | 使用新 run ID，不更改主结果 |
| `realistic.json` | 训练段真实缺口分布，联合遮挡 10%/30% | 检查达到的比例及超窗长度支持 |
| `data_efficiency_25.json` | 仅保留 25% fit 日块标签 | 可复制改成 0.10/0.50/1.00，各用新 ID |

训练子采样以整日为块，移除标签不能作为上下文锚点；目标站预处理只用保留日。源站仍保留全部允许 fit 数据。不同标签比例的 NMAE 分母可能改变，样本效率曲线应比较原始 MAE 或同一比例相对 scratch 的 MAE 改善。当前不同 run 之间不共享 checkpoint，代价是重复预训练；同 run 内会共享。

扩展变量模板是 `configs/afm/feature_map.example.csv`。每个入选站点需要 soil_temperature、water_table_depth、soil_water_content 三行。明确列名、单位换算、方向、传感器深度；确认后设 `verified=true`。确实不可用时列名留空但仍显式确认。代码不会自动把任意 TS_1 当成等价土温。设置 `AFM_FEATURE_MAP` 后运行扩展配置。

真实缺口场景在每个 split 中联合隐藏全部模拟缺口，仅抽取最多 `max_gaps` 个有真值支持的缺口评分。没有被抽中评分的模拟缺口仍保持隐藏。长度 ≥ context window 的自然缺口记录为不支持，不截短；因此这是**窗口内可支持长度的敏感性分析**，不代表完整真实缺测分布。`support.csv` 报告请求/达到比例与超窗长度数量。

## 6. SAITS 与 MDS 的适用边界

```bash
python -m pip install -r requirements-afm-optional.txt
# 在 R 中执行：install.packages("REddyProc")
python -m fluxgapfill.experiments doctor --config configs/afm/full_baselines.json
python -m fluxgapfill.experiments run --config configs/afm/optional_smoke.json
```

SAITS 使用 [PyPOTS 原生实现](https://docs.pypots.com/en/stable/pypots.imputation.html)，输入经过同样的 fit-only 标准化，原生 MIT 掩码训练，selection 中只隐藏 FCH4 query 并提供对应 X_ori。其多变量训练损失、原生随机掩码、验证 MSE 和训练预算与本项目编码器不同；论文比较的是完整方案，不能据此归因于架构。模型 checkpoint 可复用，但 PyPOTS 的训练中断会重启该 SAITS task，而非精确恢复优化器。

MDS 使用 [REddyProc::sMDSGapFill](https://cug-hydro.github.io/REddyProc/reference/sEddyProc_sMDSGapFill.html)，Rg/VPD/Tair 容差为 50 W m⁻²、5 hPa、2.5 °C。目前实现遵循本实验的**可见窗口限制**，窗口之外补 NA 以满足软件长度要求，不增加真实标签。它应称为 window-restricted MDS；不能替代允许全记录观测的 operational MDS 比较。若主文要声称优于通量领域标准补缺流程，还需要单独定义并运行全记录可用上下文协议。未填出的值保留失败状态，不能悄悄用平均值填补再算优势。

本机没有 PyPOTS、R/REddyProc 和 CUDA，这三项接口需要服务器独立 smoke 后再用于正式结果。依赖缺失时会失败并解释原因，不会使用同名替代算法。

## 7. 结果目录与论文图表

输出在 `data/afm_runs/<run_id>/`，已加入 `.gitignore`，不会随代码提交大量 checkpoint。

| 文件 | 用途 |
|---|---|
| `manifest.json`、`frozen.json`、`input_hashes.json` | 配置、代码、输入、掩码指纹 |
| `inventory.csv`、`splits.csv`、`support.csv` | 入选/排除原因、时间边界、可评价缺口数量 |
| `metadata_warnings.csv`、`unsupported_splits.csv`、`feature_availability.csv` | 元数据异常、完全无场景的区间、各变量原始可用率 |
| `sources/`、`tasks/` | 明确任务 ID 下的 best/last checkpoint、预处理参数、学习曲线、预测 |
| `tasks/*/predictions.parquet` | 每个 query 点预测与原始真值；真值缺失仍保留，不计入点误差 |
| `metrics_by_scene.csv`、`metrics_by_gap.csv`、`metrics_by_site*.csv` | 逐缺口、站点×长度、站点汇总 |
| `paired_site_differences.csv`、`paired_contrasts.csv` | 预训练差值、胜站数、区间、原始/校正 p 值 |
| `spatial_clusters.csv` | 50 km 邻接连通簇；空间簇 bootstrap 和簇均值秩检验作为敏感性 |
| `calibration.csv`、`intervals_by_scene.csv` | 独立校准支持、测试点/块覆盖率与区间评分 |
| `integrated_errors.csv` | 完整真值与部分观测支持的积分误差分开 |
| `training_environment.json`、`failures.jsonl` | 实际软件版本、失败原因；每 task 记录耗时、参数量、GPU 峰值显存 |
| `figures/`、`figure_data_*.csv`、`REPORT.txt` | 图和数据、使用边界摘要 |

自动输出 F01 缺口支持热图、F02 误差—缺口长度曲线、F03 预训练站点收益、F04 覆盖率、F05 完整缺口积分误差、F06 学习曲线，保存 PNG/PDF。有些图在支持不足时不生成，不用假数据占位。

主推断先在 seed 内对缺口算平均，再按站点汇总；seed 不当作独立站点。配对比较要求每个 site/gap/model 有全部设定种子且每种子达到最小缺口数，两个方法使用同一组支持长度。不同站点可能支持不同长度，应结合支持表解释总体结果。主表保留 planned Holm family 大小 F1=6、F2=4、F3=6；新增 FluxGPT 预训练相对从头训练的次要比较 `F4_gpt_secondary=2`。`reference` 列明确预训练参照模型，F03 图分别展示两种模型的站点收益。单气象组运行或缺少可选比较时不缩小分母。气象/扩展组若分不同 run，正式跨组推断应合并原始配对统计再统一校正，当前单 run 的结果属于保守分组输出。

区间采用 calibration 缺口的最大绝对残差顺序统计量，目标是已观测 query 的块同时覆盖；不等于高斯集成方差。有限样本秩超出校准块数时，区间记为不可用；自然时间依赖和跨期分布变化仍不满足自动覆盖保证。积分换算假设 FCH4 单位为 nmol CH4 m⁻² s⁻¹，系数 `1800 × 16.04e-9`。只有完整真值缺口可用来评价完整缺口预算，不宣称实测全年真预算精度。

## 8. 验证与后续投稿工作

自动检查涵盖：隐藏真值不改变模型输入、联合遮挡、时间划分与不跨界窗口、fit-only 标准化、低标签预算不泄漏锚点、源站距离/许可排除、精确 CPU 断点续训、因果注意力、独立校准、积分真值条件、Holm 家族、配置错误、指纹变化、端到端产物。

这次开发提供可执行实验框架，尚未运行正式 GPU 研究实验，不能据 smoke 数字写论文结论。投稿前仍需完成预算 pilot、源站/变量人工核验、服务器可选依赖验证、正式重复实验和结果解释。全记录 operational MDS、真实自回归 GPT、额外外部年份/站点确认以及全年通量预算验证不是当前已完成的科学证据。

### 2026-12-09 原 FluxBERT/FluxGPT 复用版本验证

- 相对目录统一后的最新验证：两组测试 **39 passed**，新增项目迁移、从其他工作目录启动、无环境变量的分步配置和显式路径优先级检查。直接运行 **`python run_afm.py --smoke`** 已完整通过，无路径参数；结果在 `afm_smoke_cpu_v1_5242478f57`，仍为 9 方法、18 目标任务、2 共享预训练任务、54 个 test 单元、6 类图。路径验证记录为该目录的 `relative_paths_verification.json`。
- 两组测试合计 **36 passed**：涵盖原模型类/网络复用、原时间编码与预测核心一致、两类模型的正式窗口前向/反向、预训练权重真实传入与优化器重置、梯度累积和联合采样下精确断点恢复、旧 `fit/predict/save` 及 pickle 往返、FluxGPT 配对统计和一键入口。
- 用修改前仓库中的 `transformer.py` 作回归参照：相同随机种子下，两种模型的小规模原入口训练权重、预测逐值一致；US-Myb 气象组各一个已有 `.pkl` 模型的预测也逐值一致，文件哈希未变。已有模型保存时 sklearn=1.8.0，本机加载时为 1.5.2，仍有版本提示，正式旧结果复现应使用原依赖环境。
- 实际运行 `python run_afm.py --smoke --data-dir 'E:/微云/data/环境/CH4/CH4'`，自动创建 `afm_smoke_cpu_v1_4453e8798e`：2 目标站、2 源站、9 方法，**18 个目标任务 + 2 个共享源站预训练任务**，7,056 行有限预测、54 个 test site/model/gap 单元、6 类 PNG/PDF 图。重新加载 checkpoint 验证实际实例为原 `FluxBERT` / `FluxGPT`，并核对适配任务记录的源 checkpoint 哈希。
- 原命令再次运行后，**146 个训练/预测文件的 SHA-256 和修改时间均不变**；数据准备、训练和预测正确复用，锁已释放，无失败日志。
- 详细记录：`data/afm_runs/afm_smoke_cpu_v1_4453e8798e/model_reuse_verification.json`；原代码回归记录：`data/afm_runs/original_models_regression_20261209.json`。以上均为 CPU 逻辑验证，CUDA 及可选外部方法仍待服务器验证。

### 2026-12-09 早期独立编码器版本的历史验证记录

本节记录移除 GapEncoder 之前的验证，不能用来证明当前原模型复用版本已经验证。

- `python -m pytest tests/test_afm_experiments.py -q`：**19 passed**，包括正式 384 步/96 维/3 层结构的 CPU 前向与反向检查，以及优化器、随机状态精确恢复检查。
- `afm_smoke_cpu_verified`：2 目标站、2 源站、7 方法，14 个目标任务 + 1 个共享预训练任务；42 个 test site/model/gap 单元均产生结果；6 类图分别保存 PNG/PDF。
- 原命令续跑验证：22 个 checkpoint/树模型文件 SHA-256 全部不变，已完成训练被复用。
- 完整准备审计 `afm_inventory_verified`：17 个目标站，按当前湿地/稻田类别、许可、50 km 排除、fit 数量和 selection 支持规则保留 **27 个源站**。这是本机数据审计结果，不能沿用参考稿的 37 站。源站类别明确包含 Wet tundra、Salt marsh、Mangrove，排除 Upland、Drained、Lake；该生态系统范围需在论文中说明。
- 17 个目标站的各时间段都有可构造场景；JP-Mse 的 3 天/7 天 test 缺口每种子分别只有 **4/1 个**，低于主分析最低 5 个，保留站点但不纳入对应长度的主推断。其余 16 站对应长度满足阈值。
- `metadata_warnings.csv` 指出 **FI-Si2、FI-Sii** 在现有元数据中被标为 `MANGROVE`，与高纬位置明显不一致；没有自动替换，需核对原始来源。当前目标站入选名单没有依此删除站点。
- 本机 Python 3.13.5、PyTorch 2.11.0 CPU；未完成 CUDA、PyPOTS 或 REddyProc 实际集成运行。
