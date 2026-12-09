# 项目实际流程与已有实验复用核对

核对日期：2026-12-09。以仓库代码及本机产物为依据；服务器仅确认用户提供的 `data/<站点>/` 目录列表，未连接服务器检查文件。

## 1. 数据和入口

原流程直接读取 `data/<SiteID>/raw.csv`。已有这些文件就不需要 ZIP 包，也不需要再次执行 `prepare_data.py`。`data/FLUXNET_CH4/` 是新增外部源站方案的存档目录，不是原项目运行的前置条件。

`run_all.sh` 依次执行以下四个脚本，底层都是 `python -m fluxgapfill.main` 的原模块：

| 阶段 | 脚本和实现 | 实际行为及产物 |
|---|---|---|
| 预处理 | `step01_preprocess.sh` → `preprocess/preprocess.py` | 从真实缺失估计缺口分布，留出人工测试缺口，再生成 5 对训练/验证集；保存 `gap_dist.npy`、`test.csv`、`gap.csv`、`training/train{i}.csv`、`valid{i}.csv`、`args.json` |
| 训练 | `step02_train.sh` → `train/train.py` | 每站、每模型、每变量组、每份训练集单独训练，保存 `models/<model>/<subset>/model{i}.pkl` 和验证指标 |
| 测试 | `step03_test.sh` → `test/test.py`、`models/ensemble.py` | 加载已保存模型组成集成，在现有 `test.csv` 上预测；保存逐点预测、指标和 `scale.json`，汇总至 `data/results/test.csv` |
| 实际填补 | `step04_gapfill.sh` → `gapfill/gapfill.py` | 用集成模型填补 `gap.csv`，合并实测值，输出完整序列和年度碳预算 |

默认 17 站；模型为 `lasso,ann,rf,xgb,bert,gpt`。当前脚本的 `n_train=5` 指 5 次人工训练/验证划分，不是互斥的标准五折交叉验证。传统模型还在每份训练集内部做超参数搜索，脚本参数为 `inner_cv=3,n_iter=10`。

| 变量组 | 原文件定义 |
|---|---|
| `temporal` | `temporal` 派生时间变量 |
| `meteorological` | `TA_F,SW_IN_F,WS_F,PA_F` |
| `knox` | `temporal` 加上述 4 个气象变量 |
| `all` | `temporal` 加本数据表允许的全部协变量；排除目标通量相关列 |

## 2. FluxBERT / FluxGPT 的原实现

两者定义于 `fluxgapfill/models/transformer.py`，通过原模型注册表进入同一个训练流程。它们各自在单站训练数据上学习，原 `run_all.sh` 没有跨站预训练或留一站训练。

- 原 `fit` 处理本组输入变量，拟合插补器、标准化器及 FCH4 均值/标准差，并保存按时间排序的训练观测作为预测锚点。
- 默认网络为 96 维、4 头、3 层，窗口为 64 个序列位置；窗口按排序后样本邻接关系构造，再用真实半小时时间差编码。因此不能把窗口长度直接解释为固定 32 小时。
- 训练为遮挡 FCH4 的 masked MSE，缺口长度使用站点 PMF；默认最多 150 epochs，内部验证早停。它没有使用传统模型的随机超参数搜索。
- FluxBERT 使用双向注意力，查询位置在窗口中心；FluxGPT 使用因果注意力，查询位置在末端。当前 GPT 预测不递归回填先前预测值。
- 原 `predict` 把查询协变量与保存的训练观测合并排序，隐藏查询 FCH4，再调用原网络。保存的 `.pkl` 包含网络、预处理和训练锚点，复用它需要保持这些内容与评估划分一致。

`report/make_figures.py`、`make_report.py`、`make_paper.py` 读取原 `data/results/test.csv`。这些是已有结果的下游产物，不是新增 AFM 结果目录的消费者。

## 3. 本机已有产物核对

按 17 站 × 4 变量组 × 5 份训练集计算，6 类模型各有 340 个预期模型文件，合计 2,040 个；当前预期文件无缺失。其中 FluxBERT 和 FluxGPT 合计 680 个。这里的全量文件计数不等于所有 pickle 均已反序列化验证。

原汇总表有 408 行（17 × 6 × 4）。对应 408 份 `test_predictions.csv` 的真值长度和顺序均与本站现有 `test.csv` 一致。

另做了以下内容检查：

1. 全部 17 站、每站 5 对训练/验证集：训练、验证、测试时间戳两两不交叉；真值与 `raw.csv` 一致；三者合计覆盖非缺失观测。
2. 全部 17 站的气象组 FluxBERT/FluxGPT、每种模型 5 份，共加载 170 个 checkpoint：保存的训练锚点时间戳与对应 `train{i}.csv` 逐值一致。
3. 上述加载检查没有改变模型文件大小或修改时间。

详细记录在本机忽略目录 `data/afm_runs/legacy_audit_20261209.json`。其余变量组的 checkpoint 此次仅检查存在性及预测文件对齐，未声称已验证全部内部状态。

## 4. 会影响复用的现存问题

- 三个 shell 脚本显式使用 `--overwrite True`、`--overwrite_existing_models True`、`--overwrite_results True`。尽管训练脚本打印“已完成组合自动跳过”，这套参数实际会要求覆盖训练。不能把直接重跑 `run_all.sh` 当成安全续跑。
- 本机传统模型的正式变量组目录额外留有 1,360 个 `model6.pkl` 至 `model10.pkl`。训练模块根据站点 `args.json` 的 `n_train` 选择前 5 份，但 `EnsembleModel` 目前使用 `glob('*.pkl')`。新一次评估可能混入旧文件；仅凭当前汇总表无法追溯其生成时用了哪些成员。不要删除旧文件或把旧指标直接宣称为严格 5 成员结果。
- 原测试模块在同一 `test.csv` 上估计尺度并报告缩放后的覆盖率，属于原有测试内标定，不能称为独立测试校准。
- 原 NMAE 用本次待评估真值的标准差归一化；外部源站 AFM 协议用训练段标准差。当前默认留站协议沿用原定义，两种协议的同名指标不能直接合表。
- 原年度预算单位为 g C；外部源站 AFM 缺口积分误差使用 g CH4，且不是全年预算。当前默认留站协议使用 g C 的缺口误差，不将其当作全年预算验证。
- `RUN.md` 中部分历史命令仍描述 10 份训练集、4 类模型，与当前 shell 脚本的 5 份、6 类不同，应以代码及各站点 `args.json` 核对实际运行。

## 5. 新增 AFM 与原流程的区别

核对时发现，前一版 `run_afm.py` 默认外部源站方案要求 ZIP 和元数据，导致只有原 17 站目录时启动失败，不代表服务器缺少原项目数据。现在默认入口已改为 `legacy17_loso_v1`，直接读取原 `data/`，见 [当前运行指南](AFM_RUNBOOK.md)。

此前的外部源站协议采用新的连续时间划分、半小时网格窗口和训练预算；其 `met_time_v2` 包括 VPD、时间及可用性信息，也不同于原气象组。该协议保留为显式 `--protocol external`。默认留站协议则复用原划分、旧基线权重、输入预处理、窗口、训练循环和预测方法。

当前默认入口先校验现有 `training/*.csv`、`test.csv` 和 `.pkl`，加载已有基线，只补缺失基线和新增迁移任务。在 17 站内逐一留出目标站，其他站对应训练划分用于预训练；新增权重和适配结果单独保存。原预测缺少成员溯源信息，因此加载指定份数的模型重新生成并缓存预测。此协议属于原 17 站内部的迁移，不应标成外部独立源站方案，也不复用原测试内标定尺度来宣称独立校准。
