# AFM：复用原 17 站实验，补做跨站预训练

研究目的、运行事件、证据状态和投稿前待补对照记录在 [AFM 实验日志](AFM_EXPERIMENT_LOG.md)。

## 服务器直接运行

在保留原 FluxBERT/FluxGPT 实验数据和模型的项目目录：

```bash
python run_afm.py
```

默认使用项目下 `data/`，不需要 `data/FLUXNET_CH4/`、ZIP 或站点元数据。路径相对脚本所在项目解析。默认使用 CUDA，不会悄悄转为 CPU 正式训练。

首次更新后可先检查，再做 GPU 小测试：

```bash
python run_afm.py --check
python run_afm.py --smoke --device cuda
python run_afm.py
```

`--check` 不训练、不进行测试集评估，也不要求 GPU 可用；对传统旧模型做少量原验证集协变量预测，提前发现旧 API 不兼容。已有环境可继续使用；若缺少新增依赖，可安装 `requirements-afm.txt`。

## 现有文件和复用范围

```text
data/
  US-Myb/                 # 以及原来的其他 16 站
    raw.csv
    args.json             # 原 n_train；本机为 5，服务器日志确认为 10
    test.csv
    gap_dist.npy          # 可选；缺失时使用原模型默认 PMF
    training/
      train1.csv ... trainN.csv   # N = n_train
      valid1.csv ... validN.csv
    models/
      bert/meteorological/model1.pkl ... modelN.pkl
      gpt/meteorological/model1.pkl ... modelN.pkl
      lasso/meteorological/...
      ann/meteorological/...
      rf/meteorological/...
      xgb/meteorological/...
  afm_runs/               # 所有新结果
```

原划分不重新生成。`run_all.sh` 的覆盖参数不参与新入口。原模型、预测、`scale.json`、年度填补结果均只读。缺失基线使用原模型类和原训练集补训，保存到新 run 的 `missing_baselines/`；缺少原划分则停止并指出文件，不拿旧模型配重新生成的划分。

旧传统模型（lasso/ann/rf/xgb）遇到已识别的序列化或 API 不兼容时，记录为 `retrain_incompatible`，使用原 `train{i}.csv` 和保存的 `inner_cv/n_iter` 参数重新拟合，写到 `replacement_baselines/`。例如 sklearn 0.24.1 随机森林缺少新版树节点的 `missing_go_to_left` 字段，会进入这条路径；不修改旧 pickle 的内部结构，也不要求降级服务器环境。能加载并通过验证集试算的模型继续复用，版本警告本身不会触发重训。[sklearn 官方文档](https://scikit-learn.org/stable/model_persistence.html#security-maintainability-limitations) 不保证跨版本加载兼容；小规模试算也不等于跨版本数值等价证明。

XGBoost 的 `Invalid serialization file`、已识别的旧序列化头/模型格式错误也进入单独补训路径。`XGBoostError` 是 `ValueError` 的子类，必须先于通用 `ValueError` 判断处理；仅匹配异常说明，堆栈中的序列化函数名、CUDA 驱动版本和内存错误不会触发补训。[XGBoost 官方文档](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html#a-note-on-backward-compatibility-of-models-and-memory-snapshots) 不保证 pickle 内存快照跨版本兼容。`Invalid serialization file` 本身不能区分旧格式和损坏，因此保留原文件及完整异常供核查。

补训在跨站预训练前完成，避免长时间训练后才发现基线不可用。新模型使用**当前项目实现和搜索空间**；例如 ANN 的实现可能与很早的旧模型不同，不能把补训结果当作旧权重的精确复现。`inventory.csv` 和 manifest 记录原异常，替代模型的 `provenance.json` 记录原文件哈希、训练集哈希、新实现、参数和运行环境。完成摘要统计复用、缺失补训和兼容性补训的数量。

FluxBERT/FluxGPT 已有模型不会因这些兼容性规则自动重训。原训练观测不一致、变量不匹配、截断 pickle 等未识别的文件损坏、数据错误或内存不足仍然报错。`--check` 只列出补训计划，不执行补训。

基线显式读取 `args.json` 的 `n_train` 指定的 `model1...modelN.pkl`，仅将范围以外的文件记入 `ignored_models.csv`，不删除、不加入集成。本机 `n_train=5` 时第 6—10 份被忽略；服务器 `n_train=10` 时第 1—10 份全部参与。旧预测表没有可靠的成员指纹，因此用保存的指定模型重新预测一次并缓存；这不重训可复用的已有基线，也不覆盖旧预测。

首次核对包括真值对齐、划分无交叉、观测覆盖完整、序列模型训练锚点和输入变换与原训练 CSV 一致。续跑检查输入和完成产物的哈希。

## 新增训练逻辑

默认配置 `configs/afm/legacy17.json` 先运行原 `meteorological` 组：`TA_F,SW_IN_F,WS_F,PA_F`。不是外部协议的 `met_time_v2`。

对每个目标站、FluxBERT/FluxGPT、每份原训练划分：

1. 将目标站完全排除；默认另外 16 站作为源站。
2. 源站仅用对应编号 `train{i}.csv` 的观测及原拟合预处理，不使用源站 `valid{i}.csv` 或 `test.csv` 标签，也不使用旧源站网络权重初始化。
3. 重置原网络后预训练，调用原 `_train_loop`、时间编码、FCH4 通道及站点 PMF 遮挡。按站等量采样，窗口不跨站。验证中心来自源站训练序列末段，沿用原内部验证语义。
4. 加载源站最佳权重，保留目标站原预处理和训练锚点，重置优化器，调用同一个原训练循环适配。
5. 在原 `test.csv` 上调用原 `predict`，将指定份数预测取均值，与已有基线逐点配对比较。折是集成成员，不作为独立站点。

源站默认最多 30 epochs、每 epoch 8,192 个均衡窗口、patience=10、每站最多 256 个内部验证中心。目标适配继承保存模型的 epochs、batch size、mask ratio、学习率、weight decay、patience 和每 epoch 窗口上限。缺失基线使用原类默认值及存在的训练参数文件。源站使用配置的 batch size；预测 batch size 可调整而不改变查询上下文。

窗口仍为排序后序列位置，默认 64 个位置，不等同于连续 32 小时。原内部训练和验证窗口的上下文可重叠，这一语义没有改称严格时间外推验证。

任务量按实际原划分数计算，不固定为 5。单气象组的计划数量如下：

| 场景 | 原基线任务 | 源站预训练 | 目标站适配 | 单模型预测 | 站点×方法结果 |
|---|---:|---:|---:|---:|---:|
| 本机 17 站 × 5 份划分 | 510 | 170 | 170 | 680 | 136 |
| 服务器 17 站 × 10 份划分（用户终端日志已确认） | 1,020 | 340 | 340 | 1,360 | 136 |

原基线任务中兼容文件复用，缺失或不兼容模型单独补训，并非全部重训。已完成的新任务会跳过。这些是计划规模，不代表完成数量；10 份划分仍是集成成员，统计单位仍为 17 个站点。

配置还接受 `temporal`、`knox`，但要求实际输入列和网络结构跨站一致。`all` 输入空间随站点变化，当前入口明确拒绝，不能把含义不同的列强行迁移。

## 续跑和配置

再次执行相同命令即可。新增任务在 epoch 结束时原子保存网络、最佳状态、优化器、两种调度器和随机状态。epoch 中间中断会重做该 epoch；完成任务和预测核验后跳过。

传统基线的补训按完整模型任务保存；中途打断该模型会重新拟合它，已完成的其他模型不会重训。序列模型仍按 epoch 恢复。

默认输出 `data/afm_runs/afm_legacy17_met_v1/`。代码或配置改变时，未显式指定 run ID 的入口自动选新目录。原数据或模型改变时拒绝混用，需使用新的 `--run-id`；依赖版本改变需恢复原环境或换 run ID。硬退出可能留下 `.lock`，确认无其他运行进程后才移除。

```bash
python run_afm.py --data-dir data --output-root data/afm_runs
python run_afm.py --run-id afm_legacy17_met_v2
```

也可修改脚本顶部 `DATA_DIR`，或设置 `AFM_DATA_DIR`。`AFM_ARCHIVE_ROOT` 只用于显式 `--protocol external`。

## 本机验证

```bash
python -m pytest tests/test_afm_experiments.py tests/test_afm_launcher.py tests/test_legacy_transfer.py -q
python run_afm.py --smoke
```

小测试选 US-Myb、SE-Deg、各第 1 份原模型，运行 BERT/GPT 及预训练适配版本。新增训练各 1 epoch、少量训练/验证窗口；预测仍保留完整原测试查询上下文，最后只取前 64 行评分。旧模型保持原大小。图标明 smoke，不能用于论文。

## 输出与解释

| 输出 | 内容 |
|---|---|
| `manifest.json`、`inventory.csv`、`ignored_models.csv` | 配置、环境、输入哈希、复用/补训清单和忽略模型 |
| `source_pools.json`、`sources/*/provenance.json` | 源站列表及训练标签范围 |
| `sources/`、`adapted/` | 各站、模型、划分的 checkpoint、溯源和学习曲线 |
| `missing_baselines/` | 原实验缺失的基线；已有文件不重复训练 |
| `replacement_baselines/` | 因版本/API 不兼容而重新拟合的传统基线及溯源记录；原文件保留 |
| `predictions/`、`ensemble_predictions.parquet` | 单模型和指定成员集成预测 |
| `metrics_by_site_gap.csv`、`metrics_by_gap.csv` | 总体、缺口长度分组和逐缺口误差 |
| `paired_comparisons.csv` | 预训练减原基线 MAE、胜站数、站点 bootstrap 区间、Wilcoxon/Holm |
| `gap_support.csv`、`figures/` | 样本支持及 5 类 PNG/PDF 图 |
| `REPORT.txt`、`completed.json`、`run.log` | 协议边界、完成摘要和日志 |

缺口长度为原半小时网格上“隐藏所有原 test 查询 + 保留自然缺测”的不可用区段；边界截断区段不用于长度推断。它描述原实验的缺口支持，不是重新生成固定长度的掩码实验。NMAE 用被评估真值的标准差，沿原指标定义。积分单位 g C；只有完整真值缺口报告完整误差，其余标为观测支持部分。

本协议输出点预测比较，不把原测试拟合的 `scale.json` 当成独立校准证据。新增方案有额外源站训练预算，本协议未新增匹配计算量/联合训练对照，收益不能忽略计算投入来归因。源站仅按站号排除目标，未做 50 km 地理排除，不同目标的源池也重叠，站点统计需结合这些依赖解释。这是原 17 站内部迁移，不是外部站点验证或基础大模型。

原来的外部源站、新时间划分、匹配预算、SAITS/MDS 和独立校准方案仍可通过 `python run_afm.py --protocol external` 运行，见 [外部协议指南](AFM_EXTERNAL_RUNBOOK.md)。两套结果不可直接合表。

## 本次本机验证记录（2026-12-09）

- 三个测试文件合计 **52 passed**。涵盖原训练与按批取窗口逐值一致、BERT/GPT 精确 epoch 恢复、源站采样不跨站、适配真实加载预训练权重、旧 CUDA pickle 的 CPU 加载、缺失基线单独保存、只检查模式和完整流程。
- 对修改前 `transformer.py` 做回归：相同随机种子下，原 `fit` 训练权重和默认 `predict` 输出，两类模型均逐值一致。
- `python run_afm.py --check` 检查了 17 站、85 对划分、510 个气象组基线；全部可复用，340 个额外旧模型被排除，各目标源池为其余 16 站。实际重新运行返回码为 0。
- 默认 CPU smoke 完成 4 个源站预训练、4 个适配、8 个预测任务和 5 类图。重复运行后 56 个训练/预测文件的哈希及修改时间不变，21 个被读取的原输入哈希不变。
- 扩大真实小测试覆盖全部 6 类原基线及 2 类迁移方法：US-Myb、SE-Deg 各第 1 份，16 个预测任务、1,024 行有限集成预测、5 类图，37 个原输入哈希不变。
- 记录位于忽略目录 `data/afm_runs/afm_legacy17_smoke_v1/reuse_verification.json`、`afm_legacy17_allmodels_smoke_v1/real_data_verification.json`、`legacy17_original_regression.json`。本机 sklearn 与旧 pickle 保存版本不同，存在版本提示；以上是 CPU 逻辑验证，服务器请沿用原环境完成 CUDA smoke。正式 GPU 训练尚未执行。

### 旧传统模型兼容性修复

修复后 **58 项测试通过**。测试构造真实缺少 `missing_go_to_left` 字段的树 pickle，复现 `node array ... incompatible dtype`，验证检查、原划分补训、后续预测和完整流程；重复运行不重训替代模型，原文件哈希/修改时间保持不变。同时覆盖加载成功但验证预测缺少旧 API 属性的情况，以及数据错误、损坏文件、内存异常和序列模型异常不被兜底掩盖。

修复后再次跑通 US-Myb、SE-Deg 的全部 6 类基线及 2 类迁移方法：12 个兼容原模型全部复用，1,024 行集成预测、16 个站点×方法结果，37 个原输入哈希不变。记录在 `data/afm_runs/afm_legacy17_compatibility_smoke_v1/compatibility_verification.json`。该记录为本机 CPU 验证，服务器 CUDA 执行仍由服务器运行确认。

后续 XGBoost 异常分派修复后 **65 项测试通过**。使用真实 `XGBoostError` 类型注入服务器同文加载异常，验证异常子类识别、原训练划分上的实际 XGBoost 补训、预测和重复运行复用；兼容模型和原文件保持不变。另覆盖输入列、CUDA 驱动版本和内存异常不被序列化判断误识别。该测试未使用服务器旧 pickle，服务器 CUDA 运行仍待确认。
