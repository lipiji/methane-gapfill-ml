# AFM 补充实验执行计划

制定日期：2026-12-09。基于本仓库当前工作区制定。老师的稿件仅作为实验设计参考，其源站数、模型权重、816 个配置及结果均不作为本项目已有成果。

本文件保留最初的开发与实验设计。**实施更新（2026-12-09）：核心流程已在 `fluxgapfill/experiments` 开发并通过本机小数据验证；实际命令、已实现范围和剩余限制见 [AFM 运行指南](AFM_RUNBOOK.md)。** 下文的最初接口草案不应直接当成可运行命令；实际入口是 `python -m fluxgapfill.experiments`，实际配置在 `configs/afm/`。

计算安排已按用户要求确定：本机 CPU 执行小数据实验和正确性验证，正式实验代码由用户在服务器拉取并使用 GPU 运行。服务器的数据根目录、GPU 显存和 CUDA/驱动版本在部署时填入环境配置，不作为现在制定研究方案的阻塞条件。

**1. 研究目标与当前起点**

主线：检验跨站点预训练在固定目标站适配预算下是否改善甲烷通量补缺，进一步检验收益对训练预算、缺口长度和观测上下文的依赖，并评价可识别的累计通量误差。

主要任务是历史内部缺口重建。允许读取待重建缺口前后的真实观测，但不允许读取缺口内部被隐藏的通量。训练、选模、校准与测试按时间分开；测试上下文可用不等于可以使用测试标签训练模型。本文不预设任何模型胜出。

| 本地事实 | 对执行的影响 |
|---|---|
| 17 个目标站 `raw.csv`，共 1,508,434 行、560,093 条非缺测 FCH4 | 先核验 QC 和单位，再冻结原始观测清单；非缺测不自动等于满足所有质量标准 |
| 本次扫描未发现目标站重复时间戳或非 30 分钟间隔 | 正式流水线仍需保存时间完整性审计结果 |
| 四种传统模型的标准配置各留有 10 个 pkl，bert/gpt 各为 5 个；当前预处理配置为 5 组 | 新实验不得 glob 全目录加载历史模型 |
| Transformer 没有跨站预训练；训练时去除缺测目标行，推理时只合并保存的训练观测和 query 行 | 必须新增保留完整时间轴的窗口与显式上下文接口 |
| `test.py` 在测试集上估计并评价 uncertainty_scale | 必须拆出独立 calibration 阶段 |
| `train.py` 的 kwargs 没有传入 Transformer 超参数 | 不能仅通过现有 CLI 加参数完成计划 |
| 原始目录 `E:/微云/data/环境/CH4/CH4` 存在 81 个 zip | 可以启动源站筛选；最终源站数量待审计，不能填写为老师的 37 个 |
| 当前 `python` 为 `D:/anaconda3/python.exe`；torch 为 2.11.0+cpu，CUDA 不可用，nvidia-smi 不在 PATH | 本机只做 CPU 小样例；正式预算由服务器 GPU profile 确定 |

目标站固定为：US-Uaf、US-Los、SE-Deg、FI-Sii、US-Twt、FI-Si2、CA-SCB、NZ-Kop、FI-Lom、JP-Mse、JP-BBY、BR-Npw、US-Tw4、US-WPT、US-Myb、US-Tw1、US-OWC。

**2. 优先级与阶段验收**

P0—P3 是主线的执行顺序；P4 是有针对性的增强项。阶段是否通过由数据完整性和实现正确性决定，不以取得显著优势为验收标准。

| 阶段 | 要完成的事 | 必须产物 | 进入下一阶段的条件 |
|---|---|---|---|
| P0：可靠性与数据审计 | 清理实验访问逻辑、显式模型清单、时间特征、种子、原始数据和元数据审计 | inventory、环境锁定、回归测试、代码/数据哈希 | 无标签泄漏；历史文件不影响新结果；结果可追溯 |
| P1：统一补缺任务与基线 | 四段时间划分、完整时间窗、配对掩码、统一预测接口、线性/MDS/树/SAITS 基线 | splits、masks、support、基线适配器、smoke/profile 报告 | 各方法评分点相同；窗口不跨 split；小实验端到端成功 |
| P2：预训练与公平对照 | 源站预训练、从头训练、延长训练、源数据联合训练 | source_manifest、checkpoint、学习曲线、目标站适配结果 | 预算和选择规则冻结；训练状态可复现；无未披露的源站重叠 |
| P3：正式实验与论文证据 | 主比较、按长度分析、现实缺测评估、独立校准、完整块积分及统计 | 逐点预测、配对效应表、六张主图与支持度表 | 所有结论能从冻结预测重算；缺失结果和失败条件完整披露 |
| P4：强化适用边界 | 数据效率、上下文长度、双向/因果、变量分组、地理分离敏感性 | 对应的增量实验和补充图 | 先选择能回答核心问题的少量实验，避免无目的全排列 |

**3. P0：按文件落实可靠性修改**

| 文件 | 当前问题或限制 | 具体修改与验收 |
|---|---|---|
| `prepare_data.py` | 只提取硬编码 17 站；源目录固定；没有归档哈希及完整 QC 记录 | 参数化源目录、站点清单和新输出根；记录 zip/HH 文件哈希、数据政策、列、时间范围、观测数；保留用于审计的 QC 元数据；目标始终使用未填补 FCH4 |
| 新增 `preprocess/metadata.py` | 尚无可靠站点元数据映射 | 解析 LAT/LON、生态类型、数据政策和探头深度；本地元数据存在制表符内容与 CSV 封装混合，须验证列映射及站点唯一性；单位可疑或缺失时标记待核验，不猜测换算 |
| `predictors/process.py`、`models/base.py` | delta 每次以当前输入首行归零；all 会纳入原始数值时间戳；训练无缺测时不建 imputer，预测出现 NaN 可能出错 | 固定并序列化时间参考；新协议使用周期时间特征、显式列白名单；预处理对象只在 fit 拟合，预测总是使用该对象；全缺失通道策略写入状态；不再由预测批次重新定义特征 |
| `models/base.py`、`models/models.py` | 插补和缩放先于内部 CV 拟合；缺少统一随机种子 | 若保留 CV，预处理放进每个 fold 内的 Pipeline；AFM 模式采用独立 selection 段选模，不混用原来的随机 CV 得分；传递 random_state、torch seed、numpy RNG 并记录后端 |
| `models/ensemble.py` | glob 所有 pkl，包括历史额外模型 | 根据 `run_manifest.json` 显式加载成员 ID；校验数据、特征、split、代码和配置哈希；数量或身份不符即报错；不删除旧文件 |
| `train/train.py` | 自定义模型参数未传递；新任务没有显式验证窗口 | 添加经过校验的模型参数对象和 `validation_data`；未知参数报错；保存 best/last checkpoint、实际更新数、选模分数和预算；resume 必须匹配 manifest |
| `test/test.py`、`gapfill/gapfill.py` | predictors 与 predictors_paths 使用 AND 判断，单独提供文件时可能被忽略 | 使用明确的优先级解析；每个模型单独枚举可用子集，不沿用第一个模型的目录列表；请求子集缺失时报错 |
| `test/test.py` | train/valid 分支循环中覆盖 scores，最终可能只汇总最后一组 | 累积每组分数后汇总；记录分组 ID；用不同已知误差的两组样例验证 |
| `test/test.py`；新增 `calibrate/calibrate.py` | 测试残差用于标定 | calibration 阶段写入包含 split/model/distribution/hash 的参数文件；test 只读取冻结参数；测试标签改变不能改变校准参数 |
| `gapfill/gapfill.py` | 年预算 std 计算把集成均值列也作为成员；normal 的成员扩散直接乘尺度因子 | 成员列表必须显式，不包含均值列；normal 与 Laplace 的尺度解释分别核验；积分采用时间戳和实际 dt；缺测和不完整时段不能被 sum 隐式当作零 |
| `setup.py`、环境文件、`step*.sh`、`RUN.md` | 新依赖不完整；脚本强制覆盖；描述与模型数不一致 | 新增独立 AFM CPU/GPU 环境记录、本机 PowerShell 和服务器 Bash 入口；默认不覆盖；写清 PyTorch/SAITS/MDS 的实际版本、设备和运行模式；历史脚本保留为 legacy |

P0 的关键测试放在新增 `tests/test_afm_integrity.py` 等文件，至少覆盖：隐藏标签替换不改变输入或预测；相同时间特征不随批次变化；预测期 NaN 可处理；校准与测试分离；额外 pkl 不进入 ensemble；指定 predictor 文件生效；多组得分确实聚合；常数通量积分单位正确。不要加载或运行已有大模型来代替这些小而明确的测试。

**4. P1：冻结统一的数据和任务协议**

4.1 数据与源站。

- 目标站固定为上述 17 站；不依据模型成绩删站。
- 源站从 81 个归档中筛选，排除全部目标站、同一观测站的别名/重复归档、距任一目标站不足 50 km 的站点，以及数据政策不符合拟发布方式或时间记录无效的站点。坐标缺失不能视为通过距离检查。
- 主源站池使用湿地与稻田等预先定义的生态类型；湖泊、排水地和 upland 的纳入策略写成明确名单规则。主方案不默认混入湖泊与 upland；生态扩展属于 P4。
- 初始数据量门槛为源站 fit 段至少 2,000 条真实 FCH4，且有可用于选模的窗口。门槛只是可训练性规则，须报告每一步排除数。
- 同一特征组、种子共用一个源 checkpoint，供全部目标站适配。目标站任何标签、目标站 selection/calibration/test 都不参与源 checkpoint 选择。
- 源站、目标站均按各自 fit 段计算缩放与插补状态；跨站预训练按站点均匀抽样，防止长记录站点支配训练。当前任务是有监督目标站适配。

4.2 时间划分。

- 按完整时间轴连续划分 fit/selection/calibration/test = 60%/15%/10%/15%；边界按时间戳保存，所有窗口完全位于所属段。
- 不删除 FCH4 缺测行；时间戳是索引，缺测仍占据半小时位置。不得在删掉观测行的表上把连续行号解释成连续半小时。
- 各段样本和季节支持先审计。数据不足的“站点×长度”条件标记 unavailable，不能用复制窗口、移动边界或填补真值制造支持。
- 在开发过程中只使用 fit/selection 诊断模型。正式 test 指标在实现、预算和主比较冻结后统一输出。因本地旧版已分析过全时段数据，不能宣称这些历史时段从未被探索；有可获得的新年份时另设最终确认集，新掩码复验仍标为内部稳健性分析。

4.3 两组新的特征。

| 协议特征组 | 变量 | 与旧版的关系 |
|---|---|---|
| `met_time_v2` | TA_F、SW_IN_F、VPD_F、WS_F、PA_F；年周期与日周期 sin/cos；环境变量可用性标记 | 显式增加 VPD 以支持标准 MDS 对照；不是旧 meteorological.txt，也不沿用旧 knox 名称 |
| `soil_hydro_v2` | met_time_v2，加统一映射的土温、水位和土壤水分及可用性标记 | 不使用旧 all 的任意列扩展；缺失通道按 fit 状态处理 |

土温先根据元数据选择一致深度规则，并输出每站的实际深度；元数据无法核实时保留缺失标记。水位单位、参考面和方向必须核对。所有 `FCH4*` 派生填补列均不得进入环境特征。可见 FCH4 仅经受掩码控制的专用通道进入序列模型或锚点基线。保留合理负通量，不用任意截零改善评分。_F 气象变量的上游填补来源和使用范围需要披露。

4.4 时间窗与缺口。

- 默认完整窗口为 384 个半小时（8 天）；缺口长度固定为 [1, 12, 48, 144, 336]，即 [0.5 h, 6 h, 1 d, 3 d, 7 d]。
- 同时保存 `observed_mask`、`artificial_gap_mask`、`visible_mask`、`score_mask`、`padding_mask`。评分只发生在原本有观测且本次被隐藏的位置。
- 一个实验场景隐藏整个指定时间段的 FCH4；自然缺测继续保持不可见。所有模型共享 scene_id 和掩码。
- 固定长度基准中，每个 gap 是独立场景；现实缺测实验则一次隐藏多个缺口，所有方法必须共享这一联合掩码，不能把另一个被隐藏缺口当作上下文。
- 每个站点、split、长度、mask seed 最多抽取 32 个不重叠人工缺口；同一条件不重复使用缺口凑数。跨长度或跨种子可以重用时段，但统计上不当作新的独立站点。
- 主点误差实验的真实观测支持阈值为缺口内至少 25%；另报告至少 50% 的敏感性分析。该阈值描述“在哪些已知点上可评分”，不代表缺口有 25% 的值输入给模型。
- 至少 5 个独立缺口才进入站点×长度的主要汇总；1–4 个只作描述，0 个不评分。每张图显示有效站点和缺口数。该门槛不是可靠置信区间的数学保证。
- 保存名义长度、插入后实际连续缺测跨度、左右锚点距离、可见观测数和支持比例。验证训练窗口内多个人工 mask 的联合效果。
- BERT、线性插值、XGBoostAnchors、SAITS 获取同一允许的局部上下文；普通 XGB 只用逐点环境特征。历史 fit 数据只能通过事先定义的训练/参考库使用，不能由某个基线额外读取窗口外测试通量。

4.5 本地观测支持的预检查。

本次按末尾 15% 时间轴、8 天窗口、遍历所有合法居中缺口起点并贪心选取不重叠缺口进行只读扫描，尚未追加正式 QC 或锚点条件。因此下表是资源规划依据，不是最终实验抽样结果。

| 长度 | 至少有 1 个完整真值缺口的站点数 | 不重叠完整真值块总数 |
|---|---:|---:|
| 1 天 | 11 | 280 |
| 3 天 | 7 | 22 |
| 7 天 | 1（US-Myb） | 2 |

在 25% 观测支持阈值下，3 天和 7 天各有 16 个站点可提供至少 5 个块；JP-Mse 分别只有 4 个和 1 个。不能声称所有长度都已有 17 站充分支持。正式扫描还必须覆盖 selection 与 calibration；不要把这些计数当作教师稿件结果。

**5. P1—P2：模型接口和训练实现**

| 修改/新增模块 | 职责与接口要求 |
|---|---|
| 新增 `preprocess/splits.py`、`windows.py`、`masks.py` | 生成 timestamp-based splits；按需读取完整窗口；可复现抽样并保存掩码；提供所有模型共用的 Scene 对象 |
| `models/transformer.py` | 提取可复用 encoder；新增窗口训练和 `predict_scene(scene)`；训练/验证重建完整隐藏块；不再只依靠保存训练行作为预测上下文 |
| `models/transformer.py` | 禁止通过 clip 边界重复真实目标；用 padding mask 或拒绝不完整窗口；禁止重复时间戳的训练锚点暴露 query 标签；外部 selection 完全取代当前重叠窗口内部选模 |
| 新增 `train/pretrain.py` | 按源站抽样、源站 selection 选 checkpoint；保存 state_dict、特征 schema 和训练配置，不把任何目标站数据装进源 checkpoint |
| `train/train.py` | 区分 scratch/pretrained/joint 的初始化与训练策略；显式重置适配 optimizer；各组共享目标站 fit 和 selection 场景；批次、随机数状态和 checkpoint 可恢复 |
| 新增 `models/baselines.py` | 线性插值和 XGBoostAnchors；锚点包含左右最近真实可见通量及距离/可用标记；训练锚点同样通过人工缺口生成，不能读取样本自己的 y |
| 新增 `models/saits_adapter.py` | 使用官方 SAITS/PyPOTS 实现，锁定版本；统一外部 mask 与评估接口；记录原生 loss/masking 与本项目的差异，不把自写 Transformer 改名为 SAITS |
| 新增 `models/mds_adapter.py` | 接入经过核验的 MDS 实现（如 REddyProc 的 MDS）；明确使用 TA/SW_IN/VPD、参考数据范围和失败回退；不允许库内部读取隐藏 FCH4；额外 R 环境写入锁文件 |
| 新增 `experiments/config.py`、`runner.py`、`__main__.py` | 严格配置解析、计划展开、数据与代码哈希、失败记录、checkpoint resume、run_id 隔离；不静默吞掉 kwargs |
| `models/models.py` | 注册新的 AFM 模型策略；保留旧 bert/gpt 类和读取兼容性，AFM 因果对照命名为 FluxCausal；不把没有递归生成的模型写成自回归 GPT |

主线从原有 Transformer 容量起步：d_model=96、nhead=4、num_layers=3、feedforward=192、dropout=0.1、相对时间频率数=6；将观测行窗口改为规则半小时时间窗。容量在预算对照之间固定。

初始训练预算草案：source pretrain 4,000 次有效 optimizer 更新；target adaptation 1,000 次；长训练 scratch 5,000 次。微批量 4、梯度累积 4，有效 batch=16；AdamW，lr=5e-4，weight_decay=0.01，clip_norm=1.0，每 100 次更新验证。FP32 作为初始参考；任何混合精度调整都需要数值检查与记录。这里的步数是 pilot 起点，不是已证明收敛的设置。

训练预算冻结规则：只观察 selection。若关键 pilot 配置的最佳 checkpoint 持续落在末尾，按预定 2 倍上限延长相应预算并重新检查；冻结后各配对模型用同一适配上限。若资源不足以验证充分训练，结论限定为固定计算预算效果。实际完成步数、早停点及最优点位置全部报告。

主基线使用独立 selection 段选择参数，不使用 test。XGB 初始 12 组有种子的候选来自 n_estimators=[100,300,500]、max_depth=[3,6,10]、learning_rate=[0.03,0.1]，其他采样参数固定并记录。XGBAnchors 同等候选预算。SAITS 先核验官方配置，再用相同的外部 selection 目标选择少量候选（例如两个学习率×两个容量）；不能因基线训练失败或未收敛而直接保留一个较差设置。

序列模型与基线的最终评分使用同一指标。训练损失可以不同，但必须明确披露；若要归因于架构，再新增匹配损失和掩码的消融。

**6. 具体实验清单和规模**

三个正式 run seed 为 101、202、303，分别派生 training/masking/subsampling RNG；配对方法共享 mask seed。smoke 使用 seed=11，结果不得进入论文。每个 run seed 是重复实验，不默认把三个种子集成为一个模型；需要集成时另设 experiment_id 并对所有方法明确成员规则。

| ID / 优先级 | 实验配置 | 训练或评估规模 | 必须输出 |
|---|---|---|---|
| E00 / P0 | 旧数据和模型清单审计；17 站时间/QC/变量/支持度；81 归档源站筛选 | 只读扫描，不训练 | `inventory.csv`、`site_roles.csv`、`support.csv`、`legacy_model_audit.csv` |
| E01 / P1 | US-Myb、US-Uaf；met_time_v2；seed 11；linear、xgb_anchor、bert_scratch、bert_pretrained；source 40 / target 20 步 | 功能测试；源站仍须排除全部目标站 | `smoke_checks.json`、小预测样例；不报告科学排名 |
| E02 / P1 | US-Myb、SE-Deg、US-Uaf；仅 fit/selection；按默认容量和候选预算 profile | 每方法至少测训练与预测；不读取正式 test 分数 | `runtime_profile.csv`、学习曲线、正式时长估算 |
| E10 / P2 | 17 站×2 特征组×3 seed；linear、mds、xgb、xgb_anchor、saits、bert_scratch、bert_pretrained | 最多 714 个模型/站点/特征/seed 评估单元；优化训练约 510 个最终目标模型，另 6 个共享 source checkpoints；不含调参开销 | 主性能表、站点配对收益、按长度差异、逐点预测 |
| E11 / P2 | 同 E10，增加 bert_scratch_long；5,000 步起点，与 pretrain+adapt 总步数对照 | 102 个新增目标模型 | 预训练收益对计算预算的敏感性、成本表 |
| E12 / P2 | 同 E10，增加 bert_joint；同一源池和目标 fit；总计 5,000 步，source/target 抽样比初设 4:1 | 102 个新增模型；该模型包含目标站，不能跨目标共用 | 额外源数据与分阶段训练的对照结果 |
| E20 / P3 | 冻结 E10–E12 权重，在五种固定长度和观测支持阈值上评分 | 通常无需重训；相同 scene 下配对比较 | 长度效应图、锚点距离图、样本支持表 |
| E21 / P3 | 从 fit 段学习自然缺测长度分布；在 test 段联合隐藏约 10%/30% 原有观测，按 seed 重复 | 冻结权重；对超过模型适用范围的缺口明确标记并单独计数 | 现实缺测加权结果、已覆盖/未覆盖缺测时长占比；不截断长缺口后冒充全长评价 |
| E22 / P3 | calibration 段确定残差区间，test 评价 50/80/90/95% 覆盖；完整真值块另算积分 | 所有主要方法；尽量利用保存预测，不重复模型推理 | calibration curves、interval score、block budget errors、有效校准块数 |
| E30 / P4-优先 | met_time_v2；目标 fit 数据比例 10/25/50/100%；bert_scratch 与 bert_pretrained；17 站×3 seed | 100% 复用 E10；新增最多 306 个适配模型 | 数据效率曲线；缩放仅使用当次允许的训练观测；两方法训练观测一致 |
| E31 / P4 | 在预先选定三个生态诊断站上比较窗口 384/768，采用匹配训练设置；另做固定两侧上下文长度 | 局部诊断先行；若作跨站主张再扩至所有支持站 | 窗口敏感性图与实际锚点支持；不同窗口比较只使用共同可评估 query |
| E32 / P4 | FluxBERT vs FluxCausal，分别 scratch/pretrained，容量与 mask/loss 尽量匹配 | 先 met_time_v2；因果模型需独立 source checkpoint | 注意力方向消融；不声称递归 GPT 对比 |
| E33 / P4 | 逐组增加 TS/WTD/SWC；分析缺测率、探头深度与源目标分布差异 | 先按预先定义的支持站点开展 | 变量可用率热图、组消融、负迁移案例 |
| E34 / P4 | 将源目标排除半径扩大至 300 km，重新筛选源池和预训练 | 与只对目标站做空间聚类 bootstrap 分开 | 迁移地理边界敏感性；报告源样本量变化 |

714 是待执行配置上限，不是独立统计样本数或已完成模型数。linear 不训练且可跨特征组复用相同预测；MDS 可能只需参考库和固定参数。每个模型针对全部缺口长度评分，不能再乘 5 并说成需要五套独立训练。所有调参 fit、source checkpoint 和失败重跑单独计入成本。

E12 中联合训练与分阶段训练的 source/target 暴露次数应记录；若 checkpoint 选择或早停导致计算不等，报告实际差异。预训练成本同时给出一次性成本、单站适配成本及在 17 站复用后的摊销成本。

E30 的抽样单位为完整时间块，可按季节分层；缩小可训练标签集不能修改固定 selection/calibration/test 的上下文定义。训练子集的时间覆盖与观测数一起报告，避免把样本量效应和季节覆盖效应混为一谈。数据效率主图采用站点内原单位 MAE 或相对同数据量 scratch 的 MAE 改善率；不要用随训练子集变化的标准差造成跨比例曲线的假改善。若附报统一尺度 NMAE，固定参考标准差只供评分器使用，不能进入少数据模型的缩放、训练或选模。

**7. P3：评价、校准、统计和累计通量**

- 主点指标为 MAE / fit 段 FCH4 标准差。分母由 fit 确定并在组内固定；保留旧 NMAE 作为 legacy 指标，不混用定义。附报原单位 MAE、RMSE、有符号 bias、R² 和 Pearson r；pr² 不能代替 R²。
- 汇总顺序为同站/同 seed/同长度的 gap 均值→seed 均值→站点配对差。长度总体平均仅在共同支持的长度集合上计算，并明确站点组成；另报长度等权、点加权及现实缺测加权结果。
- 主要比较 F1：pretrained 对 scratch、scratch_long、joint，跨两组特征共 6 个配对检验。长度假设 F2：pretrained 对 linear，在 3 天/7 天和两组特征上共 4 个预先声明检验；其他长度完整展示并作为次要结果。F3：对 SAITS、XGBAnchors、MDS 的两特征组比较为次要比较族。分别声明各比较族并使用 Holm 校正，报告效应和未校正区间的含义。
- 统计重复单位为站点；对同站的种子和重叠时段先聚合。采用 5,000 次站点 bootstrap，另做由坐标构建的空间簇重采样。簇数量由本地元数据计算，不照搬教师稿件。样本不足时报告效应和支持数，不输出夸大的显著性结论。
- 校准由独立 calibration 段完成，初版使用透明的经验绝对残差区间；同时开展保留时间依赖的块残差方案。按缺口长度记录独立校准块数量；少于 20 块的尾部校准标为低支持，仅作探索，该门槛不提供覆盖保证。不得用 test 残差调整区间。
- 评价覆盖率、平均宽度和 interval score，并按长度及季节诊断。多个相邻半小时不是独立校准块；不能把有效点数当成独立样本数。
- 完整缺口通量积分仅对 score_mask 覆盖全部缺口时计算。其余输出 `observed_support_integrated_error`，不可写成完整缺口预算。
- 单位固定为通量 nmol CH4 m^-2 s^-1；主要积分 g CH4 m^-2，采用实际时间步长和明确的 CH4 摩尔质量。若同时输出 g CH4-C m^-2，另列换算与单位，不混用原项目的碳质量与甲烷质量。
- 积分区间必须在 calibration 的完整块或相关残差序列上确定，再到 test 完整块检验；不能直接求和逐点 95% 半宽，也不能把均值预测额外算作 ensemble 成员。
- 现有完整 7 天 test 块只涉及 1 站，不能支持跨站 7 天预算可靠性。可扩展独立年份/站点的完整观测窗口；若仍不足，论文只主张点重建和有支持的块积分。自然缺测年度总量只能作方法敏感性展示，不能声称观测真值验证。
- 预测失败、回退和缺失站点必须可见。预先定义线性单侧延续及无锚点回退，MDS 也需明确失败策略；不得悄悄删除困难 query，使某方法看起来更好。

**8. 每次运行的落盘结构和最小字段**

```text
data/afm_runs/<run_id>/
  protocol.json                 # 冻结配置及状态
  run_manifest.json             # git revision + 工作区 diff hash + 配置/数据/掩码哈希
  environment.json              # Python/依赖/OS/CPU/GPU/精度模式
  inventory.csv
  site_roles.csv                # target/source/excluded + 理由、坐标、政策
  feature_map.csv               # 原列、标准列、单位、深度、fit 可用率
  splits.csv                    # site、split、起止时间
  masks/                        # 固定 scene_id、掩码、支持条件
  support.csv
  checkpoints/source/
  checkpoints/target/
  training_curves.parquet
  predictions.parquet
  calibration.json
  metrics_by_gap.csv
  metrics_by_site.csv
  paired_contrasts.csv
  integrated_errors.csv
  failures.csv
  figures/
```

`predictions.parquet` 至少包含 experiment_id、run_id、site、feature_group、model_id、train_seed、mask_seed、split、scene_id、timestamp、nominal_gap_steps、realized_gap_steps、originally_observed、score_mask、y_true、y_pred、区间端点和 calibration_id。每个被隐藏真值只进入评分输出，不进入预测对象。训练与评估数据访问层应物理区分 query 真值和模型输入。

`metrics_by_gap.csv` 补充 n_scored、truth_fraction、left/right_anchor_distance、n_visible、fallback_count、完整预算是否可识别。`training_curves.parquet` 记录 effective_step、loss、validation_score、lr、wall_seconds、best_step。采用同一批保存预测生成全部图和表，禁止报告脚本硬编码结论或数字。

**9. 必须生成的图表及来源**

| 编号 | 主图/表内容 | 数据来源与绘图要求 | 支持的结论 |
|---|---|---|---|
| Fig. 1 | 目标/源站地图、筛选流程、四段时间划分与掩码示意 | site_roles、splits、support；明确目标站数与实际源站数 | 数据来源、迁移设定与信息边界 |
| Fig. 2 | 每站 pretrained−scratch 和 pretrained−scratch_long 的 NMAE 差值 | paired_contrasts；零线、区间、原单位误差辅助面板；全部站点展示 | 预训练收益及训练预算边界 |
| Fig. 3 | 缺口长度×方法的误差，及相对线性插值的配对差值 | metrics_by_gap/site；每个长度标站点/缺口数；两特征组分面 | 方法适用长度与不确定性 |
| Fig. 4 | 现实缺测实验表现与按实际缺测构成加权的收益 | E21；展示超过支持范围的缺口时长占比 | 基准优势是否转化为实际填补收益 |
| Fig. 5 | 50/80/90/95% 校准曲线、按长度覆盖率、宽度/interval score | calibration/test 严格分开；附独立校准块数 | 区间是否可信及在哪些条件下失效 |
| Fig. 6 | 完整块积分误差与 observed-support 积分误差分开；配生态案例 | integrated_errors；不足两站不画跨站 CI；案例按生态/支持规则事先选择 | 通量积分效用与证据范围 |
| Table 1 | 站点、生态类型、时段、真实观测数、变量/QC/源目标角色 | inventory、feature_map | 数据可复现性 |
| Table 2 | 主模型性能、配对效应、站点胜负数、校正 p 值、计算成本 | metrics、contrasts、runtime | 有限且准确的总体比较 |
| Table 3 | 每站×长度的 test/calibration 支持、完整真值块数 | support | 防止把少量长缺口结果外推 |
| Fig. S1 | source/target 学习曲线及最优点是否落在预算末尾 | training_curves | 优化充分性 |
| Fig. S2 | 源目标变量可用率、单位/探头深度及分布差异 | feature_map、fit diagnostics | 变量增益或负迁移解释 |
| Fig. S3 | P4 数据效率曲线；完成 E30 时可升为主图 | E30；共同目标适配数据与固定评价集 | 少数据目标站的实用价值 |
| Fig. S4 | 窗口、因果方向、空间排除及 QC 敏感性 | 对应 P4 实验，各自标明样本量 | 适用边界 |

新增 `report/make_afm_figures.py` 和 `report/make_afm_tables.py`，与旧报告脚本区分。图输出 PDF/SVG 与至少 300 dpi PNG；每张图同时保存用于作图的汇总数据。图题必须是变量/比较的描述，不能事先写成“Transformer 全面领先”。

**10. 开发顺序、计划接口与资源决策**

按下面六个可审查的小阶段推进，先通过一阶段再扩大计算：

1. M0：P0 数据/模型/元数据清单、配置及关键回归测试。
2. M1：splits/windows/masks/Scene 接口、支持度审计；只用简单确定性预测器检查。
3. M2：改造 Transformer 窗口训练和预测；接入 linear/XGBAnchors/SAITS/MDS；E01 全流程 smoke。
4. M3：源站预训练与 target adaptation、joint、long-scratch；E02 profile 与 selection-only 预算诊断。
5. M4：冻结协议和计算环境，执行 E10→E11/E12；统一独立校准，再执行 E20/E21/E22。
6. M5：重算全部指标、图表和失败支持；选择 E30 等最有信息量的 P4 项目。

拟新增命令接口（当前不存在，完成 M0—M3 后才可运行）：

```powershell
python -m fluxgapfill.experiments audit --config configs/afm/base.json
python -m fluxgapfill.experiments prepare --config configs/afm/base.json
python -m fluxgapfill.experiments run --config configs/afm/smoke.json
python -m fluxgapfill.experiments profile --config configs/afm/pilot.json
python -m fluxgapfill.experiments freeze --config configs/afm/main.json
python -m fluxgapfill.experiments run --config configs/afm/main.json --resume
python -m fluxgapfill.experiments calibrate --run_id <run_id>
python -m fluxgapfill.experiments evaluate --run_id <run_id>
python -m fluxgapfill.experiments report --run_id <run_id>
```

配置字段草案保存在同目录 `afm_protocol_draft.json`。实现时生成经过 schema 验证的 `configs/afm/*.json`，不要把草案当成现有程序已经支持的配置。源站清单、元数据映射与环境锁必须先补全，正式运行不能静默采用空值。

执行配置分为两个 profile：

| 配置 | 本机 `local_smoke` | 服务器 `server_gpu` |
|---|---|---|
| 用途 | 单元/集成测试、2 站小样例、短训练 | GPU smoke、E02 profile、全部正式实验 |
| 设备 | CPU，DataLoader workers=0 | 显式 CUDA；启动时验证 torch.cuda.is_available，失败即报错，不静默回退 CPU |
| 预算 | source 40 / target 20 更新；结果不得进论文 | pilot 冻结后的完整预算 |
| 路径 | 可用当前 Windows 数据路径 | 通过 server 配置覆盖 archive_root、metadata_path、target_root、output_root；训练代码不得硬编码 E 盘 |
| 微批量 | 可降低至 1–2，仅用于功能验证 | 按显存测 micro batch，保留相同有效 batch；梯度累积可调 |
| 输出 | 独立 smoke run_id | 正式 run_id、逐任务日志、失败清单、best/last checkpoint、校准和预测文件 |
| 发布/同步 | 代码、测试、配置模板和说明进入仓库 | 数据、模型及大预测文件在服务器独立存放；不依赖拉取本地历史 pkl |

拟新增 `scripts/afm_smoke.ps1`、`scripts/afm_server.sh` 与 `configs/afm/server.example.json`。服务端脚本接收配置和 run_id，支持只运行 pretrain/train/calibrate/evaluate/report 某阶段；普通进程、tmux 或 Slurm 均可调用同一脚本，不假定已安装作业调度器。GPU profile 应记录设备名、显存、驱动、CUDA、torch、精度、峰值内存、每步耗时；估时必须在服务器上测，不能按本机 CPU 耗时直接外推。

服务器第一次完整运行之前，先在相同冻结小样例上执行 CPU/GPU 预测与 mask 校验，验证保存/加载、数值有限性及允许容差；不承诺不同设备训练逐位相同。checkpoint 使用可迁移 state_dict，加载时显式 map_location；源 checkpoint 不绑定原工作目录。CPU smoke 权重不得当作正式预训练 checkpoint 使用。

resume 保存并恢复 optimizer、scheduler、有效更新数及随机数状态；运行中断只续跑未完成任务。源 checkpoint 完成并校验后才展开目标适配。单 GPU 初版顺序运行训练任务，CPU 树模型避免外层/内层双重无限并行；多 GPU 任务分配在单 GPU 链路验证后添加。只依据实测报告总时长，不承诺未经测量的“几小时跑完”。

保留 `data/<site>/models`、原始 CSV 和现有报告；新实验只写 `data/afm_runs/<run_id>`。本地尚未提交的改动属于当前工作区，记录其 diff hash；不将 git HEAD 单独当作完整实验代码版本。resume 必须检查配置/代码/原始数据/掩码/成员一致，不能只凭“文件存在”跳过。

**11. 投稿前的完成标准**

- [ ] 同一场景输入与评分点可核查；改变隐藏 FCH4 不改变预测输入；无训练、选模、校准、测试边界混淆。
- [ ] source checkpoint 与全部目标站隔离；源站数量、筛选条件、实际观测量和政策明确。
- [ ] scratch、pretrained、long-scratch 和 joint 的预算、收敛状态及数据访问差异披露。
- [ ] 线性、MDS、XGBAnchors 与 SAITS 的实现、调参、mask 和失败策略可复现。
- [ ] 每项主结论有配对效应、区间和有效站点数；种子与配置数未充当独立站点数。
- [ ] 长缺口与累计通量结论不超出完整真值支持；年度实测准确度未被未经验证地宣称。
- [ ] 区间校准不使用 test；覆盖率不足如实呈现，不能用扩大区间后重评同一 test 来制造达标。
- [ ] 从保存的预测一条命令可重建正文图表；源码、环境、元数据与结果包能对应同一 run_id。

设计参考：Irvin et al. (2021), https://doi.org/10.1016/j.agrformet.2021.108528；Delwiche et al. (2021), https://doi.org/10.5194/essd-13-3607-2021；SAITS 官方实现 https://github.com/WenjieDu/SAITS；Vekuri et al. (2025), https://doi.org/10.1016/j.agrformet.2025.110558。依赖的具体 API 与版本在实施时核验并锁定。以上是研究与工程计划，不是 AFM 对每项实验的强制规定。
