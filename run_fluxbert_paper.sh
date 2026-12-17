#!/usr/bin/env bash
# ==============================================================================
# FluxBERT 论文全流程一键脚本（专为 tmux 前台运行设计，无需 nohup）
#
# 用法（在服务器项目根目录的 tmux 会话内直接运行）：
#   tmux new -s fluxbert
#   bash run_fluxbert_paper.sh                 # 顺序跑完所有步骤（支持中断续跑）
#
# 常用环境变量（按需覆盖，不设即用默认）：
#   DATA_DIR=data/FLUXNET_CH4                  # FLUXNET-CH4 ZIP 与元数据目录
#   DEVICE=cuda                                # cuda 或 cpu（仅 smoke 用 cpu）
#   CUDA_VISIBLE_DEVICES=0                     # 指定单张 GPU
#   BATCH_SIZE=64                              # 可选：覆盖各配置的默认 batch_size（不设则用配置默认）
#   ACCUMULATE=1                               # 可选：覆盖各配置的默认 accumulate（不设则用配置默认）
#   RUN_SAITS=1                                # 1=已装 pypots 时自动跑 SAITS，0=跳过
#   RUN_SCALING=1                              # 1=跑 12L/24L 规模消融，0=跳过
#   RUN_EXP4=1                                 # 1=跑 14 天长缺口实验，0=跳过
#   RUN_SOIL=1                                 # 1=检测到 feature_map_verified.csv 时自动跑 Group 2
#   SKIP_TESTS=0                               # 1=跳过启动前 pytest 自检
#
# 也可单跑某一阶段：
#   bash run_fluxbert_paper.sh [all|check|exp12|exp3|exp4|saits|scaling|soil|extra_ml|bilstm|mds|extra|afm_diag|smoke]
# ==============================================================================
set -euo pipefail

STAGE="${1:-all}"
DATA_DIR="${DATA_DIR:-data/FLUXNET_CH4}"
DEVICE="${DEVICE:-cuda}"
EXP12_RUN_ID="${EXP12_RUN_ID:-fluxbert_exp1_2_baseline_v1}"
BATCH_SIZE="${BATCH_SIZE:-}"
ACCUMULATE="${ACCUMULATE:-}"
RUN_SAITS="${RUN_SAITS:-1}"
RUN_SCALING="${RUN_SCALING:-1}"
RUN_EXP4="${RUN_EXP4:-1}"
RUN_SOIL="${RUN_SOIL:-1}"
SKIP_TESTS="${SKIP_TESTS:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p logs
LOG_FILE="logs/fluxbert_${STAGE}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

banner() {
  echo ""
  echo "======================================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
  echo "======================================================================"
}

preflight() {
  banner "Step 0: 环境、数据与 GPU 预检 (Log: $LOG_FILE)"
  echo "Host      : $(hostname)"
  echo "Directory : $(pwd)"
  echo "Git HEAD  : $(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
  echo "Stage     : $STAGE | Device: $DEVICE | Data: $DATA_DIR"
  echo "Python    : $(which python) ($(python --version 2>&1))"

  if [[ ! -d "$DATA_DIR" ]]; then
    echo "ERROR: 数据目录不存在: $DATA_DIR" >&2
    exit 1
  fi

  if [[ "$DEVICE" == "cuda" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv
    fi
    python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0), '| bf16:', torch.cuda.is_bf16_supported())"
  else
    python -c "import torch; print('PyTorch:', torch.__version__, '| CPU mode')"
  fi

  if [[ "$SKIP_TESTS" != "1" ]]; then
    banner "Step 1: 启动前核心单元测试 (tests/test_fluxbert_paper.py)"
    python -m pytest tests/test_fluxbert_paper.py -q
  fi
}

run_cfg() {
  local label="$1"
  local cfg="$2"
  shift 2
  local extra=()
  if [[ -n "$BATCH_SIZE" ]]; then extra+=(--batch-size "$BATCH_SIZE"); fi
  if [[ -n "$ACCUMULATE" ]]; then extra+=(--accumulate "$ACCUMULATE"); fi
  banner "$label  [$cfg]"
  python run_afm.py --protocol external --config "$cfg" --data-dir "$DATA_DIR" --device "$DEVICE" "${extra[@]}" "$@"
}

step_check() {
  banner "Step 2: 冻结 17 目标站 + 24 非管理性自然湿地源站核验"
  local extra=()
  if [[ -n "$BATCH_SIZE" ]]; then extra+=(--batch-size "$BATCH_SIZE"); fi
  if [[ -n "$ACCUMULATE" ]]; then extra+=(--accumulate "$ACCUMULATE"); fi
  python run_afm.py --protocol external \
    --config configs/afm/fluxbert_exp1_2_baseline.json \
    --data-dir "$DATA_DIR" \
    --run-id "$EXP12_RUN_ID" \
    "${extra[@]}" \
    --check
  python -c "
import pandas as pd
r = 'data/afm_runs/${EXP12_RUN_ID}'
t = pd.read_csv(f'{r}/target_sites.csv')
s = pd.read_csv(f'{r}/source_sites.csv')
u = pd.read_csv(f'{r}/unsupported_splits.csv')
print(f'Verified -> Targets: {len(t)} | Unmanaged Sources: {len(s)} | Min dist: {s.nearest_target_km.min():.1f} km | Unsupported splits: {len(u)}')
assert len(t) == 17 and len(s) >= 20 and len(u) == 0, 'Inventory check failed!'
"
}

step_exp12() {
  run_cfg "Step 3: Exp 1 (100% 基准对比) + Exp 2 (严格 Zero-Shot / Target-Scale)" \
    configs/afm/fluxbert_exp1_2_baseline.json \
    --run-id "$EXP12_RUN_ID"
}

step_exp3() {
  run_cfg "Step 4a: Exp 3 Few-Shot 10% (复用 $EXP12_RUN_ID 预训练权重)" \
    configs/afm/fluxbert_exp3_frac10.json \
    --source-run-id "$EXP12_RUN_ID"
  run_cfg "Step 4b: Exp 3 Few-Shot 25% (复用 $EXP12_RUN_ID 预训练权重)" \
    configs/afm/fluxbert_exp3_frac25.json \
    --source-run-id "$EXP12_RUN_ID"
  run_cfg "Step 4c: Exp 3 Few-Shot 50% (复用 $EXP12_RUN_ID 预训练权重)" \
    configs/afm/fluxbert_exp3_frac50.json \
    --source-run-id "$EXP12_RUN_ID"
}

step_exp4() {
  run_cfg "Step 5: Exp 4 14天连续缺口 (30天上下文窗口=1440步, CUDA AMP)" \
    configs/afm/fluxbert_exp4_14d.json
}

step_saits() {
  if python -c "import pypots" >/dev/null 2>&1; then
    run_cfg "Step 6: Exp 1 可选深度学习基线 SAITS" \
      configs/afm/fluxbert_exp1_saits.json
  else
    banner "Step 6: 跳过 SAITS（当前环境未安装 pypots；如需运行请 pip install -r requirements-afm-optional.txt）"
  fi
}

step_scaling() {
  run_cfg "Step 7a: 规模消融 FluxBERT-12L (标准 BERT-Base: d=768, h=12, L=12, 85.4M)" \
    configs/afm/fluxbert_scaling_12l.json
  run_cfg "Step 7b: 规模消融 FluxBERT-24L (标准 BERT-Large: d=1024, h=16, L=24, 302.9M)" \
    configs/afm/fluxbert_scaling_24l.json
}

step_soil() {
  if [[ -f "configs/afm/feature_map_verified.csv" ]]; then
    run_cfg "Step 8: Group 2 (Baseline + Soil/Hydrology: TS/WTD/SWC)" \
      configs/afm/fluxbert_exp1_2_soil.json
  else
    banner "Step 8: 跳过 Group 2（尚未发现 configs/afm/feature_map_verified.csv；核对 feature_map_draft.csv 后改名即可运行）"
  fi
}

step_extra_ml() {
  banner "Step 9a: 补充传统/跨站联合机器学习基线 (RF, RF+Anchors, MLP, Pooled XGB/RF+Anchors)"
  python run_afm.py --protocol external \
    --config configs/afm/fluxbert_extra_ml_baselines.json \
    --data-dir "$DATA_DIR" \
    --device cpu
}

step_bilstm() {
  run_cfg "Step 9b: 跨站预训练 BiLSTM 序列骨干对照 (4L-768, Scratch / ZeroShot-Cal / Pretrained)" \
    configs/afm/fluxbert_extra_bilstm.json
}

step_mds() {
  if command -v Rscript >/dev/null 2>&1 && Rscript -e 'quit(status=ifelse(requireNamespace("REddyProc", quietly=TRUE), 0, 1))' >/dev/null 2>&1; then
    banner "Step 9c: 官方 REddyProc MDS 基线"
    python run_afm.py --protocol external \
      --config configs/afm/fluxbert_extra_mds.json \
      --data-dir "$DATA_DIR" \
      --device cpu
  else
    banner "Step 9c: 跳过 MDS（当前环境未检测到 Rscript 或 R 包 REddyProc；安装命令：conda install -c conda-forge r-base r-reddyproc）"
  fi
}

step_afm_diag() {
  banner "Step 10: 零重训 AFM 陆气物理与统计诊断全集 (E00 泄漏/预算, E02 水位气温响应/P90峰值/中央1/3, E03 2x2尺度分解, E04 气象置换, E05 连续7-180d新站, E06 12h/18h+真实缺口, E07 LOO+10k检验)"
  python run_afm_diagnostics.py \
    --runs-root data/afm_runs \
    --out-dir data/afm_runs/fluxbert_afm_diagnostics_v1 \
    --feature-map configs/afm/feature_map_verified.csv \
    --device "$DEVICE"
}

print_summary() {
  banner "全部阶段汇总与收敛审计"
  python -c "
from pathlib import Path
import pandas as pd
root = Path('data/afm_runs')
runs = [
    '${EXP12_RUN_ID}',
    'fluxbert_exp3_frac10_baseline_v1',
    'fluxbert_exp3_frac25_baseline_v1',
    'fluxbert_exp3_frac50_baseline_v1',
    'fluxbert_exp4_14d_baseline_v1',
    'fluxbert_exp1_saits_baseline_v1',
    'fluxbert_scaling_12l_baseline_v1',
    'fluxbert_scaling_24l_baseline_v1',
    'fluxbert_exp1_2_soil_v1',
    'fluxbert_extra_ml_baselines_v1',
    'fluxbert_extra_bilstm_v1',
    'fluxbert_extra_mds_v1',
]
for name in runs:
    d = root / name
    if not (d / 'scored.json').exists():
        continue
    print(f'--- {name} ---')
    audit = d / 'convergence_audit.csv'
    if audit.exists():
        df = pd.read_csv(audit)
        n_tot = len(df)
        n_last = int(df['best_at_last_eval'].sum())
        n_es = int(df['stopped_early'].sum())
        print(f'  Convergence: {n_last}/{n_tot} best at last eval ({n_es} stopped early)')
    ms = d / 'metrics_by_site.csv'
    if ms.exists():
        df = pd.read_csv(ms)
        tbl = df.groupby('model')[['nmae', 'mae', 'rmse', 'r2_pooled']].mean().sort_values('nmae')
        print(tbl.round(4).to_string())
"
  echo ""
  echo "完整日志已保存至: $LOG_FILE"
}

step_smoke() {
  DEVICE="cpu"
  preflight
  run_cfg "Smoke 1/2: Exp1+2 CPU 冒烟" \
    configs/afm/fluxbert_smoke.json \
    --run-id fluxbert_smoke_tmux_main
  run_cfg "Smoke 2/2: Exp3 源权重复用 CPU 冒烟" \
    configs/afm/fluxbert_smoke.json \
    --run-id fluxbert_smoke_tmux_reuse \
    --source-run-id fluxbert_smoke_tmux_main
  rm -rf data/afm_runs/fluxbert_smoke_tmux_main data/afm_runs/fluxbert_smoke_tmux_reuse
  banner "Smoke 全流程通过并已清理临时目录"
}

case "$STAGE" in
  smoke)
    step_smoke
    ;;
  check)
    preflight
    step_check
    ;;
  exp12)
    preflight
    step_check
    step_exp12
    print_summary
    ;;
  exp3)
    preflight
    step_exp3
    print_summary
    ;;
  exp4)
    preflight
    step_exp4
    print_summary
    ;;
  saits)
    preflight
    step_saits
    print_summary
    ;;
  scaling)
    preflight
    step_scaling
    print_summary
    ;;
  soil)
    preflight
    step_soil
    print_summary
    ;;
  extra_ml)
    DEVICE="cpu"
    preflight
    step_extra_ml
    print_summary
    ;;
  bilstm)
    preflight
    step_bilstm
    print_summary
    ;;
  mds)
    DEVICE="cpu"
    preflight
    step_mds
    print_summary
    ;;
  extra)
    preflight
    step_extra_ml
    step_bilstm
    step_mds
    print_summary
    ;;
  afm_diag)
    preflight
    step_afm_diag
    ;;
  all)
    preflight
    step_check
    step_exp12
    step_exp3
    if [[ "$RUN_EXP4" == "1" ]]; then step_exp4; fi
    if [[ "$RUN_SAITS" == "1" ]]; then step_saits; fi
    if [[ "$RUN_SCALING" == "1" ]]; then step_scaling; fi
    if [[ "$RUN_SOIL" == "1" ]]; then step_soil; fi
    print_summary
    ;;
  *)
    echo "Unknown stage: $STAGE (use all|check|exp12|exp3|exp4|saits|scaling|soil|extra_ml|bilstm|mds|extra|afm_diag|smoke)" >&2
    exit 1
    ;;
esac
