#!/bin/bash
# FluxBERT v2 train / test / gapfill on already-preprocessed data (data/<site>/).
# Never re-runs preprocess and never touches legacy models or results/test.csv.
#
# Usage:   bash run_bert2.sh [train|test|gapfill|all]
# Options (environment variables):
#   MODELS      comma list, default bert2_m
#               bert2_s | bert2_m | bert2_l | bert2_xl | bert2_m_ctx128 | bert2_m_ctx256
#               (cleaned baselines: lasso_c,ann_c,rf_c,xgb_c)
#   PREDS       predictor files, default meteorological
#   SITES       comma list, default the 17 sites
#   DATA_DIR    default data
#   TAG         results file suffix, default v2  -> data/results/test_v2.csv
#   SEED        base seed, default 1000 (fold i uses SEED+i)
#   MODEL_KWARGS  JSON for FluxBERT constructor overrides, e.g. '{"epochs":60}'
set -e

STAGE="${1:-all}"
SITES="${SITES:-US-Uaf,US-Los,SE-Deg,FI-Sii,US-Twt,FI-Si2,CA-SCB,NZ-Kop,FI-Lom,JP-Mse,JP-BBY,BR-Npw,US-Tw4,US-WPT,US-Myb,US-Tw1,US-OWC}"
MODELS="${MODELS:-bert2_m}"
PREDS="${PREDS:-fluxgapfill/predictors/meteorological.txt}"
DATA_DIR="${DATA_DIR:-data}"
TAG="${TAG:-v2}"
SEED="${SEED:-1000}"

if [[ "$STAGE" == "train" || "$STAGE" == "all" ]]; then
  echo "[bert2] train: models=$MODELS sites=$SITES"
  EXTRA=()
  if [[ -n "$MODEL_KWARGS" ]]; then EXTRA=(--model_kwargs "$MODEL_KWARGS"); fi
  python -m fluxgapfill.main train \
    --data_dir "$DATA_DIR" --sites "$SITES" --models "$MODELS" \
    --predictors_paths "$PREDS" --seed "$SEED" --n_jobs 1 \
    --n_iter 10 --inner_cv 3 "${EXTRA[@]}"
fi

if [[ "$STAGE" == "test" || "$STAGE" == "all" ]]; then
  echo "[bert2] test -> $DATA_DIR/results/test_${TAG}.csv"
  python -m fluxgapfill.main test \
    --data_dir "$DATA_DIR" --sites "$SITES" --models "$MODELS" \
    --predictors_paths "$PREDS" --split test --distribution laplace \
    --results_tag "$TAG" --overwrite_results True
fi

if [[ "$STAGE" == "gapfill" || "$STAGE" == "all" ]]; then
  echo "[bert2] gapfill (all observations as context)"
  python -m fluxgapfill.main gapfill \
    --data_dir "$DATA_DIR" --sites "$SITES" --models "$MODELS" \
    --predictors_paths "$PREDS" --distribution laplace --full_anchors True
fi
echo "[bert2] done ($STAGE)"
