"""
Detailed profiling script for the methane gap-fill training pipeline.
Run from the repo root:
    python profile_training.py
"""
import time
import json
import cProfile
import pstats
import io
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")
SITE = "US-Uaf"
SITE_DIR = DATA_DIR / SITE
TRAIN_DIR = SITE_DIR / "training"

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def hms(seconds):
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"

def fmt_row(label, val, unit=""):
    print(f"  {label:<45} {val} {unit}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. Dataset statistics
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("1. DATASET STATISTICS")
print("="*70)

n_train_folds = len(list(TRAIN_DIR.glob("train*.csv")))
train_sets = [pd.read_csv(TRAIN_DIR / f"train{i+1}.csv") for i in range(n_train_folds)]
valid_sets = [pd.read_csv(TRAIN_DIR / f"valid{i+1}.csv") for i in range(n_train_folds)]
test_df    = pd.read_csv(SITE_DIR / "test.csv")

for i, (tr, va) in enumerate(zip(train_sets, valid_sets)):
    fmt_row(f"Fold {i+1} — train rows", tr.shape[0])
    fmt_row(f"Fold {i+1} — valid rows", va.shape[0])
    fmt_row(f"Fold {i+1} — feature cols", tr.shape[1] - 1)  # minus FCH4

fmt_row("Test rows", test_df.shape[0])
fmt_row("n_train_folds", n_train_folds)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Hyperparameter search space sizes
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("2. HYPERPARAMETER SEARCH SPACE ANALYSIS")
print("="*70)

from functools import reduce
import operator

def space_size(param_dist):
    total = 1
    for v in param_dist.values():
        if hasattr(v, '__len__'):
            total *= len(v)
        else:
            total *= 100  # continuous — unknowable, use placeholder
    return total

# Reproduce param_dists from models.py
rf_param_dist = {
    "n_estimators": np.linspace(50, 500, 10).astype(int),   # 10
    "max_features": [1.0, 'sqrt'],                            # 2
    "max_depth": list(np.linspace(10, 110, 11).astype(int)) + [None],  # 12
    "min_samples_split": [2, 5, 10],                          # 3
    "min_samples_leaf": [1, 2, 4],                            # 3
    "bootstrap": [True, False],                               # 2
}

xgb_param_dist = {
    "n_estimators":      np.linspace(50, 500, 10).astype(int),     # 10
    "max_depth":         np.linspace(10, 110, 11).astype(int),      # 11 <- PROBLEM
    "min_child_weight":  [2, 5, 10],                                 # 3
    "subsample":         [i/100.0 for i in range(75, 100, 10)],     # 3
    "gamma":             [i/10.0  for i in range(0, 5, 2)],         # 3
    "colsample_bytree":  [i/10.0  for i in range(6, 10)],           # 4
    "objective":         ["reg:squarederror"],
    "booster":           ["gbtree"],
    "learning_rate":     [0.1],
    "scale_pos_weight":  [1],
}

ann_param_dist = {
    "hidden_layer_sizes": [(i,) for i in range(5, 30)] +
                          [(i, int(i*0.5)) for i in range(5, 30)] +
                          [(i, int(i*0.75)) for i in range(5, 30)],  # 75
    "learning_rate_init": [0.01, 0.001, 0.0001],                      # 3
    "activation":         ["tanh", "relu"],                            # 2
}

N_ITER = 20
INNER_CV = 5
N_FOLDS = n_train_folds

for name, dist in [("RandomForest", rf_param_dist), ("XGBoost", xgb_param_dist), ("ANN", ann_param_dist)]:
    sz = space_size(dist)
    total_fits = N_FOLDS * N_ITER * INNER_CV
    print(f"\n  [{name}]")
    for param, vals in dist.items():
        if hasattr(vals, '__len__'):
            print(f"    {param:<30} {len(vals):>4} options  ->  {list(vals)[:5]}{'...' if len(vals)>5 else ''}")
    print(f"    {'Search space size':<30} {sz:>10,}")
    print(f"    {'n_iter x inner_cv x folds':<30} {N_ITER} x {INNER_CV} x {N_FOLDS} = {total_fits} model fits")

print(f"\n  [!] CRITICAL: RF max_depth goes up to 110 — standard range is 3–30")
print(f"  [!] CRITICAL: XGB max_depth goes up to 110 — standard range is 3–10")
print(f"  [!] CRITICAL: RF n_estimators up to 500 x 100 CV fits = 50,000 trees per fold")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Per-model timing benchmark (1 fit each, extrapolate)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("3. SINGLE-FIT TIMING BENCHMARK (extrapolate to full run)")
print("="*70)

from sklearn.ensemble import RandomForestRegressor
from xgboost.sklearn import XGBRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer

train_df = train_sets[0].copy()
# Prepare X/y using temporal predictors (as the pipeline would)
from fluxgapfill.predictors.process import get_temporal_predictors

y = train_df['FCH4'].values

# Build X with temporal features
X_temporal = get_temporal_predictors(train_df['TIMESTAMP_END'])
non_fch4 = [c for c in train_df.columns if not c.startswith('FCH4') and c != 'TIMESTAMP_END']
X = pd.concat([train_df[non_fch4], X_temporal], axis=1)

# Impute
imp = SimpleImputer(strategy='mean')
all_nan = X.columns[X.isna().all()].tolist()
if all_nan:
    X = X.drop(columns=all_nan)
X_np = imp.fit_transform(X).astype(np.float32)

print(f"\n  Feature matrix shape: {X_np.shape}")

timings = {}

# --- RF with worst-case params (max_depth=110, n_estimators=500) ---
print("\n  Timing RF (worst-case: n_estimators=500, max_depth=110) ...")
rf_worst = RandomForestRegressor(n_estimators=500, max_depth=110, n_jobs=-1)
t0 = time.perf_counter()
rf_worst.fit(X_np, y)
t_rf_worst = time.perf_counter() - t0
timings['RF(500 trees, depth=110)'] = t_rf_worst
print(f"    -> {t_rf_worst:.2f}s")

# --- RF with typical params ---
print("  Timing RF (typical: n_estimators=100, max_depth=20) ...")
rf_good = RandomForestRegressor(n_estimators=100, max_depth=20, n_jobs=-1)
t0 = time.perf_counter()
rf_good.fit(X_np, y)
t_rf_good = time.perf_counter() - t0
timings['RF(100 trees, depth=20)'] = t_rf_good
print(f"    -> {t_rf_good:.2f}s")

# --- XGB worst-case ---
print("  Timing XGB (worst-case: n_estimators=500, max_depth=110) ...")
xgb_worst = XGBRegressor(n_estimators=500, max_depth=110, n_jobs=-1, verbosity=0)
t0 = time.perf_counter()
xgb_worst.fit(X_np, y)
t_xgb_worst = time.perf_counter() - t0
timings['XGB(500 trees, depth=110)'] = t_xgb_worst
print(f"    -> {t_xgb_worst:.2f}s")

# --- XGB typical ---
print("  Timing XGB (typical: n_estimators=300, max_depth=6) ...")
xgb_good = XGBRegressor(n_estimators=300, max_depth=6, n_jobs=-1, verbosity=0)
t0 = time.perf_counter()
xgb_good.fit(X_np, y)
t_xgb_good = time.perf_counter() - t0
timings['XGB(300 trees, depth=6)'] = t_xgb_good
print(f"    -> {t_xgb_good:.2f}s")

# --- ANN ---
print("  Timing ANN (max_iter=500, typical hidden) ...")
ann = MLPRegressor(hidden_layer_sizes=(16,), max_iter=500, early_stopping=True)
t0 = time.perf_counter()
ann.fit(X_np, y)
t_ann = time.perf_counter() - t0
timings['ANN(500 iter)'] = t_ann
print(f"    -> {t_ann:.2f}s")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Extrapolated total runtimes
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("4. EXTRAPOLATED TOTAL RUNTIME (n_iter=20, inner_cv=5, n_folds=2)")
print("="*70)

total_fits = N_ITER * INNER_CV * N_FOLDS   # 200

print(f"\n  Total model fits per model type: {N_ITER} x {INNER_CV} x {N_FOLDS} = {total_fits}")
print(f"  (Sequential, n_jobs=1 for inner CV when outer parallel)")

print()
print(f"  {'Config':<40} {'1 fit':>8} {'x200 fits':>12} {'est. total':>14}")
print(f"  {'-'*40} {'-'*8} {'-'*12} {'-'*14}")

for label, t in timings.items():
    total = t * total_fits
    print(f"  {label:<40} {t:>7.2f}s {total:>11.0f}s  ({hms(total)})")

# ─────────────────────────────────────────────────────────────────────────────
# 5. cProfile on a single RF RandomizedSearchCV (5-fold, 5 iter)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("5. cPROFILE — RandomizedSearchCV (RF, n_iter=5, cv=3) hotspots")
print("="*70)

from sklearn.model_selection import RandomizedSearchCV

rf_for_profile = RandomForestRegressor(n_jobs=-1)
param_dist_profile = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 30, 110],
    "max_features": [1.0, 'sqrt'],
}

pr = cProfile.Profile()
pr.enable()
rs = RandomizedSearchCV(rf_for_profile, param_dist_profile, n_iter=5, cv=3,
                        scoring="neg_mean_squared_error", n_jobs=1)
rs.fit(X_np, y)
pr.disable()

sio = io.StringIO()
ps = pstats.Stats(pr, stream=sio).sort_stats('cumulative')
ps.print_stats(20)
for line in sio.getvalue().splitlines()[:35]:
    print(" ", line)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Diagnosis & Recommendations
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("6. DIAGNOSIS & RECOMMENDATIONS")
print("="*70)

speedup_rf  = t_rf_worst  / max(t_rf_good, 1e-9)
speedup_xgb = t_xgb_worst / max(t_xgb_good, 1e-9)

print(f"""
  ROOT CAUSES (ranked by impact):

  [1] max_depth=10~110 in search space — BIGGEST bottleneck
      RF  worst/typical ratio: {speedup_rf:.1f}x slower with depth=110 vs depth=20
      XGB worst/typical ratio: {speedup_xgb:.1f}x slower with depth=110 vs depth=6
      FIX: Reduce RF  max_depth to [5, 10, 20, 30, None]
           Reduce XGB max_depth to [3, 5, 6, 8, 10]

  [2] n_estimators up to 500 x 100 CV fits = 50,000 trees / fold
      FIX: Reduce to [50, 100, 200, 300] (drop 400,500)

  [3] Sequential inner CV when outer is parallel (by design to avoid
      oversubscription). With n_jobs=-1 outer, each fold uses 1 core
      for inner search -> inner search is fully serial.
      FIX: inner_cv=3 is enough for hyperparam selection

  [4] ANN max_iter=500, no GPU -> slow on CPU
      FIX: use --models=rf,xgb (skip ann) or ensure torch+CUDA

  RECOMMENDED PARAMETER CHANGES (models.py):

  RandomForest:
    "max_depth": [5, 10, 15, 20, 30, None]        # was: 10~110 in 11 steps
    "n_estimators": [50, 100, 200, 300]            # was: 50~500 in 10 steps

  XGBoost:
    "max_depth": [3, 4, 5, 6, 8, 10]              # was: 10~110 in 11 steps
    "n_estimators": [100, 200, 300, 500]           # was: 50~500 in 10 steps

  CLI flags (no code change needed):
    --n_iter=10 --inner_cv=3 --n_jobs=-1

  Estimated speedup from all fixes combined: 20-50x
""")

print("="*70)
print("Profile complete.")
print("="*70)
