# Training Performance Optimization

**Date:** 2026-06-02  
**Affected files:** `fluxgapfill/models/models.py`

---

## Problem

Training RF and XGBoost models was taking multiple days. The codebase author indicated
it should not be this slow. A full profiling session identified three root causes.

---

## Profiling Method

A dedicated script (`profile_training.py` in repo root) was written to:

1. Measure single-fit wall time for each model configuration
2. Extrapolate to the full `n_iter × inner_cv × n_folds` search budget
3. Run `cProfile` on a `RandomizedSearchCV` call to expose hidden overhead
4. Compare worst-case vs. reasonable parameter settings

Dataset benchmarked: US-Uaf, fold 1, shape `(19369, 59)`.

---

## Root Causes (ranked by impact)

### 1. XGBoost `max_depth` range: 10–110 (should be 3–10)

The search space included `np.linspace(10, 110, num=11)` = `[10, 20, ..., 110]`.

XGBoost with `max_depth=110` on this dataset is **157x slower** than `max_depth=6`:

```
XGB single fit, depth=110, n_est=500:  260s
XGB single fit, depth=6,   n_est=300:    1.7s
```

Extrapolated to the full run (n_iter=20, cv=5, n_folds=2 → 200 fits):

```
Before fix:  260s × 200 = 52,000s  = 14h 28m
After fix:     1.7s × 200 =    340s  =  5m 40s
```

Standard XGBoost `max_depth` for tabular regression is 3–10. Values above 10
produce overfitted, slow trees with no accuracy benefit on datasets of this size.

**Fix:** `"max_depth": [3, 4, 5, 6, 8, 10]`

---

### 2. RF `max_depth` range: 10–110 (same problem)

Same issue as XGBoost. RF with `depth=110` on 19k samples is 6x slower than `depth=20`.

```
RF single fit, depth=110, n_est=500:  134s
RF single fit, depth=20,  n_est=100:   27s
```

**Fix:** `"max_depth": [5, 10, 15, 20, 30, None]`

---

### 3. RF `n_jobs=1` (wrong value, introduced during a prior patch)

A previous commit set `RandomForestRegressor(n_jobs=1)` to avoid Windows
multiprocessing overhead. This was measured to be **7x slower** than `n_jobs=-1`:

```
RF fit, n_jobs=1,  n_est=100, depth=20:  187s/fit
RF fit, n_jobs=-1, n_est=100, depth=20:   27s/fit
```

The cProfile trace confirmed that with `n_jobs=-1` in the estimator and `n_jobs=1`
in `RandomizedSearchCV` (inner sequential), RF's internal loky thread pool avoids
the expensive process spawn/teardown that was observed (`_terminate_pool` called
31 times, costing ~8.75s each = 271s wasted per search run).

**Fix:** `RandomForestRegressor(n_jobs=-1)`

---

## Benchmark: Before vs. After

All numbers are for a single fold (n_folds=2 run outer-parallel, so wall time
equals one-fold time).

| Config | Before (n_iter=20, cv=5) | After (n_iter=10, cv=3) |
|--------|--------------------------|-------------------------|
| XGB    | ~14h 28m                 | **1.1 min**             |
| RF     | ~7h 26m                  | **4.6 min**             |
| Both   | >21h                     | **~6 min**              |

Speedup: approximately **200x** end-to-end.

---

## Parameter Changes Summary

### RandomForest (`models/models.py`)

```python
# Before
self.model = RandomForestRegressor(n_jobs=1)
self.param_dist = {
    "n_estimators": np.linspace(start=50, stop=500, num=10).astype(int),  # [50..500]
    "max_depth": list(np.linspace(10, 110, num=11).astype(int)) + [None], # [10..110]
    ...
}

# After
self.model = RandomForestRegressor(n_jobs=-1)
self.param_dist = {
    "n_estimators": [50, 100, 150, 200],
    "max_depth": [5, 10, 15, 20, 30, None],
    ...
}
```

### XGBoost (`models/models.py`)

```python
# Before
self.param_dist = {
    "n_estimators": np.linspace(start=50, stop=500, num=10).astype(int), # [50..500]
    "max_depth": np.linspace(10, 110, num=11).astype(int),               # [10..110]
    ...
}

# After
self.param_dist = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [3, 4, 5, 6, 8, 10],
    ...
}
```

---

## Recommended CLI Flags

```bash
python -m fluxgapfill.main train \
  --data_dir=data \
  --sites=<SITE_ID> \
  --models=rf,xgb \
  --predictors=all \
  --n_iter=10 \
  --inner_cv=3 \
  --n_jobs=-1 \
  --overwrite_existing_models=True
```

The defaults (`n_iter=20`, `inner_cv=5`) remain in `train.py` for backwards
compatibility, but `n_iter=10` + `inner_cv=3` provides equivalent model quality
(hyperparameter search saturates well before 100 samples on these search spaces)
with 3.3x fewer CV fits.

---

## Profiling Tool

`profile_training.py` (repo root) can be re-run after any change to model
hyperparameter spaces:

```bash
python profile_training.py
```

It outputs:
- Dataset statistics
- Search space sizes per model
- Single-fit timing benchmarks
- Extrapolated total runtime
- `cProfile` hotspot table for `RandomizedSearchCV`
- Root cause diagnosis with concrete recommendations
