import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from fluxgapfill.models import EnsembleModel, get_model_class
from fluxgapfill.models.transformer import (
    FluxBERT, FluxBERTv2, _sample_gap_mask_fast,
)
from fluxgapfill.predictors import CLEAN_EXCLUDE, add_all_predictors
from fluxgapfill.predictors.process import get_temporal_predictors

TINY = dict(seq_len=8, d_model=8, nhead=2, num_layers=1, dim_feedforward=16,
            n_time_freq=2, epochs=3, batch_size=16, max_windows_per_epoch=48)
DRIVERS = ['TA_F', 'SW_IN_F']


def make_frame(n=400, start='2020-01-01', miss_every=0):
    t = np.arange(n)
    f = pd.DataFrame({
        'TIMESTAMP_END': pd.date_range(start, periods=n, freq='30min')
        .strftime('%Y%m%d%H%M').astype('int64'),
        'FCH4': np.sin(t / 9) + 0.1 * np.cos(t / 3),
        'TA_F': np.cos(t / 8), 'SW_IN_F': np.sin(t / 11),
    })
    if miss_every:
        f.loc[f.index[::miss_every], 'TA_F'] = np.nan
    return f


def split(frame):
    test_ids = list(range(100, 106)) + list(range(250, 254))
    valid_ids = list(range(180, 187))
    test, valid = frame.iloc[test_ids], frame.iloc[valid_ids]
    train = frame.drop(test_ids + valid_ids)
    return train, valid, test


# ---------------------------------------------------------------- features
def test_all_set_excludes_time_index_only_when_clean():
    cols = ['TIMESTAMP_END', 'FCH4', 'TA_F', 'year', 'FCH4_F']
    legacy = add_all_predictors(['temporal', 'all'], cols)
    clean = add_all_predictors(['temporal', 'all'], cols, exclude=CLEAN_EXCLUDE)
    assert 'TIMESTAMP_END' in legacy and 'year' in legacy
    assert 'TIMESTAMP_END' not in clean and 'year' not in clean
    assert 'TA_F' in clean


def test_temporal_origin_is_table_independent_only_when_fixed():
    ts = make_frame(50)['TIMESTAMP_END']
    sub = ts.iloc[20:30]
    full_fixed = get_temporal_predictors(ts, fixed_reference=True)
    sub_fixed = get_temporal_predictors(sub, fixed_reference=True)
    assert np.allclose(full_fixed['delta'].iloc[20:30].values,
                       sub_fixed['delta'].values)
    legacy_sub = get_temporal_predictors(sub)
    assert legacy_sub['delta'].iloc[0] == 0          # table-relative: the bug


def test_clean_models_use_clean_features_and_legacy_do_not():
    for name in ['lasso_c', 'ann_c', 'rf_c', 'xgb_c']:
        assert get_model_class(name).clean_features is True
    for name in ['lasso', 'ann', 'rf', 'xgb', 'bert']:
        assert get_model_class(name).clean_features is False
    frame = make_frame(40)
    frame['year'] = 2020
    legacy = get_model_class('lasso')(predictor_subset=['all'])
    clean = get_model_class('lasso_c')(predictor_subset=['all'])
    assert 'TIMESTAMP_END' in legacy.preprocess(frame).columns
    assert 'TIMESTAMP_END' not in clean.preprocess(frame).columns


# ------------------------------------------------------------------ masking
def test_fast_mask_hits_target_fraction_with_pmf_lengths():
    pmf = np.zeros(10)
    pmf[3] = 1.0
    rng = np.random.default_rng(0)
    mask = _sample_gap_mask_fast(64, pmf, 0.3, rng)
    assert mask.sum() >= round(64 * 0.3)
    # every run is a multiple of 3 unless clipped at the end / merged
    assert mask.any() and not mask.all()


# ------------------------------------------------------------------- BERT v2
def fit_v2(seed=3, **kw):
    train, valid, _ = split(make_frame(miss_every=7))
    model = FluxBERTv2(DRIVERS, **{**TINY, **kw})
    model.fit(train, train.FCH4, device='cpu', seed=seed, valid_set=valid)
    return model


def test_legacy_defaults_unchanged():
    m = FluxBERT(DRIVERS, **TINY)
    assert (m.fast_mask, m.missing_flags, m.loss_type, m.clean_features) == \
        (False, False, 'mse', False)
    assert FluxBERT.accepts_seed is False and FluxBERT.accepts_valid_set is False


def test_v2_trains_with_valid_stopping_flags_and_is_seed_reproducible():
    torch.set_num_threads(1)
    a, b = fit_v2(seed=3), fit_v2(seed=3)
    c = fit_v2(seed=4)
    _, valid, test = split(make_frame(miss_every=7))
    pa, pb, pc = (m.predict(test) for m in (a, b, c))
    assert np.isfinite(pa).all()
    assert np.allclose(pa, pb, atol=1e-5)
    assert not np.allclose(pa, pc, atol=1e-5)
    # TA_F has gaps -> one missing-flag channel appended to the drivers
    assert a._miss_cols == ['TA_F']
    assert a._seq_Xmet.shape[1] == len(DRIVERS) + 1
    assert '_prediction_device' not in a.__dict__


def test_v2_huber_and_set_anchors():
    torch.set_num_threads(1)
    frame = make_frame(miss_every=7)
    model = fit_v2(loss='huber')
    assert model.loss_type == 'huber'
    _, _, test = split(frame)
    before = model.predict(test)
    n_before = len(model._seq_steps)
    observed = frame.drop(test.index)      # everything except the queries
    model.set_anchors(observed, observed.FCH4)
    after = model.predict(test)
    assert len(model._seq_steps) == n_before + 7      # + the valid rows
    assert np.isfinite(after).all()
    # restoring the original anchors reproduces the original predictions
    train, _, _ = split(frame)
    model.set_anchors(train, train.FCH4)
    assert len(model._seq_steps) == n_before
    assert np.allclose(model.predict(test), before, atol=1e-5)
    assert pickle.loads(pickle.dumps(model)).predict(test).shape == after.shape


# ------------------------------------------------------------------ ensemble
def test_ensemble_n_members_ignores_stale_files(tmp_path):
    model_dir = tmp_path / 'bert2' / 'meteorological'
    model_dir.mkdir(parents=True)
    train, _, _ = split(make_frame())
    for i in range(1, 4):
        m = get_model_class('lasso_c')(predictor_subset=DRIVERS, cv=2)
        m.fit(train, train.FCH4)
        m.save(model_dir / f'model{i}.pkl')
    assert len(EnsembleModel(model_dir).split2model) == 3
    assert len(EnsembleModel(model_dir, n_members=2).split2model) == 2
    with pytest.raises(ValueError):
        EnsembleModel(model_dir, n_members=4)


# ------------------------------------------------------------ end to end CLI
def test_end_to_end_train_test_gapfill_with_bert2(tmp_path):
    torch.set_num_threads(1)
    from fluxgapfill.train import train
    from fluxgapfill.test import test
    from fluxgapfill.gapfill import gapfill

    data = tmp_path / 'data'
    site = data / 'XX-Tst'
    site.mkdir(parents=True)
    frame = make_frame(2500)
    frame.loc[[300, 301, 302], 'FCH4'] = np.nan      # a real gap
    frame.to_csv(site / 'raw.csv', index=False)
    # Hand-built splits (preprocess's gap-distribution search is exercised
    # elsewhere and needs realistic data volumes).
    (site / 'training').mkdir()
    observed = frame[frame.FCH4.notna()]
    test_ids = observed.index[100:130].tolist() + observed.index[900:910].tolist()
    test_set = observed.loc[test_ids]
    rest = observed.drop(test_ids)
    for k in (1, 2):
        v_ids = rest.index[200 * k:200 * k + 25].tolist()
        rest.loc[v_ids].to_csv(site / f'training/valid{k}.csv', index=False)
        rest.drop(v_ids).to_csv(site / f'training/train{k}.csv', index=False)
    test_set.to_csv(site / 'test.csv', index=False)
    frame[frame.FCH4.isna()].to_csv(site / 'gap.csv', index=False)
    (site / 'args.json').write_text(json.dumps({'n_train': 2}))
    pmf = 0.3 * 0.7 ** np.arange(12)
    np.save(site / 'gap_dist.npy', pmf / pmf.sum())
    kwargs = json.dumps(dict(TINY))
    train(sites='XX-Tst', data_dir=str(data), models='bert2,lasso_c',
          predictors='TA_F,SW_IN_F', inner_cv=2, n_iter=2, n_jobs=1,
          model_kwargs=kwargs)
    assert (site / 'models/bert2/predictors/model2.pkl').exists()
    test(data_dir=str(data), sites='XX-Tst', models='bert2,lasso_c',
         predictors='TA_F,SW_IN_F', split='test', overwrite_results=True)
    res = pd.read_csv(data / 'results/test.csv')
    assert {'calibration_crossfit', 'sharpness_crossfit'} <= set(res.columns)
    assert set(res.model) == {'bert2', 'lasso_c'}
    # train/valid evaluation averages over *all* folds now
    test(data_dir=str(data), sites='XX-Tst', models='lasso_c',
         predictors='TA_F,SW_IN_F', split='valid', overwrite_results=True)
    assert len(pd.read_csv(data / 'results/valid.csv')) == 1
    gapfill(data_dir=str(data), sites='XX-Tst', models='bert2,lasso_c',
            predictors='TA_F,SW_IN_F', full_anchors=True)
    out = pd.read_csv(site / 'gapfilled/bert2_predictors_laplace.csv')
    assert out.FCH4_F.notna().all()
