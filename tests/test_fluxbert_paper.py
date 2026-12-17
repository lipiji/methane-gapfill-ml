"""Tests for the FluxBERT publication protocol (zero-shot, few-shot, convergence, 14d)."""
import copy
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from fluxgapfill.experiments import runner
from fluxgapfill.experiments.config import (
    BASELINE_MET, DEFAULTS, MET, UNMANAGED_WETLAND_CLASSES, load_config,
)
from fluxgapfill.experiments.data import load_site, prepare_inventory
from fluxgapfill.experiments.network import create_model, load_torch, train_encoder
from fluxgapfill.experiments.report import report
from fluxgapfill.experiments.scenes import TrainingSampler, build_input, make_scenes


def make_raw(n=1200, offset=4.0, seed=123, sparse_frac=0.0):
    rng = np.random.default_rng(seed)
    t = pd.date_range('2020-01-01 00:30', periods=n, freq='30min')
    f = pd.DataFrame({
        'TIMESTAMP_END': t.strftime('%Y%m%d%H%M').astype('int64'),
        'FCH4': offset + np.sin(np.arange(n) / 10) + rng.normal(0, 0.15, n),
    })
    for j, col in enumerate(MET):
        f[col] = j + np.cos(np.arange(n) / (20 + j))
    if sparse_frac > 0:
        # Leave only a handful of observed days spread across the record
        n_days = n // 48
        keep_days = np.linspace(0, n_days - 1, max(6, int(n_days * (1 - sparse_frac)))).astype(int)
        day_ids = np.arange(n) // 48
        f.loc[~np.isin(day_ids, keep_days), 'FCH4'] = np.nan
    else:
        f.loc[np.arange(n) % 13 == 0, 'FCH4'] = np.nan
    return f


def make_env(tmp_path):
    target_root = tmp_path / 'targets'
    archive = tmp_path / 'archives'
    archive.mkdir(parents=True)
    metadata = []
    for site, lat, lon, cls, offset in [
        ('T-01', 0.0, 0.0, 'Fen', 5.0),
        ('S-nat', 0.0, 20.0, 'Bog', 2.0),
        ('S-rice', 0.0, 30.0, 'Rice', 3.0),
        ('S-near', 0.0, 0.05, 'Fen', 2.5),
    ]:
        metadata.append({
            'SITE_ID': site, 'LAT': lat, 'LON': lon,
            'SITE_CLASSIFICATION': cls, 'IGBP': 'WET', 'SITE_NAME': f'Site {site}',
            'FLUXNET-CH4_DATA_POLICY': 'CCBY4.0',
        })
        frame = make_raw(1200, offset=offset, seed=10 + len(metadata))
        if site == 'T-01':
            (target_root / site).mkdir(parents=True)
            frame.to_csv(target_root / site / 'raw.csv', index=False)
        with zipfile.ZipFile(archive / f'FLX_{site}_FLUXNET-CH4_2020-2020_1-1.zip', 'w') as z:
            z.writestr(f'FLX_{site}_HH_2020.csv', frame.to_csv(index=False))
    meta_path = tmp_path / 'metadata.csv'
    pd.DataFrame(metadata).to_csv(meta_path, index=False)
    c = copy.deepcopy(DEFAULTS)
    c.update(
        run_id='exp_main', publication=False, features=['baseline'], seeds=[11],
        models=['linear', 'xgb', 'xgb_anchor', 'bert_scratch',
                'bert_zeroshot', 'bert_zeroshot_cal', 'bert_pretrained'],
    )
    c['data'].update(
        target_root=str(target_root), archive_root=str(archive),
        metadata_path=str(meta_path), output_root=str(tmp_path / 'runs'),
        target_sites=['T-01'], excluded_source_sites=['T-01'],
        source_classes=list(UNMANAGED_WETLAND_CLASSES),
        source_min_fit_observations=10,
    )
    c['scenes'].update(window=24, gaps=[1, 6, 18], max_gaps=4, min_summary_gaps=2, realistic_fractions=[])
    c['network'].update(d_model=12, heads=2, layers=1, feedforward=24, dropout=0.1, time_frequencies=2)
    c['training'].update(
        source_steps=6, target_steps=6, long_steps=12, joint_steps=12,
        batch_size=2, accumulate=1, validate_every=2, checkpoint_every=2,
        fit_sampling='stratified_observed_days',
        lr_schedule='warmup_cosine', warmup_steps=2, min_lr_ratio=0.1,
        patience_validations=None, min_steps=2, amp=False,
        train_windows=12, xgb_trials=1, validation_gaps=2,
    )
    c['evaluation'].update(bootstrap=20)
    c['execution'].update(device='cpu', threads=1)
    return c


def test_baseline_feature_group_and_frozen_site_csvs(tmp_path):
    c = make_env(tmp_path)
    root = runner.root_for(c)
    runner.prepare(c)
    targets = pd.read_csv(root / 'target_sites.csv')
    sources = pd.read_csv(root / 'source_sites.csv')
    excluded = pd.read_csv(root / 'site_exclusion_log.csv').set_index('site')
    assert list(targets['site']) == ['T-01']
    assert list(sources['site']) == ['S-nat']
    assert sources.loc[0, 'nearest_target'] == 'T-01'
    assert sources.loc[0, 'nearest_target_km'] > 50.0
    assert excluded.loc['S-rice', 'reason'] == 'ecosystem_excluded'
    assert excluded.loc['S-near', 'reason'] == 'near_target'

    site_base = load_site(root, 'T-01', 'baseline', c, 11)
    assert site_base.state['columns'] == BASELINE_MET
    assert 'VPD_F' not in site_base.state['columns']
    # 4 values + 4 availability flags + 4 cyclic time features = 12
    assert site_base.x.shape[1] == 12
    site_v2 = load_site(root, 'T-01', 'met_time_v2', c, 11)
    assert site_v2.state['columns'] == MET
    assert site_v2.x.shape[1] == 14


def test_stratified_observed_days_sampling_and_no_leak(tmp_path):
    c = make_env(tmp_path)
    # Create a sparse site (~20% observed days) where uniform 10% sampling could easily fail
    sparse_path = Path(c['data']['target_root']) / 'T-01' / 'raw.csv'
    make_raw(2400, sparse_frac=0.75, seed=99).to_csv(sparse_path, index=False)
    c['models'] = ['linear']
    root = tmp_path / 'prepared_sparse'
    prepare_inventory(c, root)
    c['training']['fit_fraction'] = 0.25
    c['training']['fit_sampling'] = 'stratified_observed_days'
    s1 = load_site(root, 'T-01', 'baseline', c, 101)
    s2 = load_site(root, 'T-01', 'baseline', c, 202)
    a, b = s1.bounds['fit']
    days1 = np.unique(np.flatnonzero(np.isfinite(s1.y[a:b])) // 48)
    days2 = np.unique(np.flatnonzero(np.isfinite(s2.y[a:b])) // 48)
    # Spread across chronological fit span & varies across seeds
    assert len(days1) >= 2
    assert days1.max() - days1.min() > (b - a) // 48 // 3
    assert not np.array_equal(days1, days2)
    # Omitted labels cannot act as anchors during training sampling
    sampler = TrainingSampler([s1], c, 123)
    for _ in range(15):
        inp, _, mask = sampler.sample()
        assert not (mask & inp.observed).any()


def test_warmup_cosine_early_stopping_and_exact_resume(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    c = make_env(tmp_path)
    c['models'] = ['bert_scratch']
    root = runner.root_for(c)
    runner.prepare(c)
    site = load_site(root, 'T-01', 'baseline', c, 11)
    records = json.loads((root / 'scenes.json').read_text())

    # Exact resume under warmup_cosine
    direct, resumed = tmp_path / 'direct', tmp_path / 'resumed'
    train_encoder([site], records, c, 11, direct, 6)
    train_encoder([site], records, c, 11, resumed, 6, stop_after=2)
    train_encoder([site], records, c, 11, resumed, 6)
    s1, s2 = load_torch(direct / 'last.pt'), load_torch(resumed / 'last.pt')
    assert s1['step'] == s2['step'] == 6
    for k in s1['model']:
        torch.testing.assert_close(s1['model'][k], s2['model'][k], rtol=0, atol=0)
    curve = pd.read_csv(direct / 'learning_curve.csv')
    # Warmup increases LR then cosine decays it
    assert curve['lr'].iloc[1] > curve['lr'].iloc[0]
    assert curve['lr'].iloc[-1] < curve['lr'].iloc[2]

    # Early stopping triggers cleanly after patience_validations non-improving checks
    from fluxgapfill.experiments import network as net_mod
    scores = iter([1.0, 0.8, 0.85, 0.90, 0.95])
    monkeypatch.setattr(net_mod, 'validation_score', lambda *a, **kw: next(scores))
    c_es = copy.deepcopy(c)
    c_es['training'].update(patience_validations=2, min_steps=4, validate_every=2, checkpoint_every=2)
    es_dir = tmp_path / 'es'
    train_encoder([site], records, c_es, 11, es_dir, 40)
    summary = json.loads((es_dir / 'training_summary.json').read_text())
    assert summary['stopped_early'] is True
    assert summary['best_step'] == 4
    assert summary['effective_updates'] == 8
    assert summary['best_at_last_eval'] is False


def test_strict_zeroshot_uses_zero_target_fit_fch4(tmp_path):
    torch.set_num_threads(1)
    c = make_env(tmp_path)
    c['models'] = ['bert_zeroshot', 'bert_zeroshot_cal']
    runner.prepare(c)
    runner.train(c)
    runner.predict(c)
    root = runner.root_for(c)
    zs_before = pd.read_parquet(root / 'tasks/T-01__baseline__11__bert_zeroshot/predictions.parquet')
    cal_before = pd.read_parquet(root / 'tasks/T-01__baseline__11__bert_zeroshot_cal/predictions.parquet')

    # Perturb ONLY the target site's fit-split FCH4 (keeping selection/cal/test identical)
    p = root / 'sites/T-01.parquet'
    frame = pd.read_parquet(p)
    fit_end = int(np.floor(len(frame) * c['split']['fit']))
    frame.loc[:fit_end - 1, 'FCH4'] = frame.loc[:fit_end - 1, 'FCH4'] + 5000.0
    frame.to_parquet(p, index=False)

    # Re-predict directly with build_input + source checkpoint
    src_dir = runner.resolve_source_directory(c, 'baseline', 11, False)
    src_stats = json.loads((src_dir / 'source_y_stats.json').read_text())
    site_after = load_site(root, 'T-01', 'baseline', c, 11)
    records = [r for r in json.loads((root / 'scenes.json').read_text()) if r['site'] == 'T-01' and r['split'] == 'test']
    from fluxgapfill.experiments.network import load_encoder
    enc = load_encoder(src_dir / 'best.pt', site_after, c, False)

    zs_inputs = [build_input(site_after, r, y_norm=(src_stats['pooled_mean'], src_stats['pooled_std'])) for r in records]
    zs_preds = np.concatenate(enc.predict(zs_inputs))
    zs_orig = zs_before[zs_before.split == 'test']['prediction'].to_numpy()
    # Strict zero-shot MUST be invariant to target site fit FCH4!
    np.testing.assert_allclose(zs_preds, zs_orig, rtol=1e-6, atol=1e-6)

    cal_inputs = [build_input(site_after, r, y_norm=None) for r in records]
    cal_preds = np.concatenate(enc.predict(cal_inputs))
    cal_orig = cal_before[cal_before.split == 'test']['prediction'].to_numpy()
    # Target-scale calibration DOES depend on target site fit FCH4 scale
    assert not np.allclose(cal_preds, cal_orig)


def test_end_to_end_exp12_and_exp3_source_reuse_and_diagnostics(tmp_path):
    torch.set_num_threads(1)
    c1 = make_env(tmp_path)
    runner.prepare(c1)
    runner.train(c1)
    runner.predict(c1)
    runner.score(c1)
    report(c1)
    r1 = runner.root_for(c1)

    scenes_df = pd.read_csv(r1 / 'metrics_by_scene.csv')
    assert {'truth_fraction', 'left_anchor_steps', 'right_anchor_steps', 'anchor_sides'} <= set(scenes_df.columns)
    assert (scenes_df['truth_fraction'] >= 0.25).all()
    site_df = pd.read_csv(r1 / 'metrics_by_site.csv')
    assert 'r2_pooled' in site_df.columns
    contrasts = pd.read_csv(r1 / 'paired_contrasts.csv')
    assert 'F5_zeroshot' in set(contrasts['family'])
    assert 'F6_scratch' in set(contrasts['family'])
    assert 'F8_pretrained_vs_baselines' in set(contrasts['family'])
    audit = pd.read_csv(r1 / 'convergence_audit.csv')
    assert len(audit) >= 3  # source + bert_scratch + bert_pretrained
    assert {'best_step', 'final_step', 'best_at_last_eval', 'stopped_early'} <= set(audit.columns)

    # Experiment 3 reuses Exp 1's pretrained source checkpoint without pretraining again
    c3 = copy.deepcopy(c1)
    c3['run_id'] = 'exp3_frac25'
    c3['data']['source_run_id'] = c1['run_id']
    c3['models'] = ['bert_scratch', 'bert_pretrained']
    c3['training']['fit_fraction'] = 0.25
    runner.prepare(c3)
    runner.train(c3)
    runner.predict(c3)
    runner.score(c3)
    r3 = runner.root_for(c3)
    # Local sources/ dir was NOT created because source_run_id was reused
    assert not (r3 / 'sources').exists()
    summary_pre = json.loads((r3 / 'tasks/T-01__baseline__11__bert_pretrained/training_summary.json').read_text())
    src_hash = json.loads((r1 / 'sources/baseline__11__bidirectional/trained.json').read_text())['artifacts']['best.pt']
    assert summary_pre['initialization_checkpoint_sha256'] == src_hash


def test_14day_window_forward_backward_and_paper_configs_valid(tmp_path):
    torch.set_num_threads(2)
    c = copy.deepcopy(DEFAULTS)
    c['publication'] = False
    c['scenes']['window'] = 1440
    c['execution']['device'] = 'cpu'
    model = create_model(12, c, causal=False)
    static = torch.randn(1, 1440, 12 + 2 * c['network']['time_frequencies'])
    out = model.forward_windows(static, torch.zeros(1, 1440), torch.zeros(1, 1440, dtype=torch.bool))
    assert out.shape == (1, 1440)
    out[:, 384:1056].abs().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.net_.parameters())

    # Validate every FluxBERT paper config file loads cleanly
    repo = Path(__file__).resolve().parents[1]
    meta = tmp_path / 'FLX_AA-Flx_CH4-META_test.csv'
    meta.write_text('SITE_ID,LAT,LON\nUS-Myb,38.0,-121.7\n')
    fmap = tmp_path / 'feature_map.csv'
    fmap.write_text('site,channel,column,multiplier,offset,verified\n')
    for name in [
        'fluxbert_base.json', 'fluxbert_exp1_2_baseline.json', 'fluxbert_exp1_saits.json',
        'fluxbert_exp3_frac10.json', 'fluxbert_exp3_frac25.json', 'fluxbert_exp3_frac50.json',
        'fluxbert_exp4_14d.json', 'fluxbert_scaling_12l.json', 'fluxbert_scaling_24l.json',
        'fluxbert_smoke.json', 'fluxbert_exp1_2_soil.json',
        'fluxbert_extra_ml_baselines.json', 'fluxbert_extra_bilstm.json', 'fluxbert_extra_mds.json',
    ]:
        ov = {'data': {'archive_root': str(tmp_path), 'metadata_path': str(meta)}}
        if 'soil' in name:
            ov['data']['feature_map'] = str(fmap)
        cfg = load_config(repo / 'configs/afm' / name, overrides=ov, base_dir=repo)
        assert 'Rice' not in cfg['data']['source_classes']
        assert not any(m.startswith(('gpt_', 'causal_')) for m in cfg['models'])
        assert cfg['network']['norm_first'] is True
        assert cfg['network']['activation'] == 'gelu'
        assert cfg['training']['keep_resume_checkpoint'] is False


def test_preln_gelu_and_keep_resume_checkpoint_cleanup(tmp_path):
    torch.set_num_threads(1)
    c = make_env(tmp_path)
    c['models'] = ['bert_scratch']
    c['network'].update(norm_first=True, activation='gelu')
    c['training'].update(keep_resume_checkpoint=False)
    runner.prepare(c)
    runner.train(c)
    runner.predict(c)
    task_dir = runner.root_for(c) / 'tasks/T-01__baseline__11__bert_scratch'
    assert (task_dir / 'best.pt').exists()
    assert not (task_dir / 'last.pt').exists()
    assert runner.completed(task_dir)
    summary = json.loads((task_dir / 'training_summary.json').read_text())
    assert summary['model_spec']['norm_first'] is True
    assert summary['model_spec']['activation'] == 'gelu'

    # Verify predict_windows returns float32 numpy even under bfloat16 autocast
    from fluxgapfill.experiments.network import load_encoder, window_arguments
    site = load_site(runner.root_for(c), 'T-01', 'baseline', c, 11)
    records = json.loads((runner.root_for(c) / 'scenes.json').read_text())
    enc = load_encoder(task_dir / 'best.pt', site, c, False)
    inp = build_input(site, records[0])
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        out = enc.model.predict_windows(*window_arguments([inp]))
    assert out.dtype == np.float32 and np.isfinite(out).all()


def test_run_afm_cli_source_run_id_override_and_saits_dict_output(tmp_path):
    import run_afm
    from fluxgapfill.experiments.baselines import SaitsPredictor
    from fluxgapfill.experiments.scenes import SceneInput

    meta = tmp_path / 'FLX_AA-Flx_CH4-META_test.csv'
    meta.write_text('SITE_ID,LAT,LON\nUS-Myb,38.0,-121.7\n')
    args = run_afm.parse_args([
        '--protocol', 'external',
        '--config', 'configs/afm/fluxbert_exp3_frac10.json',
        '--data-dir', str(tmp_path),
        '--metadata-path', str(meta),
        '--run-id', 'custom_exp3',
        '--source-run-id', 'custom_exp12',
        '--batch-size', '64',
        '--accumulate', '2',
    ])
    c = run_afm.configuration(args)
    assert c['run_id'] == 'custom_exp3'
    assert c['data']['source_run_id'] == 'custom_exp12'
    assert c['training']['batch_size'] == 64
    assert c['training']['accumulate'] == 2

    # Omitting --batch-size/--accumulate keeps the config defaults
    args_default = run_afm.parse_args([
        '--protocol', 'external',
        '--config', 'configs/afm/fluxbert_exp1_2_baseline.json',
        '--data-dir', str(tmp_path),
        '--metadata-path', str(meta),
    ])
    c_default = run_afm.configuration(args_default)
    assert c_default['training']['batch_size'] == 64
    assert c_default['training']['accumulate'] == 1

    # SaitsPredictor handles both raw ndarray and dict {'imputation': ndarray}
    class DummySaits:
        def __init__(self, as_dict):
            self.as_dict = as_dict

        def impute(self, batch):
            arr = np.ones_like(batch['X']) * 2.0
            return {'imputation': arr} if self.as_dict else arr

    inp = SceneInput(
        x=np.zeros((4, 2), dtype=np.float32),
        visible_y=np.zeros(4, dtype=np.float32),
        observed=np.array([True, False, False, True]),
        query=np.array([False, True, True, False]),
        timestamps=pd.date_range('2020-01-01', periods=4, freq='30min').to_numpy(),
        drivers=np.zeros((4, 3)),
        y_mean=1.0, y_std=3.0,
    )
    for as_dict in (False, True):
        out = SaitsPredictor(DummySaits(as_dict)).predict([inp])
        np.testing.assert_allclose(out[0], [7.0, 7.0])


def test_extra_ml_baselines_rf_mlp_and_pooled_cross_site_trees(tmp_path):
    c = make_env(tmp_path)
    c['run_id'] = 'extra_ml_test'
    c['models'] = ['rf', 'rf_anchor', 'mlp', 'xgb_anchor_zeroshot_cal', 'xgb_anchor_pooled', 'rf_anchor_pooled']
    c['training']['train_windows'] = 8
    c['training']['xgb_trials'] = 2
    runner.prepare(c)
    runner.train(c)
    runner.predict(c)
    runner.score(c)
    report(c)
    root = runner.root_for(c)

    # Verify source-only XGB+Anchors checkpoint created once
    src_dir = root / 'sources/baseline__11__xgb_anchor'
    assert (src_dir / 'model.joblib').exists()
    assert runner.completed(src_dir)

    zs_sum = json.loads((root / 'tasks/T-01__baseline__11__xgb_anchor_zeroshot_cal/training_summary.json').read_text())
    assert zs_sum['target_fch4_used_in_training'] is False
    assert zs_sum['target_fch4_used_in_normalization'] is True

    pooled_sum = json.loads((root / 'tasks/T-01__baseline__11__xgb_anchor_pooled/training_summary.json').read_text())
    assert pooled_sum['cross_site_pooled'] is True
    assert pooled_sum['source_samples'] > 0 and pooled_sum['target_samples'] > 0

    ms = pd.read_csv(root / 'metrics_by_site.csv')
    assert set(ms['model']) == set(c['models'])
    assert ms['nmae'].notna().all()


def test_bilstm_cross_site_pretraining_and_zeroshot_cal(tmp_path):
    torch.set_num_threads(1)
    c = make_env(tmp_path)
    c['run_id'] = 'extra_bilstm_test'
    c['models'] = ['bilstm_scratch', 'bilstm_zeroshot_cal', 'bilstm_pretrained']
    runner.prepare(c)
    runner.train(c)
    runner.predict(c)
    runner.score(c)
    report(c)
    root = runner.root_for(c)

    src_dir = root / 'sources/baseline__11__bilstm'
    assert (src_dir / 'best.pt').exists()
    assert runner.completed(src_dir)

    pre_sum = json.loads((root / 'tasks/T-01__baseline__11__bilstm_pretrained/training_summary.json').read_text())
    assert 'FluxBiLSTM' in pre_sum['model_spec']['implementation']
    assert '_BiLSTMEncoderModule' in pre_sum['model_spec']['network']
    assert pre_sum['initialization_checkpoint_sha256'] is not None

    audit = pd.read_csv(root / 'convergence_audit.csv')
    assert len(audit) == 3  # source bilstm + bilstm_scratch + bilstm_pretrained
    contrasts = pd.read_csv(root / 'paired_contrasts.csv')
    assert 'F9_bilstm' in set(contrasts['family'])
    ms = pd.read_csv(root / 'metrics_by_site.csv')
    assert set(ms['model']) == {'bilstm_scratch', 'bilstm_zeroshot_cal', 'bilstm_pretrained'}
    assert ms['nmae'].notna().all()


