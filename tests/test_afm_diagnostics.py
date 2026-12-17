"""End-to-end tests for E00-E07 zero-retrain AFM diagnostics and rf_anchor_zeroshot_cal."""
import copy
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from fluxgapfill.experiments import runner
from fluxgapfill.experiments.afm_diagnostics import run_all_diagnostics
from fluxgapfill.experiments.config import DEFAULTS
from fluxgapfill.experiments.report import report


def _write_site_with_wtd(path, seed, n=1200, scale=10.0, offset=20.0, invert_wtd=False):
    rng = np.random.default_rng(seed)
    t = pd.date_range('2020-01-01', periods=n, freq='30min')
    h = np.arange(n)
    ta = 10 + 10 * np.sin(2 * np.pi * h / 480) + 3 * np.sin(2 * np.pi * h / 48) + rng.normal(0, 0.4, n)
    sw = np.maximum(0, 400 * np.sin(2 * np.pi * (h % 48) / 48))
    ws = 2.0 + rng.normal(0, 0.2, n)
    pa = 101.0 + rng.normal(0, 0.1, n)
    vpd = np.maximum(0.1, 0.5 + 0.03 * ta)
    wtd = -0.1 + 0.15 * np.cos(2 * np.pi * h / 480) + rng.normal(0, 0.02, n)
    if invert_wtd:
        wtd = -wtd
    fch4 = offset + scale * (0.5 * np.sin(2 * np.pi * h / 48) + 0.08 * ta + 0.5 * (-wtd if invert_wtd else wtd) + rng.normal(0, 0.15, n))
    # Insert realistic natural gaps (lengths 1..6) so empirical gap distribution is non-empty
    for s in range(25, n - 15, 37):
        gl = int(rng.integers(1, 5))
        fch4[s:s + gl] = np.nan
    df = pd.DataFrame({
        'TIMESTAMP_END': t.strftime('%Y%m%d%H%M').astype('int64'),
        'FCH4': fch4, 'TA_F': ta, 'SW_IN_F': sw, 'VPD_F': vpd, 'WS_F': ws, 'PA_F': pa,
        'WTD_F': wtd,
    })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_afm_diagnostics_e00_through_e07_and_rf_zeroshot(tmp_path):
    torch.set_num_threads(1)
    target_root = tmp_path / 'targets'
    archive_root = tmp_path / 'archive'
    archive_root.mkdir()
    _write_site_with_wtd(target_root / 'T-01' / 'raw.csv', 1, invert_wtd=True)
    _write_site_with_wtd(target_root / 'T-02' / 'raw.csv', 2, scale=40.0, offset=80.0, invert_wtd=False)
    for sid, sd in [('S-01', 3), ('S-02', 4)]:
        csv_p = tmp_path / f'FLX_{sid}_FLUXNET-CH4_HH_2020-2020_1-1.csv'
        _write_site_with_wtd(csv_p, sd)
        with zipfile.ZipFile(archive_root / f'FLX_{sid}_FLUXNET-CH4_2020-2020_1-1.zip', 'w') as zf:
            zf.write(csv_p, arcname=csv_p.name)

    meta = tmp_path / 'meta.csv'
    pd.DataFrame([
        {'SITE_ID': 'T-01', 'LAT': 40.0, 'LON': -100.0, 'SITE_CLASSIFICATION': 'Fen', 'FLUXNET-CH4_DATA_POLICY': 'CCBY4.0'},
        {'SITE_ID': 'T-02', 'LAT': 45.0, 'LON': -90.0, 'SITE_CLASSIFICATION': 'Bog', 'FLUXNET-CH4_DATA_POLICY': 'CCBY4.0'},
        {'SITE_ID': 'S-01', 'LAT': 52.0, 'LON': -110.0, 'SITE_CLASSIFICATION': 'Marsh', 'FLUXNET-CH4_DATA_POLICY': 'CCBY4.0'},
        {'SITE_ID': 'S-02', 'LAT': 58.0, 'LON': -120.0, 'SITE_CLASSIFICATION': 'Swamp', 'FLUXNET-CH4_DATA_POLICY': 'CCBY4.0'},
    ]).to_csv(meta, index=False)

    fmap = tmp_path / 'feature_map_verified.csv'
    pd.DataFrame([
        {'site': 'T-01', 'channel': 'water_table_depth', 'column': 'WTD_F', 'multiplier': -1, 'offset': 0, 'verified': 'true'},
        {'site': 'T-02', 'channel': 'water_table_depth', 'column': 'WTD_F', 'multiplier': 1, 'offset': 0, 'verified': 'true'},
    ]).to_csv(fmap, index=False)

    # 1. Baseline run (Exp1+2)
    c1 = copy.deepcopy(DEFAULTS)
    c1.update(run_id='base_diag_test', publication=False, features=['baseline'], seeds=[11],
              models=['linear', 'xgb_anchor', 'bert_scratch', 'bert_zeroshot', 'bert_zeroshot_cal', 'bert_pretrained'])
    c1['data'].update(target_root=str(target_root), archive_root=str(archive_root),
                      metadata_path=str(meta), output_root=str(tmp_path / 'runs'),
                      target_sites=['T-01', 'T-02'], excluded_source_sites=['T-01', 'T-02'],
                      source_min_fit_observations=50)
    c1['scenes'].update(window=48, gaps=[1, 6, 12], max_gaps=6, min_summary_gaps=2, realistic_fractions=[])
    c1['network'].update(d_model=16, heads=2, layers=1, feedforward=32, norm_first=True, activation='gelu')
    c1['training'].update(source_steps=4, target_steps=4, batch_size=2, accumulate=1,
                          validate_every=2, checkpoint_every=2, train_windows=8, xgb_trials=2,
                          validation_gaps=2, lr_schedule='warmup_cosine', warmup_steps=1,
                          patience_validations=5, min_steps=2, keep_resume_checkpoint=False)
    c1['evaluation'].update(bootstrap=50, min_calibration_blocks=2)
    c1['execution'].update(device='cpu', threads=1)

    runner.prepare(c1)
    runner.train(c1)
    runner.predict(c1)
    runner.score(c1)
    report(c1)

    # 2. Extra ML run including rf_anchor_zeroshot_cal
    c2 = copy.deepcopy(c1)
    c2['run_id'] = 'extra_ml_diag_test'
    c2['models'] = ['rf', 'rf_anchor', 'rf_anchor_zeroshot_cal', 'rf_anchor_pooled']
    runner.prepare(c2)
    runner.train(c2)
    runner.predict(c2)
    runner.score(c2)
    r2 = runner.root_for(c2)
    assert (r2 / 'sources/baseline__11__rf_anchor/model.joblib').exists()
    rf_zs_sum = json.loads((r2 / 'tasks/T-01__baseline__11__rf_anchor_zeroshot_cal/training_summary.json').read_text())
    assert rf_zs_sum['target_fch4_used_in_training'] is False

    # 3. Run ALL zero-retrain AFM diagnostics (E00, E02, E03, E04, E05, E06, E07)
    diag_dir = tmp_path / 'diag_out'
    summary = run_all_diagnostics(
        baseline_run=runner.root_for(c1),
        extra_runs=[r2],
        out_dir=diag_dir,
        feature_map=fmap,
        target_root=target_root,
        device='cpu',
    )
    assert summary['e00_leakage_all_passed'] is True
    assert (diag_dir / 'e00_leakage_test.csv').exists()
    assert (diag_dir / 'e00_data_budget_audit.csv').exists()

    # E02 checks
    tw = pd.read_csv(diag_dir / 'e02_ta_wtd_response.csv')
    assert not tw.empty and {'low_wtd', 'high_wtd'} <= set(tw['wtd_regime'])
    pk = pd.read_csv(diag_dir / 'e02_peak_attenuation.csv')
    assert not pk.empty and 'rel_attenuation' in pk.columns
    ct = pd.read_csv(diag_dir / 'e02_center_third_error.csv')
    assert not ct.empty and {'full_nmae', 'center_third_nmae', 'daytime_nmae'} <= set(ct.columns)

    # E03 2x2 scale decomposition checks
    e03 = pd.read_csv(diag_dir / 'e03_scale_decomposition_summary.csv')
    assert {'A_src_mean_src_std', 'B_tgt_mean_src_std', 'C_src_mean_tgt_std', 'D_tgt_mean_tgt_std', 'E_finetuned'} <= set(e03.columns)
    assert e03['D_tgt_mean_tgt_std'].notna().all()

    # E04 met permutation checks
    e04 = pd.read_csv(diag_dir / 'e04_met_permutation_summary.csv')
    assert not e04.empty and 'delta_nmae_perm' in e04.columns

    # E05 contiguous new-site checks
    e05 = pd.read_csv(diag_dir / 'e05_new_site_contiguous_summary.csv')
    assert set(e05['calendar_days']) == {7, 30, 90, 180}
    assert e05['bert_zeroshot_cal_nmae'].notna().all()

    # E06 inflection & realistic outages checks
    e06_inf = pd.read_csv(diag_dir / 'e06_inflection_12h_18h.csv')
    assert set(e06_inf['gap_steps']) == {24, 36}
    assert 'rf_anchor_zeroshot_cal' in set(e06_inf['model'])
    e06_real = pd.read_csv(diag_dir / 'e06_realistic_outages.csv')
    assert not e06_real.empty
    assert {'nmae_equal_site', 'nmae_equal_gap', 'nmae_equal_point'} <= set(e06_real.columns)

    # E07 master contrasts & LOO checks
    e07 = pd.read_csv(diag_dir / 'e07_paired_master.csv')
    assert 'rf_anchor_zeroshot_cal' in set(e07['comparator'])
    assert {'delta_mean', 'delta_median', 'site_ci_low', 'cluster_ci_low', 'p_site_holm'} <= set(e07.columns)
    loo = pd.read_csv(diag_dir / 'e07_leave_one_site_out.csv')
    assert len(loo) == len(e07) * 2
