"""Zero-retrain AFM post-hoc diagnostics & reviewer-aligned extensions (E00-E07).

Reuses frozen run artifacts (manifest, scenes, trained checkpoints, predictions)
without modifying any completed run directory.
"""
import copy
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .baselines import Linear, TreePredictor, anchor_features, sample_anchor_dataset
from .config import encoder_backbone
from .data import feature_mapping, load_site, read_raw
from .evaluation import holm, spatial_clusters
from .io import atomic_frame, atomic_json, read_json, seed_for
from .network import load_encoder
from .runner import completed, resolve_source_directory, task_id
from .scenes import build_input, make_scenes, truth

CH4_STEP_TO_G_M2 = 1800.0 * 16.04 * 1e-9  # 1 nmol CH4 m-2 s-1 * 30 min -> g CH4 m-2


def _load_run_manifest(run_dir):
    run_dir = Path(run_dir)
    manifest = read_json(run_dir / 'manifest.json')
    return manifest['config']


def _load_predictor_for_task(run_dir, c, site, feature, seed, model, device=None):
    run_dir = Path(run_dir)
    c_eval = copy.deepcopy(c)
    if device is not None:
        c_eval['execution']['device'] = device
        if device == 'cpu':
            c_eval['publication'] = False
    directory = run_dir / 'tasks' / task_id(site.site, feature, seed, model)
    if model == 'linear':
        return Linear(), None
    if model in ['xgb', 'xgb_anchor', 'rf', 'rf_anchor', 'mlp', 'xgb_anchor_pooled', 'rf_anchor_pooled']:
        return joblib.load(directory / 'model.joblib'), None
    if model in ['xgb_anchor_zeroshot_cal', 'rf_anchor_zeroshot_cal']:
        tag = 'rf_anchor' if model == 'rf_anchor_zeroshot_cal' else 'xgb_anchor'
        src_dir = run_dir / 'sources' / f'{feature}__{seed}__{tag}'
        return joblib.load(src_dir / 'model.joblib'), None
    if model in ['bert_zeroshot', 'bert_zeroshot_cal', 'bilstm_zeroshot_cal']:
        backbone = encoder_backbone(model)
        src_dir = run_dir / 'sources' / f'{feature}__{seed}__{backbone}'
        pred = load_encoder(src_dir / 'best.pt', site, c_eval, causal=False, backbone=backbone)
        y_norm = None
        if model == 'bert_zeroshot':
            stats = read_json(src_dir / 'source_y_stats.json')
            y_norm = (stats['pooled_mean'], stats['pooled_std'])
        return pred, y_norm
    if model in ['bert_scratch', 'bert_pretrained', 'bilstm_scratch', 'bilstm_pretrained',
                 'gpt_scratch', 'gpt_pretrained', 'causal_scratch', 'causal_pretrained']:
        backbone = encoder_backbone(model)
        pred = load_encoder(directory / 'best.pt', site, c_eval,
                            causal=(backbone == 'causal'), backbone=backbone)
        return pred, None
    return None, None


def _predict_scenes(predictor, site, scenes, y_norm=None, batch_size=32, x_override=None):
    outputs = []
    for start in range(0, len(scenes), batch_size):
        subset = scenes[start:start + batch_size]
        inputs = []
        for r in subset:
            inp = build_input(site, r, y_norm=y_norm)
            if x_override is not None:
                a, b = r['window_start'], r['window_stop']
                inp.x = x_override[a:b].copy()
            inputs.append(inp)
        preds = predictor.predict(inputs)
        for r, inp, vals in zip(subset, inputs, preds):
            outputs.append((r, inp, np.asarray(vals, dtype=float)))
    return outputs


def _season_of_month(months):
    # Meteorological seasons: 0=DJF, 1=MAM, 2=JJA, 3=SON
    return np.where(np.isin(months, [12, 1, 2]), 0,
           np.where(np.isin(months, [3, 4, 5]), 1,
           np.where(np.isin(months, [6, 7, 8]), 2, 3)))


# =============================================================================
# E00: Indirect Leakage Permutation Test & Data Budget Transparency Audit
# =============================================================================

def run_e00_leakage_and_budget(run_dirs, out_dir, device='cpu'):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = [Path(d) for d in run_dirs]

    # 1. Indirect leakage permutation test on the primary run (first run_dir)
    primary = run_dirs[0]
    c = _load_run_manifest(primary)
    feature = c['features'][0]
    seed = c['seeds'][0]
    records = read_json(primary / 'scenes.json')
    targets = c['data']['target_sites']
    sentinels = [s for s in ['JP-Mse', 'US-Uaf', 'US-OWC'] if s in targets]
    if not sentinels:
        sentinels = targets[:min(3, len(targets))]

    leak_rows = []
    rng = np.random.default_rng(20261217)
    for site_name in sentinels:
        site_orig = load_site(primary, site_name, feature, c, seed)
        test_scenes = [r for r in records
                       if r['site'] == site_name and r['seed'] == seed
                       and r['split'] == 'test' and r['scenario'] == 'fixed'][:8]
        if not test_scenes:
            continue

        # Perturb each scene's own hidden query labels independently (since fixed scenes are independent scenarios)
        orig_inputs, perm_inputs = [], []
        max_x_diff, max_vy_diff, max_obs_diff = 0.0, 0.0, 0.0
        for r in test_scenes:
            i0 = build_input(site_orig, r)
            site_perm = copy.deepcopy(site_orig)
            seg = site_perm.y[r['start']:r['stop']].copy()
            valid = np.isfinite(seg)
            if valid.any():
                vals = seg[valid]
                rng.shuffle(vals)
                seg[valid] = vals + 12345.0
                site_perm.y[r['start']:r['stop']] = seg
            i1 = build_input(site_perm, r)
            orig_inputs.append(i0)
            perm_inputs.append(i1)
            max_x_diff = max(max_x_diff, float(np.max(np.abs(i0.x - i1.x))))
            max_vy_diff = max(max_vy_diff, float(np.max(np.abs(i0.visible_y - i1.visible_y))))
            max_obs_diff = max(max_obs_diff, float(np.max(np.abs(i0.observed.astype(float) - i1.observed.astype(float)))))

        models_to_check = [m for m in ['linear', 'xgb_anchor', 'rf_anchor', 'bert_pretrained', 'bert_zeroshot_cal']
                           if m in c['models']]
        for model in models_to_check:
            tdir = primary / 'tasks' / task_id(site_name, feature, seed, model)
            if not completed(tdir):
                continue
            pred_obj, y_norm = _load_predictor_for_task(primary, c, site_orig, feature, seed, model, device=device)
            if pred_obj is None:
                continue
            p0 = np.concatenate(pred_obj.predict(orig_inputs))
            p1 = np.concatenate(pred_obj.predict(perm_inputs))
            max_pdiff = float(np.max(np.abs(p0 - p1)))
            leak_rows.append({
                'run_id': c['run_id'], 'site': site_name, 'model': model,
                'n_scenes_tested': len(test_scenes),
                'max_input_x_diff': max_x_diff, 'max_visible_y_diff': max_vy_diff,
                'max_obs_mask_diff': max_obs_diff, 'max_prediction_diff': max_pdiff,
                'passed': bool(max_x_diff == 0.0 and max_vy_diff == 0.0 and max_obs_diff == 0.0 and max_pdiff < 1e-5),
            })
    leak_df = pd.DataFrame(leak_rows)
    atomic_frame(leak_df, out_dir / 'e00_leakage_test.csv')

    # 2. Data-budget transparency audit across all runs
    budget_rows = []
    for rdir in run_dirs:
        if not (rdir / 'manifest.json').exists():
            continue
        rc = _load_run_manifest(rdir)
        recs = read_json(rdir / 'scenes.json')
        feat = rc['features'][0]
        for site_name in rc['data']['target_sites']:
            frame = pd.read_parquet(rdir / 'sites' / f'{site_name}.parquet')
            y_all = frame['FCH4'].to_numpy(dtype=float)
            sd0 = load_site(rdir, site_name, feat, rc, rc['seeds'][0])
            b = sd0.bounds
            fit_total = int(np.isfinite(y_all[b['fit'][0]:b['fit'][1]]).sum())
            sel_obs = int(np.isfinite(y_all[b['selection'][0]:b['selection'][1]]).sum())
            cal_obs = int(np.isfinite(y_all[b['calibration'][0]:b['calibration'][1]]).sum())
            test_obs = int(np.isfinite(y_all[b['test'][0]:b['test'][1]]).sum())
            fit_ret = int(sd0.state.get('fit_observed_retained', fit_total))
            t_recs = [r for r in recs if r['site'] == site_name and r['seed'] == rc['seeds'][0]
                      and r['split'] == 'test' and r['scenario'] == 'fixed']
            anc_counts = [int(build_input(sd0, r).observed.sum()) for r in t_recs]
            budget_rows.append({
                'run_id': rc['run_id'], 'feature': feat, 'site': site_name,
                'fit_fraction': rc['training']['fit_fraction'],
                'fit_sampling': rc['training'].get('fit_sampling', 'uniform_days'),
                'fit_total_obs': fit_total, 'fit_retained_obs': fit_ret,
                'selection_obs': sel_obs, 'calibration_obs': cal_obs, 'test_obs': test_obs,
                'n_test_scenes_seed0': len(t_recs),
                'mean_visible_anchors_per_test_scene': float(np.mean(anc_counts)) if anc_counts else np.nan,
            })
    budget_df = pd.DataFrame(budget_rows)
    atomic_frame(budget_df, out_dir / 'e00_data_budget_audit.csv')
    return leak_df, budget_df


# =============================================================================
# E02: Land-Atmosphere Biophysical Diagnostics (TA x WTD, Peaks, Center-Third)
# =============================================================================

def _load_harmonized_drivers(site_name, run_dir, target_root='data', fmap=None):
    """Return DataFrame indexed by timestamp with TA_F, SW_IN_F, WTD_harmonized, FCH4, split."""
    site_pq = Path(run_dir) / 'sites' / f'{site_name}.parquet'
    frame = pd.read_parquet(site_pq)[['timestamp', 'FCH4', 'TA_F', 'SW_IN_F']].copy()
    if 'water_table_depth' in pd.read_parquet(site_pq).columns:
        frame['WTD_harm'] = pd.read_parquet(site_pq)['water_table_depth'].to_numpy(dtype=float)
    else:
        raw_path = Path(target_root) / site_name / 'raw.csv'
        if raw_path.exists() and fmap and (site_name, 'water_table_depth') in fmap:
            m = fmap[(site_name, 'water_table_depth')]
            if m['column']:
                raw = read_raw(raw_path, None)
                if m['column'] in raw.columns:
                    w = pd.to_numeric(raw[m['column']], errors='coerce') * float(m['multiplier']) + float(m['offset'])
                    w_map = pd.Series(w.to_numpy(dtype=float), index=raw['timestamp'])
                    frame['WTD_harm'] = frame['timestamp'].map(w_map).to_numpy(dtype=float)
                else:
                    frame['WTD_harm'] = np.nan
            else:
                frame['WTD_harm'] = np.nan
        else:
            frame['WTD_harm'] = np.nan
    return frame


def run_e02_biophysical_diagnostics(run_dirs, out_dir, feature_map_path=None, target_root='data'):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = [Path(d) for d in run_dirs if (Path(d) / 'manifest.json').exists()]
    fmap = feature_mapping(feature_map_path) if (feature_map_path and Path(feature_map_path).exists()) else {}

    # Cache site drivers & fit-split reference bins once
    driver_cache = {}
    site_ref = {}
    first_c = _load_run_manifest(run_dirs[0])
    for site_name in first_c['data']['target_sites']:
        drv = _load_harmonized_drivers(site_name, run_dirs[0], target_root=target_root, fmap=fmap)
        n = len(drv)
        fit_end = int(np.floor(n * first_c['split']['fit']))
        fit_part = drv.iloc[:fit_end]
        ta_valid = fit_part['TA_F'].dropna().to_numpy()
        edges = np.quantile(ta_valid, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]) if len(ta_valid) >= 20 else np.array([-np.inf, np.inf])
        edges[0], edges[-1] = -np.inf, np.inf
        edges = np.unique(edges)
        wtd_valid = fit_part['WTD_harm'].dropna().to_numpy()
        wtd_med = float(np.median(wtd_valid)) if len(wtd_valid) >= 20 else np.nan
        f_valid = fit_part['FCH4'].dropna().to_numpy()
        p90_fit = float(np.quantile(f_valid, 0.90)) if len(f_valid) >= 20 else np.nan
        driver_cache[site_name] = drv.set_index('timestamp')[['TA_F', 'SW_IN_F', 'WTD_harm']]
        site_ref[site_name] = {'ta_edges': edges, 'wtd_med': wtd_med, 'p90_fit': p90_fit}

    ta_wtd_rows, peak_rows, center_rows = [], [], []

    for rdir in run_dirs:
        rc = _load_run_manifest(rdir)
        run_id = rc['run_id']
        for feature in rc['features']:
            for model in rc['models']:
                frames = []
                for site_name in rc['data']['target_sites']:
                    for seed in rc['seeds']:
                        p = rdir / 'tasks' / task_id(site_name, feature, seed, model) / 'predictions.parquet'
                        if p.exists():
                            df = pd.read_parquet(p)
                            df = df[(df['split'] == 'test') & (df['scenario'] == 'fixed')].copy()
                            frames.append(df)
                if not frames:
                    continue
                all_p = pd.concat(frames, ignore_index=True)
                all_p = all_p[np.isfinite(all_p['truth']) & np.isfinite(all_p['prediction'])].copy()
                if all_p.empty:
                    continue

                # Compute within-scene step index & center-third mask
                all_p['step_idx'] = all_p.groupby(['site', 'seed', 'scene_id']).cumcount()
                g = all_p['gap_steps'].to_numpy()
                idx = all_p['step_idx'].to_numpy()
                lo = g // 3
                hi = g - lo
                all_p['in_center_third'] = np.where(g >= 3, (idx >= lo) & (idx < hi), True)

                # Attach site-level drivers & bins
                site_chunks = []
                for site_name, grp in all_p.groupby('site'):
                    if site_name not in driver_cache:
                        continue
                    drv = driver_cache[site_name]
                    ref = site_ref[site_name]
                    g2 = grp.join(drv, on='timestamp', how='left')
                    g2['ta_bin'] = pd.cut(g2['TA_F'], bins=ref['ta_edges'], labels=False, include_lowest=True)
                    if np.isfinite(ref['wtd_med']):
                        g2['wtd_regime'] = np.where(g2['WTD_harm'].isna(), 'missing',
                                           np.where(g2['WTD_harm'] >= ref['wtd_med'], 'high_wtd', 'low_wtd'))
                    else:
                        g2['wtd_regime'] = 'missing'
                    g2['is_peak_p90'] = np.isfinite(ref['p90_fit']) & (g2['truth'] >= ref['p90_fit'])
                    g2['is_daytime'] = g2['SW_IN_F'] > 10.0
                    g2['date'] = pd.to_datetime(g2['timestamp']).dt.date
                    site_chunks.append(g2)
                if not site_chunks:
                    continue
                full = pd.concat(site_chunks, ignore_index=True)

                # 1. TA x WTD bin response fidelity (average across seeds per site/timestamp first or keep seed mean)
                ts_avg = full.groupby(['site', 'timestamp', 'ta_bin', 'wtd_regime', 'date'], observed=True).agg(
                    truth=('truth', 'mean'), prediction=('prediction', 'mean'),
                    y_std=('y_std', 'first'), n_scenes=('scene_id', 'nunique'),
                ).reset_index()
                valid_tw = ts_avg[ts_avg['wtd_regime'].isin(['low_wtd', 'high_wtd']) & ts_avg['ta_bin'].notna()]
                for (site_name, tbin, wreg), cell in valid_tw.groupby(['site', 'ta_bin', 'wtd_regime']):
                    n_obs = int(len(cell))
                    n_days = int(cell['date'].nunique())
                    n_gaps = int(cell['n_scenes'].sum())
                    obs_m = float(cell['truth'].mean())
                    pred_m = float(cell['prediction'].mean())
                    ys = float(cell['y_std'].iloc[0])
                    ta_wtd_rows.append({
                        'run_id': run_id, 'feature': feature, 'model': model,
                        'site': site_name, 'ta_bin': int(tbin), 'wtd_regime': wreg,
                        'n_obs': n_obs, 'n_days': n_days, 'n_gaps': n_gaps,
                        'cell_supported': bool(n_obs >= 10 and n_days >= 3 and n_gaps >= 2),
                        'obs_mean': obs_m, 'pred_mean': pred_m,
                        'signed_bias': pred_m - obs_m, 'abs_bin_err': abs(pred_m - obs_m),
                        'norm_abs_bin_err': abs(pred_m - obs_m) / ys if ys > 1e-8 else np.nan,
                    })

                # 2. High-flux peak attenuation (> P90 fit threshold)
                full['dur_group'] = np.where(full['gap_steps'] < 48, 'short_lt_1d', 'long_ge_1d')
                for dgrp in ['all', 'short_lt_1d', 'long_ge_1d']:
                    sub = full[full['is_peak_p90']] if dgrp == 'all' else full[full['is_peak_p90'] & (full['dur_group'] == dgrp)]
                    if sub.empty:
                        continue
                    for site_name, sg in sub.groupby('site'):
                        obs_m = float(sg['truth'].mean())
                        pred_m = float(sg['prediction'].mean())
                        ys = float(sg['y_std'].iloc[0])
                        peak_rows.append({
                            'run_id': run_id, 'feature': feature, 'model': model,
                            'duration_group': dgrp, 'site': site_name, 'n_points': int(len(sg)),
                            'obs_p90_mean': obs_m, 'pred_p90_mean': pred_m,
                            'signed_bias': pred_m - obs_m,
                            'mae': float(np.mean(np.abs(sg['prediction'] - sg['truth']))),
                            'nmae': float(np.mean(np.abs(sg['prediction'] - sg['truth'])) / ys),
                            'rel_attenuation': float((pred_m - obs_m) / obs_m) if abs(obs_m) > 1e-6 else np.nan,
                        })

                # 3. Center-third error, day/night coverage & anchor distance by gap length
                full['abs_norm_err'] = np.abs(full['prediction'] - full['truth']) / full['y_std']
                for (site_name, gs), sg in full.groupby(['site', 'gap_steps']):
                    ct = sg[sg['in_center_third']]
                    day = sg[sg['is_daytime']]
                    ngt = sg[~sg['is_daytime']]
                    nearest = np.nanmin(np.column_stack([
                        sg['left_anchor_steps'].to_numpy(dtype=float),
                        sg['right_anchor_steps'].to_numpy(dtype=float),
                    ]), axis=1)
                    center_rows.append({
                        'run_id': run_id, 'feature': feature, 'model': model,
                        'site': site_name, 'gap_steps': int(gs),
                        'n_points': int(len(sg)),
                        'n_scenes': int(sg['scene_id'].nunique()),
                        'full_nmae': float(sg['abs_norm_err'].mean()),
                        'center_third_nmae': float(ct['abs_norm_err'].mean()) if not ct.empty else np.nan,
                        'daytime_nmae': float(day['abs_norm_err'].mean()) if not day.empty else np.nan,
                        'nighttime_nmae': float(ngt['abs_norm_err'].mean()) if not ngt.empty else np.nan,
                        'daytime_fraction': float(sg['is_daytime'].mean()),
                        'mean_nearest_anchor_steps': float(np.nanmean(nearest)) if np.isfinite(nearest).any() else np.nan,
                    })

    tw_df = pd.DataFrame(ta_wtd_rows)
    pk_df = pd.DataFrame(peak_rows)
    ct_df = pd.DataFrame(center_rows)
    atomic_frame(tw_df, out_dir / 'e02_ta_wtd_response.csv')
    atomic_frame(pk_df, out_dir / 'e02_peak_attenuation.csv')
    atomic_frame(ct_df, out_dir / 'e02_center_third_error.csv')

    # Summarize TA x WTD fidelity per (run_id, feature, model)
    sum_rows = []
    if not tw_df.empty:
        sup = tw_df[tw_df['cell_supported']]
        for (rid, feat, mod), grp in sup.groupby(['run_id', 'feature', 'model']):
            w_mae = float(np.average(grp['abs_bin_err'], weights=grp['n_obs']))
            w_nmae = float(np.average(grp['norm_abs_bin_err'], weights=grp['n_obs']))
            piv = grp.pivot_table(index=['site', 'ta_bin'], columns='wtd_regime',
                                  values=['obs_mean', 'pred_mean']).dropna()
            if not piv.empty and 'high_wtd' in piv['obs_mean'] and 'low_wtd' in piv['obs_mean']:
                obs_diff = piv['obs_mean']['high_wtd'] - piv['obs_mean']['low_wtd']
                pred_diff = piv['pred_mean']['high_wtd'] - piv['pred_mean']['low_wtd']
                wtd_bias = float((pred_diff - obs_diff).mean())
                wtd_abs = float((pred_diff - obs_diff).abs().mean())
                n_pairs = int(len(piv))
            else:
                wtd_bias, wtd_abs, n_pairs = np.nan, np.nan, 0
            sum_rows.append({
                'run_id': rid, 'feature': feat, 'model': mod,
                'n_supported_cells': int(len(grp)), 'n_sites': int(grp['site'].nunique()),
                'weighted_bin_mae': w_mae, 'weighted_bin_nmae': w_nmae,
                'n_wtd_contrast_pairs': n_pairs,
                'wtd_contrast_bias': wtd_bias, 'wtd_contrast_abs_err': wtd_abs,
            })
    sum_df = pd.DataFrame(sum_rows)
    atomic_frame(sum_df, out_dir / 'e02_ta_wtd_summary.csv')
    return sum_df, pk_df, ct_df


# =============================================================================
# E03: 2x2 Scale Decomposition (Frozen Source Weights, Zero Retraining)
# =============================================================================

def run_e03_scale_decomposition(baseline_run_dir, out_dir, device='cuda'):
    baseline_run_dir = Path(baseline_run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = _load_run_manifest(baseline_run_dir)
    feature = c['features'][0]
    records = read_json(baseline_run_dir / 'scenes.json')

    site_rows = []
    for seed in c['seeds']:
        src_dir = baseline_run_dir / 'sources' / f'{feature}__{seed}__bidirectional'
        if not (src_dir / 'best.pt').exists():
            continue
        src_stats = read_json(src_dir / 'source_y_stats.json')
        src_mu, src_sd = float(src_stats['pooled_mean']), float(src_stats['pooled_std'])
        c_eval = copy.deepcopy(c)
        c_eval['execution']['device'] = device
        if device == 'cpu':
            c_eval['publication'] = False
        first_site = load_site(baseline_run_dir, c['data']['target_sites'][0], feature, c, seed)
        enc = load_encoder(src_dir / 'best.pt', first_site, c_eval, causal=False, backbone='bidirectional')

        for site_name in c['data']['target_sites']:
            site = load_site(baseline_run_dir, site_name, feature, c, seed)
            tgt_mu, tgt_sd = float(site.state['y_mean']), float(site.state['y_std'])
            test_scenes = [r for r in records
                           if r['site'] == site_name and r['seed'] == seed
                           and r['split'] == 'test' and r['scenario'] == 'fixed']
            if not test_scenes:
                continue
            regimes = {
                'A_src_mean_src_std': (src_mu, src_sd),
                'B_tgt_mean_src_std': (tgt_mu, src_sd),
                'C_src_mean_tgt_std': (src_mu, tgt_sd),
                'D_tgt_mean_tgt_std': (tgt_mu, tgt_sd),
            }
            rec_out = {'site': site_name, 'seed': seed, 'tgt_mean': tgt_mu, 'tgt_std': tgt_sd,
                       'src_mean': src_mu, 'src_std': src_sd}
            for tag, y_norm in regimes.items():
                preds = _predict_scenes(enc, site, test_scenes, y_norm=y_norm,
                                        batch_size=c['training']['batch_size'])
                by_gap = {}
                for r, _, vals in preds:
                    t = truth(site, r)
                    good = np.isfinite(t)
                    if good.any():
                        by_gap.setdefault(r['gap_steps'], []).append(float(np.mean(np.abs(vals[good] - t[good])) / tgt_sd))
                rec_out[tag] = float(np.mean([np.mean(v) for v in by_gap.values()]))

            # E: fine-tuned bert_pretrained from existing predictions.parquet
            pre_p = baseline_run_dir / 'tasks' / task_id(site_name, feature, seed, 'bert_pretrained') / 'predictions.parquet'
            if pre_p.exists():
                df_pre = pd.read_parquet(pre_p)
                df_pre = df_pre[(df_pre['split'] == 'test') & (df_pre['scenario'] == 'fixed') & np.isfinite(df_pre['truth'])]
                df_pre['ane'] = np.abs(df_pre['prediction'] - df_pre['truth']) / df_pre['y_std']
                rec_out['E_finetuned'] = float(df_pre.groupby('gap_steps')['ane'].mean().mean())
            else:
                rec_out['E_finetuned'] = np.nan
            site_rows.append(rec_out)

    raw_df = pd.DataFrame(site_rows)
    by_site = raw_df.groupby('site').mean(numeric_only=True).reset_index()
    by_site['delta_center_B_minus_A'] = by_site['B_tgt_mean_src_std'] - by_site['A_src_mean_src_std']
    by_site['delta_scale_C_minus_A'] = by_site['C_src_mean_tgt_std'] - by_site['A_src_mean_src_std']
    by_site['interaction_D_B_C_A'] = (by_site['D_tgt_mean_tgt_std'] - by_site['B_tgt_mean_src_std']
                                      - by_site['C_src_mean_tgt_std'] + by_site['A_src_mean_src_std'])
    by_site['delta_finetune_E_minus_D'] = by_site['E_finetuned'] - by_site['D_tgt_mean_tgt_std']
    atomic_frame(by_site, out_dir / 'e03_scale_decomposition_by_site.csv')

    sum_rows = []
    for subset_name, sub in [
        ('all_sites', by_site),
        ('excl_US_Uaf_US_OWC', by_site[~by_site['site'].isin(['US-Uaf', 'US-OWC'])]),
    ]:
        if sub.empty:
            continue
        sum_rows.append({
            'subset': subset_name, 'n_sites': int(len(sub)),
            'A_src_mean_src_std': float(sub['A_src_mean_src_std'].mean()),
            'B_tgt_mean_src_std': float(sub['B_tgt_mean_src_std'].mean()),
            'C_src_mean_tgt_std': float(sub['C_src_mean_tgt_std'].mean()),
            'D_tgt_mean_tgt_std': float(sub['D_tgt_mean_tgt_std'].mean()),
            'E_finetuned': float(sub['E_finetuned'].mean()),
            'delta_center_B_minus_A': float(sub['delta_center_B_minus_A'].mean()),
            'delta_scale_C_minus_A': float(sub['delta_scale_C_minus_A'].mean()),
            'interaction_D_B_C_A': float(sub['interaction_D_B_C_A'].mean()),
            'delta_finetune_E_minus_D': float(sub['delta_finetune_E_minus_D'].mean()),
        })
    sum_df = pd.DataFrame(sum_rows)
    atomic_frame(sum_df, out_dir / 'e03_scale_decomposition_summary.csv')
    return by_site, sum_df


# =============================================================================
# E04: Test-Time In-Season Full-Day Meteorological Permutation (Zero Retrain)
# =============================================================================

def _permute_met_by_season_days(site, seed):
    """Permute meteorological columns & visibility flags by complete calendar days within season.

    Preserves exact diurnal structure, cyclical sin/cos encodings (last 4 cols),
    and visible FCH4 anchors.
    """
    x_perm = site.x.copy()
    n_met = x_perm.shape[1] - 4  # values + visibility flags; last 4 are sin/cos cyclical time
    if n_met <= 0:
        return x_perm
    ts = pd.to_datetime(site.timestamps)
    day_ids = ts.normalize()
    unique_days = pd.Index(day_ids.unique())
    day_seasons = _season_of_month(unique_days.month.to_numpy())
    # Group complete 48-step days by season
    day_positions = {}
    for pos, d in enumerate(day_ids):
        day_positions.setdefault(d, []).append(pos)
    rng = np.random.default_rng(seed_for(seed, site.site, 'e04_met_perm'))
    for seas in range(4):
        s_days = [d for d, sv in zip(unique_days, day_seasons) if sv == seas and len(day_positions[d]) == 48]
        if len(s_days) < 2:
            continue
        shuffled = list(s_days)
        rng.shuffle(shuffled)
        for dst_d, src_d in zip(s_days, shuffled):
            x_perm[day_positions[dst_d], :n_met] = site.x[day_positions[src_d], :n_met]
    return x_perm


def run_e04_met_permutation(baseline_run_dir, out_dir, device='cuda'):
    baseline_run_dir = Path(baseline_run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = _load_run_manifest(baseline_run_dir)
    feature = c['features'][0]
    records = read_json(baseline_run_dir / 'scenes.json')

    rows = []
    models = [m for m in ['bert_pretrained', 'bert_scratch', 'xgb_anchor'] if m in c['models']]
    for seed in c['seeds']:
        for site_name in c['data']['target_sites']:
            site = load_site(baseline_run_dir, site_name, feature, c, seed)
            test_scenes = [r for r in records
                           if r['site'] == site_name and r['seed'] == seed
                           and r['split'] == 'test' and r['scenario'] == 'fixed']
            if not test_scenes:
                continue
            x_perm = _permute_met_by_season_days(site, seed)
            ys = float(site.state['y_std'])
            for model in models:
                tdir = baseline_run_dir / 'tasks' / task_id(site_name, feature, seed, model)
                if not completed(tdir):
                    continue
                pred_obj, y_norm = _load_predictor_for_task(baseline_run_dir, c, site, feature, seed, model, device=device)
                if pred_obj is None:
                    continue
                orig_out = _predict_scenes(pred_obj, site, test_scenes, y_norm=y_norm,
                                           batch_size=c['training']['batch_size'])
                perm_out = _predict_scenes(pred_obj, site, test_scenes, y_norm=y_norm,
                                           batch_size=c['training']['batch_size'], x_override=x_perm)
                for (r, _, v0), (_, _, v1) in zip(orig_out, perm_out):
                    t = truth(site, r)
                    good = np.isfinite(t)
                    if not good.any():
                        continue
                    e0 = float(np.mean(np.abs(v0[good] - t[good])) / ys)
                    e1 = float(np.mean(np.abs(v1[good] - t[good])) / ys)
                    rows.append({
                        'site': site_name, 'seed': seed, 'model': model,
                        'gap_steps': int(r['gap_steps']),
                        'orig_nmae': e0, 'perm_nmae': e1, 'delta_nmae_perm': e1 - e0,
                    })
    df = pd.DataFrame(rows)
    if not df.empty:
        by_site_gap = df.groupby(['site', 'model', 'gap_steps'])[['orig_nmae', 'perm_nmae', 'delta_nmae_perm']].mean().reset_index()
        summary = by_site_gap.groupby(['model', 'gap_steps'])[['orig_nmae', 'perm_nmae', 'delta_nmae_perm']].mean().reset_index()
    else:
        by_site_gap, summary = df, df
    atomic_frame(by_site_gap, out_dir / 'e04_met_permutation_by_site.csv')
    atomic_frame(summary, out_dir / 'e04_met_permutation_summary.csv')
    return summary


# =============================================================================
# E05: Contiguous Calendar-Day New-Site Verification (7, 30, 90, 180 days)
# =============================================================================

def run_e05_contiguous_new_site(baseline_run_dir, out_dir, calendar_days=(7, 30, 90, 180), device='cuda'):
    from sklearn.ensemble import RandomForestRegressor
    baseline_run_dir = Path(baseline_run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = _load_run_manifest(baseline_run_dir)
    feature = c['features'][0]
    records = read_json(baseline_run_dir / 'scenes.json')
    lin = Linear()

    rows = []
    for seed in c['seeds']:
        src_dir = baseline_run_dir / 'sources' / f'{feature}__{seed}__bidirectional'
        if not (src_dir / 'best.pt').exists():
            continue
        src_stats = read_json(src_dir / 'source_y_stats.json')
        src_mu, src_sd = float(src_stats['pooled_mean']), float(src_stats['pooled_std'])
        c_eval = copy.deepcopy(c)
        c_eval['execution']['device'] = device
        if device == 'cpu':
            c_eval['publication'] = False
        first_site = load_site(baseline_run_dir, c['data']['target_sites'][0], feature, c, seed)
        enc = load_encoder(src_dir / 'best.pt', first_site, c_eval, causal=False, backbone='bidirectional')

        for site_name in c['data']['target_sites']:
            site = load_site(baseline_run_dir, site_name, feature, c, seed)
            test_scenes = [r for r in records
                           if r['site'] == site_name and r['seed'] == seed
                           and r['split'] == 'test' and r['scenario'] == 'fixed']
            if not test_scenes:
                continue
            eval_y_std = float(site.state['y_std'])  # Fixed scoring denominator (E07)
            fit_a, fit_b = site.bounds['fit']

            # Precompute linear reference once per site/seed
            lin_out = _predict_scenes(lin, site, test_scenes)
            lin_by_gap = {}
            for r, _, vals in lin_out:
                t = truth(site, r)
                good = np.isfinite(t)
                if good.any():
                    lin_by_gap.setdefault(r['gap_steps'], []).append(float(np.mean(np.abs(vals[good] - t[good])) / eval_y_std))
            lin_nmae = float(np.mean([np.mean(v) for v in lin_by_gap.values()]))

            for days in calendar_days:
                end_idx = min(fit_b, fit_a + int(days) * 48)
                hist_y = site.y[fit_a:end_idx]
                hist_ts = pd.to_datetime(site.timestamps[fit_a:end_idx])
                valid_mask = np.isfinite(hist_y)
                n_valid = int(valid_mask.sum())
                n_days_valid = int(pd.Index(hist_ts[valid_mask].normalize()).nunique()) if n_valid else 0
                seasons = int(len(set(_season_of_month(hist_ts.month.to_numpy()))))
                if n_valid >= 10 and float(np.std(hist_y[valid_mask])) > 1e-6:
                    mu_k = float(np.mean(hist_y[valid_mask]))
                    sd_k = float(np.std(hist_y[valid_mask]))
                    fallback = False
                else:
                    mu_k, sd_k = src_mu, src_sd
                    fallback = True

                # 1. Frozen FluxBERT calibrated strictly on first K contiguous calendar days
                z_out = _predict_scenes(enc, site, test_scenes, y_norm=(mu_k, sd_k),
                                        batch_size=c['training']['batch_size'])
                z_gap = {}
                for r, _, vals in z_out:
                    t = truth(site, r)
                    good = np.isfinite(t)
                    if good.any():
                        z_gap.setdefault(r['gap_steps'], []).append(float(np.mean(np.abs(vals[good] - t[good])) / eval_y_std))
                zs_nmae = float(np.mean([np.mean(v) for v in z_gap.values()]))

                # 2. Local RF+Anchors trained strictly inside first K contiguous calendar days
                rf_nmae, rf_available = np.nan, False
                if (end_idx - fit_a) >= c['scenes']['window'] and not fallback:
                    sub_site = copy.deepcopy(site)
                    sub_site.bounds = dict(site.bounds, fit=(fit_a, end_idx))
                    sub_site.state = dict(site.state, y_mean=mu_k, y_std=sd_k)
                    try:
                        n_win = min(c['training']['train_windows'], max(50, days * 8))
                        x_tr, y_tr = sample_anchor_dataset([sub_site], n_win, c, seed_for(seed, site_name, f'e05_{days}'))
                        if len(y_tr) >= 20:
                            rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5,
                                                       n_jobs=c['execution']['threads'], random_state=seed)
                            rf.fit(x_tr, y_tr)
                            rf_pred = TreePredictor(rf, anchored=True)
                            rf_out = _predict_scenes(rf_pred, site, test_scenes, y_norm=(mu_k, sd_k))
                            rf_gap = {}
                            for r, _, vals in rf_out:
                                t = truth(site, r)
                                good = np.isfinite(t)
                                if good.any():
                                    rf_gap.setdefault(r['gap_steps'], []).append(float(np.mean(np.abs(vals[good] - t[good])) / eval_y_std))
                            rf_nmae = float(np.mean([np.mean(v) for v in rf_gap.values()]))
                            rf_available = True
                    except ValueError:
                        rf_available = False

                rows.append({
                    'site': site_name, 'seed': seed, 'calendar_days': int(days),
                    'actual_calendar_days': round((end_idx - fit_a) / 48.0, 2),
                    'n_valid_fch4': n_valid, 'n_valid_days': n_days_valid,
                    'seasons_covered': seasons, 'scale_fallback_to_source': fallback,
                    'bert_zeroshot_cal_nmae': zs_nmae,
                    'rf_anchor_contiguous_nmae': rf_nmae, 'rf_available': rf_available,
                    'linear_nmae': lin_nmae,
                })

    raw_df = pd.DataFrame(rows)
    by_site = raw_df.groupby(['site', 'calendar_days']).mean(numeric_only=True).reset_index()
    summary = by_site.groupby('calendar_days').agg(
        n_sites=('site', 'nunique'),
        mean_valid_obs=('n_valid_fch4', 'mean'),
        fallback_rate=('scale_fallback_to_source', 'mean'),
        bert_zeroshot_cal_nmae=('bert_zeroshot_cal_nmae', 'mean'),
        rf_anchor_contiguous_nmae=('rf_anchor_contiguous_nmae', 'mean'),
        rf_available_sites=('rf_anchor_contiguous_nmae', lambda s: int(s.notna().sum())),
        linear_nmae=('linear_nmae', 'mean'),
    ).reset_index()
    atomic_frame(by_site, out_dir / 'e05_new_site_contiguous_by_site.csv')
    atomic_frame(summary, out_dir / 'e05_new_site_contiguous_summary.csv')
    return by_site, summary


# =============================================================================
# E06: 12h/18h Inflection Localization & Realistic Empirical Outage Simulation
# =============================================================================

def run_e06_inflection_and_realistic(baseline_run_dir, extra_run_dirs, out_dir, device='cuda'):
    baseline_run_dir = Path(baseline_run_dir)
    extra_run_dirs = [Path(d) for d in (extra_run_dirs or []) if (Path(d) / 'manifest.json').exists()]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = _load_run_manifest(baseline_run_dir)
    feature = c['features'][0]

    # Build new deterministic test scenes: 12h (24), 18h (36) + realistic empirical (0.1, 0.3)
    c_inflect = copy.deepcopy(c)
    c_inflect['scenes']['gaps'] = [g for g in [24, 36] if g < c['scenes']['window']]
    c_inflect['scenes']['realistic_fractions'] = []

    c_real = copy.deepcopy(c)
    c_real['scenes']['gaps'] = []
    c_real['scenes']['realistic_fractions'] = [0.1, 0.3]

    # Discover all (run_dir, model) pairs sharing the same baseline feature & window
    model_sources = []
    for rdir in [baseline_run_dir] + extra_run_dirs:
        rc = _load_run_manifest(rdir)
        if feature not in rc['features'] or rc['scenes']['window'] != c['scenes']['window']:
            continue
        for m in rc['models']:
            if m in ['saits', 'mds']:
                continue  # optional external tools skipped in zero-retrain replay
            if any(em == m for _, em in model_sources):
                continue
            model_sources.append((rdir, m))

    inflect_rows, real_rows = [], []
    for seed in c['seeds']:
        for site_name in c['data']['target_sites']:
            site = load_site(baseline_run_dir, site_name, feature, c, seed)
            inf_scenes, _ = make_scenes(site, seed, c_inflect, splits=('test',))
            real_scenes, _ = make_scenes(site, seed, c_real, splits=('test',))
            ys = float(site.state['y_std'])

            for rdir, model in model_sources:
                rc = _load_run_manifest(rdir)
                tdir = rdir / 'tasks' / task_id(site_name, feature, seed, model)
                if not completed(tdir):
                    continue
                pred_obj, y_norm = _load_predictor_for_task(rdir, rc, site, feature, seed, model, device=device)
                if pred_obj is None:
                    continue

                # 12h / 18h fixed inflection scenes
                if inf_scenes:
                    for r, _, vals in _predict_scenes(pred_obj, site, inf_scenes, y_norm=y_norm,
                                                      batch_size=c['training']['batch_size']):
                        t = truth(site, r)
                        good = np.isfinite(t)
                        if not good.any():
                            continue
                        err = vals[good] - t[good]
                        inflect_rows.append({
                            'site': site_name, 'seed': seed, 'model': model,
                            'gap_steps': int(r['gap_steps']), 'n_points': int(good.sum()),
                            'nmae': float(np.mean(np.abs(err)) / ys),
                            'mae': float(np.mean(np.abs(err))),
                            'bias': float(np.mean(err)),
                        })

                # Realistic empirical gap distribution scenes
                if real_scenes:
                    for r, _, vals in _predict_scenes(pred_obj, site, real_scenes, y_norm=y_norm,
                                                      batch_size=c['training']['batch_size']):
                        t = truth(site, r)
                        good = np.isfinite(t)
                        if not good.any():
                            continue
                        err = vals[good] - t[good]
                        complete = bool(good.all())
                        int_err = float(np.sum(err) * CH4_STEP_TO_G_M2) if complete else np.nan
                        real_rows.append({
                            'site': site_name, 'seed': seed, 'model': model,
                            'scenario': r['scenario'], 'gap_steps': int(r['gap_steps']),
                            'n_points': int(good.sum()),
                            'sum_abs_norm_err': float(np.sum(np.abs(err)) / ys),
                            'nmae': float(np.mean(np.abs(err)) / ys),
                            'mae': float(np.mean(np.abs(err))),
                            'bias': float(np.mean(err)),
                            'complete_truth': complete,
                            'complete_int_err': int_err,
                            'complete_int_abs_err': abs(int_err) if np.isfinite(int_err) else np.nan,
                        })

    inf_df = pd.DataFrame(inflect_rows)
    if not inf_df.empty:
        inf_site = inf_df.groupby(['site', 'model', 'gap_steps'])[['nmae', 'mae', 'bias']].mean().reset_index()
        inf_sum = inf_site.groupby(['model', 'gap_steps'])[['nmae', 'mae', 'bias']].mean().reset_index()
    else:
        inf_sum = inf_df
    atomic_frame(inf_sum, out_dir / 'e06_inflection_12h_18h.csv')

    real_df = pd.DataFrame(real_rows)
    real_sum_rows = []
    if not real_df.empty:
        for (scen, mod), grp in real_df.groupby(['scenario', 'model']):
            eq_site = float(grp.groupby('site')['nmae'].mean().mean())
            eq_gap = float(grp['nmae'].mean())
            eq_point = float(grp['sum_abs_norm_err'].sum() / grp['n_points'].sum())
            mae_site = float(grp.groupby('site')['mae'].mean().mean())
            bias_site = float(grp.groupby('site')['bias'].mean().mean())
            comp = grp[grp['complete_truth']]
            real_sum_rows.append({
                'scenario': scen, 'model': mod,
                'n_sites': int(grp['site'].nunique()), 'n_gaps': int(len(grp)),
                'n_points': int(grp['n_points'].sum()),
                'nmae_equal_site': eq_site, 'nmae_equal_gap': eq_gap, 'nmae_equal_point': eq_point,
                'mae_equal_site': mae_site, 'bias_equal_site': bias_site,
                'n_complete_gaps': int(len(comp)),
                'complete_int_abs_err_g_m2': float(comp['complete_int_abs_err'].mean()) if not comp.empty else np.nan,
                'complete_int_bias_g_m2': float(comp['complete_int_err'].mean()) if not comp.empty else np.nan,
            })
    real_sum = pd.DataFrame(real_sum_rows)
    atomic_frame(real_sum, out_dir / 'e06_realistic_outages.csv')
    return inf_sum, real_sum


# =============================================================================
# E07: Master Paired Contrasts (10k Bootstrap) & Leave-One-Site-Out Sensitivity
# =============================================================================

def run_e07_master_statistics(run_dirs, out_dir, reference_model='bert_pretrained', n_bootstrap=10000):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = [Path(d) for d in run_dirs if (Path(d) / 'metrics_by_site.csv').exists()]
    if not run_dirs:
        return pd.DataFrame(), pd.DataFrame()

    primary = run_dirs[0]
    c = _load_run_manifest(primary)
    feature = c['features'][0]
    clusters, _ = spatial_clusters(primary, c)

    frames = []
    seen_models = set()
    for rdir in run_dirs:
        ms = pd.read_csv(rdir / 'metrics_by_site.csv')
        ms = ms[ms['feature'] == feature].copy()
        new_models = [m for m in ms['model'].unique() if m not in seen_models]
        if new_models:
            frames.append(ms[ms['model'].isin(new_models)])
            seen_models.update(new_models)
    all_ms = pd.concat(frames, ignore_index=True)

    ref_s = all_ms[all_ms['model'] == reference_model].set_index('site')['nmae']
    if ref_s.empty:
        return pd.DataFrame(), pd.DataFrame()

    master_rows, loo_rows = [], []
    comparators = sorted(m for m in all_ms['model'].unique() if m != reference_model)
    for comp in comparators:
        oth_s = all_ms[all_ms['model'] == comp].set_index('site')['nmae']
        common = ref_s.index.intersection(oth_s.index)
        if len(common) < 2:
            continue
        delta = (ref_s.loc[common] - oth_s.loc[common])
        vals = delta.to_numpy(dtype=float)
        rng = np.random.default_rng(seed_for('e07', feature, reference_model, comp))
        boot_site = np.array([rng.choice(vals, len(vals), replace=True).mean() for _ in range(n_bootstrap)])
        p_site = float(wilcoxon(vals, alternative='two-sided', zero_method='wilcox').pvalue) if np.any(vals != 0) else 1.0

        grouped = {}
        for s, v in delta.items():
            grouped.setdefault(clusters.get(s, s), []).append(float(v))
        blocks = [np.asarray(v) for v in grouped.values()]
        c_means = np.array([v.mean() for v in blocks])
        boot_cl = np.array([np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]).mean()
                            for _ in range(n_bootstrap)])
        p_cl = float(wilcoxon(c_means, alternative='two-sided', zero_method='wilcox').pvalue) if len(blocks) > 1 and np.any(c_means != 0) else 1.0

        master_rows.append({
            'feature': feature, 'reference': reference_model, 'comparator': comp,
            'n_sites': int(len(common)), 'n_clusters': int(len(blocks)),
            'n_wins': int((vals < 0).sum()), 'n_ties': int((vals == 0).sum()), 'n_losses': int((vals > 0).sum()),
            'ref_mean_nmae': float(ref_s.loc[common].mean()),
            'comp_mean_nmae': float(oth_s.loc[common].mean()),
            'delta_mean': float(vals.mean()), 'delta_median': float(np.median(vals)),
            'site_ci_low': float(np.quantile(boot_site, 0.025)),
            'site_ci_high': float(np.quantile(boot_site, 0.975)),
            'p_site': p_site,
            'cluster_ci_low': float(np.quantile(boot_cl, 0.025)),
            'cluster_ci_high': float(np.quantile(boot_cl, 0.975)),
            'p_cluster': p_cl,
        })

        # Leave-one-site-out sensitivity
        for drop_site in common:
            sub_d = delta.drop(drop_site).to_numpy(dtype=float)
            p_loo = float(wilcoxon(sub_d, alternative='two-sided', zero_method='wilcox').pvalue) if len(sub_d) >= 2 and np.any(sub_d != 0) else 1.0
            loo_rows.append({
                'feature': feature, 'reference': reference_model, 'comparator': comp,
                'dropped_site': drop_site, 'n_sites': int(len(sub_d)),
                'n_wins': int((sub_d < 0).sum()),
                'delta_mean': float(sub_d.mean()), 'delta_median': float(np.median(sub_d)),
                'p_site': p_loo,
            })

    master_df = pd.DataFrame(master_rows)
    if not master_df.empty:
        master_df['p_site_holm'] = holm(master_df['p_site'], len(master_df))
        master_df['p_cluster_holm'] = holm(master_df['p_cluster'], len(master_df))
    loo_df = pd.DataFrame(loo_rows)
    atomic_frame(master_df, out_dir / 'e07_paired_master.csv')
    atomic_frame(loo_df, out_dir / 'e07_leave_one_site_out.csv')
    return master_df, loo_df


def run_all_diagnostics(baseline_run, extra_runs, out_dir, feature_map=None,
                        target_root='data', device='cuda', skip=()):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_runs = [Path(baseline_run)] + [Path(r) for r in extra_runs if Path(r).exists()]
    summary = {'baseline_run': str(baseline_run), 'extra_runs': [str(r) for r in extra_runs]}

    if 'e00' not in skip:
        print('[AFM Diag] E00: Leakage permutation test & data-budget audit...', flush=True)
        leak_df, budget_df = run_e00_leakage_and_budget(all_runs, out_dir, device='cpu')
        summary['e00_leakage_all_passed'] = bool(leak_df['passed'].all()) if not leak_df.empty else None
        summary['e00_budget_rows'] = int(len(budget_df))
    if 'e02' not in skip:
        print('[AFM Diag] E02: Land-atmosphere TA x WTD response, P90 peaks, center-third errors...', flush=True)
        tw_sum, pk_df, ct_df = run_e02_biophysical_diagnostics(all_runs, out_dir, feature_map_path=feature_map, target_root=target_root)
        summary['e02_ta_wtd_models'] = int(len(tw_sum))
    if 'e03' not in skip:
        print('[AFM Diag] E03: 2x2 scale decomposition (A/B/C/D/E)...', flush=True)
        _, s_df = run_e03_scale_decomposition(baseline_run, out_dir, device=device)
        summary['e03_rows'] = int(len(s_df))
    if 'e04' not in skip:
        print('[AFM Diag] E04: In-season full-day meteorological permutation...', flush=True)
        p_df = run_e04_met_permutation(baseline_run, out_dir, device=device)
        summary['e04_rows'] = int(len(p_df))
    if 'e05' not in skip:
        print('[AFM Diag] E05: Contiguous 7/30/90/180-day new-site verification...', flush=True)
        _, n_df = run_e05_contiguous_new_site(baseline_run, out_dir, device=device)
        summary['e05_rows'] = int(len(n_df))
    if 'e06' not in skip:
        print('[AFM Diag] E06: 12h/18h inflection localization & realistic empirical outages...', flush=True)
        inf_df, real_df = run_e06_inflection_and_realistic(baseline_run, extra_runs, out_dir, device=device)
        summary['e06_inflection_rows'] = int(len(inf_df))
        summary['e06_realistic_rows'] = int(len(real_df))
    if 'e07' not in skip:
        print('[AFM Diag] E07: 10,000-rep master paired contrasts & leave-one-site-out...', flush=True)
        m_df, l_df = run_e07_master_statistics(all_runs, out_dir)
        summary['e07_contrasts'] = int(len(m_df))

    atomic_json(out_dir / 'afm_diagnostics_summary.json', summary)
    print(f'[AFM Diag] Complete -> {out_dir}', flush=True)
    return summary
