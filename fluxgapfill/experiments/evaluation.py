"""Independent calibration, observed-support scoring and paired site inference."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .io import atomic_frame, atomic_json, seed_for

KEY = ['site', 'feature', 'seed', 'model', 'scenario', 'gap_steps']
FACTOR = 1800 * 16.04e-9  # nmol CH4 m-2 s-1 -> g CH4 m-2 per half-hour


def block_quantile(values, coverage):
    values = np.sort(np.asarray(values, float))
    values = values[np.isfinite(values)]
    rank = int(np.ceil((len(values)+1)*coverage))
    return float(values[rank-1]) if 0 < rank <= len(values) else None


def scene_metrics(predictions):
    rows = []
    for key, frame in predictions.groupby(KEY+['split', 'scene_id'], dropna=False, observed=True):
        good = np.isfinite(frame.truth)
        scored = frame[good]
        valid = len(scored) > 0 and np.isfinite(scored.prediction).all()
        complete = bool(good.all())
        row = dict(zip(KEY+['split', 'scene_id'], key))
        row.update(n_truth=int(good.sum()), n_predictions=int(np.isfinite(scored.prediction).sum()),
                   truth_fraction=float(good.mean()),
                   complete_truth=complete, valid=bool(valid), y_std=float(frame.y_std.iloc[0]))
        for col in ['anchor_sides', 'left_anchor_steps', 'right_anchor_steps']:
            if col in frame.columns:
                val = frame[col].iloc[0]
                row[col] = float(val) if pd.notna(val) else np.nan
        row.update({k: np.nan for k in ['mae', 'mse', 'bias', 'nmae', 'max_abs_error',
                                        'observed_support_integrated_error', 'complete_integrated_error']})
        if valid:
            error = scored.prediction.to_numpy()-scored.truth.to_numpy()
            row.update(mae=float(np.abs(error).mean()), mse=float(np.square(error).mean()),
                       bias=float(error.mean()), nmae=float(np.abs(error).mean()/row['y_std']),
                       max_abs_error=float(np.abs(error).max()),
                       observed_support_integrated_error=float(error.sum()*FACTOR),
                       complete_integrated_error=float(error.sum()*FACTOR) if complete else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def calibrate(predictions, c, root):
    cal = predictions[predictions.split == 'calibration']
    if cal.empty:
        raise ValueError('No calibration predictions; test data cannot be used to calibrate')
    scenes = scene_metrics(cal)
    rows = []
    for key, frame in scenes.groupby(KEY, observed=True):
        usable = frame[frame.valid]
        # Maximum residual per non-overlapping gap; intervals target observed-block coverage.
        maximum = usable.max_abs_error.to_numpy() if not usable.empty else []
        integrals = usable.complete_integrated_error.dropna().abs().to_numpy() if not usable.empty else []
        for coverage in c['evaluation']['coverages']:
            row = dict(zip(KEY, key))
            row.update(coverage=coverage, n_calibration_blocks=len(maximum),
                       n_complete_calibration_blocks=len(integrals),
                       half_width=block_quantile(maximum, coverage),
                       integral_half_width=block_quantile(integrals, coverage),
                       low_support=len(maximum) < c['evaluation']['min_calibration_blocks'],
                       method='gap_max_absolute_residual', exchangeability_guaranteed=False)
            rows.append(row)
    frame = pd.DataFrame(rows)
    atomic_frame(frame, Path(root)/'calibration.csv')
    atomic_json(Path(root)/'calibration_provenance.json', {
        'split': 'calibration', 'test_rows_used': 0,
        'method': 'ceil((n_blocks+1)*coverage) order statistic of gap maximum absolute residual',
        'unsupported_rank': 'missing interval; never silently cap at the largest residual',
        'dependence_caveat': 'Time dependence, overlapping context windows and distribution shift preclude an automatic coverage guarantee.',
        'integrals': 'Calibrated independently on complete-truth gaps; never sum point interval widths.'})
    return frame


def evaluate(predictions, calibration, c, root):
    root = Path(root)
    test = predictions[predictions.split == 'test']
    if test.empty:
        raise ValueError('No test predictions')
    scenes = scene_metrics(test)
    atomic_frame(scenes, root/'metrics_by_scene.csv')
    rows = []
    pooled = {key: frame for key, frame in test.groupby(KEY, observed=True)}
    for key, frame in scenes.groupby(KEY, observed=True):
        valid = frame[frame.valid]
        row = dict(zip(KEY, key))
        row.update(n_gaps=len(frame), n_valid_gaps=len(valid), n_truth=int(frame.n_truth.sum()),
                   primary_eligible=len(valid) == len(frame) and len(valid) >= c['scenes']['min_summary_gaps'])
        row.update({k: np.nan for k in ['mae', 'nmae', 'bias', 'rmse', 'r2_pooled', 'pearson_r_pooled']})
        if len(valid):
            for field in ['mae', 'nmae', 'bias']:
                row[field] = float(valid[field].mean())
            row['rmse'] = float(np.sqrt(valid.mse.mean()))
            points = pooled[key]
            points = points[points.scene_id.isin(valid.scene_id) & np.isfinite(points.truth)]
            truth_values, pred_values = points.truth.to_numpy(), points.prediction.to_numpy()
            variance = np.square(truth_values-truth_values.mean()).sum()
            row['r2_pooled'] = float(1-np.square(pred_values-truth_values).sum()/variance) if variance > 0 else np.nan
            row['pearson_r_pooled'] = float(np.corrcoef(truth_values, pred_values)[0, 1]) if np.std(truth_values) > 0 and np.std(pred_values) > 0 else np.nan
        rows.append(row)
    metrics = pd.DataFrame(rows)
    atomic_frame(metrics, root/'metrics_by_gap.csv')
    # Seed is a repetition, not a new site. Retain it in the detailed table.
    accepted = metrics[(metrics.scenario == 'fixed') & metrics.primary_eligible]
    summary = accepted.groupby(['site', 'feature', 'seed', 'model'], observed=True)[['mae', 'nmae', 'rmse', 'bias', 'r2_pooled']].mean().reset_index()
    atomic_frame(summary, root/'metrics_by_site_seed.csv')
    if not summary.empty:
        atomic_frame(summary.groupby(['site', 'feature', 'model'], observed=True)[['mae', 'nmae', 'rmse', 'bias', 'r2_pooled']].mean().reset_index(), root/'metrics_by_site.csv')
    intervals = scenes.merge(calibration, on=KEY, how='left', validate='many_to_many')
    interval_rows = []
    errors_by_scene = {(scene, feature, model): (frame.prediction-frame.truth).abs().dropna().to_numpy()
                       for (scene, feature, model), frame in test.groupby(['scene_id', 'feature', 'model'], observed=True)}
    for _, row in intervals.iterrows():
        if not row.valid:
            continue
        entry = {k: row[k] for k in KEY+['scene_id', 'coverage']}
        width = row.half_width
        entry.update(interval_available=bool(pd.notna(width)), low_calibration_support=row.get('low_support', True),
                     block_covered=bool(row.max_abs_error <= width) if pd.notna(width) else np.nan,
                     width=2*width if pd.notna(width) else np.nan,
                     integral_interval_available=bool(row.complete_truth and pd.notna(row.integral_half_width)),
                     integral_covered=bool(abs(row.complete_integrated_error) <= row.integral_half_width)
                     if row.complete_truth and pd.notna(row.integral_half_width) else np.nan)
        # Score point coverage/interval score separately from simultaneous block coverage.
        if pd.notna(width):
            errors = errors_by_scene[(row.scene_id, row.feature, row.model)]
            entry['point_coverage'] = float((errors <= width).mean())
            entry['interval_score'] = float(2*width+2/(1-row.coverage)*np.maximum(errors-width, 0).mean())
        interval_rows.append(entry)
    interval_frame = pd.DataFrame(interval_rows)
    atomic_frame(interval_frame, root/'intervals_by_scene.csv')
    atomic_frame(scenes[KEY+['scene_id', 'n_truth', 'complete_truth', 'valid',
                            'observed_support_integrated_error', 'complete_integrated_error']], root/'integrated_errors.csv')
    return metrics, interval_frame


def holm(pvalues, family_size=None):
    """Missing planned tests still count, as p=1, in the declared family."""
    pvalues = np.asarray(pvalues, float)
    size = max(len(pvalues), family_size or len(pvalues))
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    last = 0.
    for rank, index in enumerate(order):
        last = max(last, min(1., (size-rank)*pvalues[index]))
        adjusted[index] = last
    return adjusted


def paired_statistics(metrics, c, root):
    root = Path(root)
    clusters, coordinates_complete = spatial_clusters(root, c)
    valid = metrics[(metrics.scenario == 'fixed') & metrics.primary_eligible]
    # Require every configured repetition for a site/gap/model cell.
    avg = valid.groupby(['site', 'feature', 'model', 'gap_steps']).agg(
        nmae=('nmae', 'mean'), seeds=('seed', 'nunique')).reset_index()
    avg = avg[avg.seeds == len(c['seeds'])]
    rows, differences = [], []
    for feature in c['features']:
        for family, reference, comparators, gaps in [
                ('F1', 'bert_pretrained', ['bert_scratch', 'bert_scratch_long', 'bert_joint'], [None]),
                ('F2', 'bert_pretrained', ['linear'], [144, 336]),
                ('F3_secondary', 'bert_pretrained', ['saits', 'xgb_anchor', 'mds'], [None]),
                ('F4_gpt_secondary', 'gpt_pretrained', ['gpt_scratch'], [None]),
                ('F5_zeroshot', 'bert_zeroshot', ['bert_scratch', 'bert_pretrained', 'bert_zeroshot_cal', 'linear', 'xgb', 'xgb_anchor'], [None]),
                ('F6_scratch', 'bert_scratch', ['linear', 'xgb', 'xgb_anchor', 'saits'], [None]),
                ('F7_long_gap', 'bert_pretrained', ['bert_scratch', 'linear', 'xgb_anchor'], [672]),
                ('F8_pretrained_vs_baselines', 'bert_pretrained', ['linear', 'xgb', 'rf', 'rf_anchor', 'mlp', 'xgb_anchor_pooled', 'rf_anchor_pooled', 'bilstm_pretrained'], [None]),
                ('F9_bilstm', 'bilstm_pretrained', ['bilstm_scratch', 'bilstm_zeroshot_cal'], [None])]:
            for comparator in comparators:
                for gap in gaps:
                    base = avg[(avg.feature == feature) & (avg.model == reference)]
                    other = avg[(avg.feature == feature) & (avg.model == comparator)]
                    if gap:
                        base, other = base[base.gap_steps == gap], other[other.gap_steps == gap]
                    paired = base.merge(other, on=['site', 'feature', 'gap_steps'], suffixes=('_pre', '_other'))
                    if paired.empty:
                        continue
                    paired['delta'] = paired.nmae_pre-paired.nmae_other
                    sites = paired.groupby('site').delta.mean()
                    # Pair exactly the same supported durations, then weight sites equally.
                    vals = sites.to_numpy()
                    rng = np.random.default_rng(seed_for(feature, family, comparator, gap, 'bootstrap'))
                    means = np.array([rng.choice(vals, len(vals), replace=True).mean() for _ in range(c['evaluation']['bootstrap'])])
                    p = float(wilcoxon(vals, alternative='two-sided', zero_method='wilcox').pvalue) if len(vals) >= 2 and np.any(vals != 0) else 1.
                    row = {'family': family, 'feature': feature, 'reference': reference, 'comparator': comparator,
                           'gap_steps': gap or 0, 'n_sites': len(vals), 'n_wins': int((vals < 0).sum()),
                           'delta_nmae': float(vals.mean()), 'ci_low': float(np.quantile(means, .025)) if len(vals) > 1 else np.nan,
                           'ci_high': float(np.quantile(means, .975)) if len(vals) > 1 else np.nan,
                           'p_raw': p, 'inference_unit': 'site', 'spatial_independence_assumed': True,
                           'n_units': len(vals), 'coordinates_complete': coordinates_complete}
                    rows.append(row)
                    grouped = {}
                    for site, value in sites.items():
                        grouped.setdefault(clusters.get(site, site), []).append(value)
                    # Cluster bootstrap preserves site weighting in the estimand. The
                    # rank test uses cluster means and is a separate sensitivity estimand.
                    blocks = [np.asarray(v) for v in grouped.values()]
                    cluster_means = np.array([v.mean() for v in blocks])
                    boot = np.array([np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]).mean()
                                     for _ in range(c['evaluation']['bootstrap'])])
                    cp = float(wilcoxon(cluster_means).pvalue) if len(blocks) > 1 and np.any(cluster_means != 0) else 1.
                    rows.append({**row, 'inference_unit': 'spatial_cluster', 'n_units': len(blocks),
                                 'spatial_independence_assumed': False,
                                 'ci_low': float(np.quantile(boot, .025)) if len(blocks) > 1 else np.nan,
                                 'ci_high': float(np.quantile(boot, .975)) if len(blocks) > 1 else np.nan,
                                 'p_raw': cp})
                    for site, delta in sites.items():
                        differences.append({**{k: row[k] for k in ['family', 'feature', 'reference', 'comparator', 'gap_steps']},
                                            'site': site, 'delta_nmae': delta,
                                            'supported_gaps': ','.join(map(str, paired[paired.site == site].gap_steps.tolist()))})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        for unit in ['site', 'spatial_cluster']:
            for family, size in [('F1', 6), ('F2', 4), ('F3_secondary', 6), ('F4_gpt_secondary', 2),
                                 ('F5_zeroshot', 6), ('F6_scratch', 4), ('F7_long_gap', 3),
                                 ('F8_pretrained_vs_baselines', 8), ('F9_bilstm', 2)]:
                mask = (frame.family == family) & (frame.inference_unit == unit)
                frame.loc[mask, 'p_holm'] = holm(frame.loc[mask, 'p_raw'], size)
                frame.loc[mask, 'planned_family_size'] = size
    atomic_frame(frame, root/'paired_contrasts.csv')
    atomic_frame(pd.DataFrame(differences), root/'paired_site_differences.csv')
    return frame


def spatial_clusters(root, c):
    from .data import distance_km
    inventory = pd.read_csv(Path(root)/'inventory.csv')
    targets = inventory[inventory.role == 'target'].set_index('site')
    sites = targets.index.tolist()
    parent = {s: s for s in sites}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    complete = targets[['lat', 'lon']].notna().all(axis=1)
    for i, a in enumerate(sites):
        for b in sites[i+1:]:
            if complete[a] and complete[b]:
                aa, bb = targets.loc[a], targets.loc[b]
                if distance_km({'LAT': aa.lat, 'LON': aa.lon}, {'LAT': bb.lat, 'LON': bb.lon}) < c['evaluation']['spatial_cluster_km']:
                    parent[find(b)] = find(a)
    clusters = {s: find(s) for s in sites}
    atomic_frame(pd.DataFrame([{'site': s, 'spatial_cluster': clusters[s], 'coordinates_available': bool(complete[s]),
                               'threshold_km': c['evaluation']['spatial_cluster_km']} for s in sites]), Path(root)/'spatial_clusters.csv')
    return clusters, bool(complete.all())
