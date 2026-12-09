"""Paired point comparisons on the original held-out queries, without refitting scales."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .io import atomic_frame, atomic_json, seed_for
from .runner import completed

GAP_LABELS = ['0.5 h', '(0.5, 6] h', '(6, 24] h', '(1, 3] d', '(3, 7] d', '>7 d']


def gap_inventory(data, site):
    raw = pd.read_csv(Path(data)/site/'raw.csv', usecols=['TIMESTAMP_END', 'FCH4'], na_values=-9999)
    test = pd.read_csv(Path(data)/site/'test.csv', usecols=['TIMESTAMP_END'])
    timestamps = pd.to_datetime(raw.TIMESTAMP_END.astype(str), format='%Y%m%d%H%M')
    if not (np.diff(timestamps.to_numpy()) == np.timedelta64(30, 'm')).all():
        raise ValueError(f'{site}: gap-length analysis requires an ordered half-hour grid')
    query = raw.TIMESTAMP_END.isin(test.TIMESTAMP_END).to_numpy()
    missing = raw.FCH4.isna().to_numpy() | query
    edges = np.diff(np.r_[False, missing, False].astype(int))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    rows = []
    for start, stop in zip(starts, stops):
        indices = np.flatnonzero(query[start:stop])+start
        if not len(indices):
            continue
        length = int(stop-start)
        bucket = GAP_LABELS[int(np.searchsorted([1, 12, 48, 144, 336], length, side='left'))]
        for index in indices:
            rows.append({'TIMESTAMP_END': int(raw.TIMESTAMP_END.iloc[index]),
                         'gap_id': f'{site}/{start}', 'gap_steps': length, 'gap_bin': bucket,
                         'censored': start == 0 or stop == len(raw),
                         'complete_truth': bool(raw.FCH4.iloc[start:stop].notna().all())})
    return pd.DataFrame(rows)


def point_metrics(frame):
    y, p = frame.truth.to_numpy(float), frame.prediction.to_numpy(float)
    error = p-y
    sd = float(np.std(y))
    ss = float(np.square(y-y.mean()).sum())
    return {'n_points': len(y), 'n_gaps': frame.gap_id.nunique(),
            'mae': float(np.abs(error).mean()), 'rmse': float(np.sqrt(np.square(error).mean())),
            'bias': float(error.mean()), 'nmae': float(np.abs(error).mean()/sd) if sd else np.nan,
            'r2': float(1-np.square(error).sum()/ss) if ss else np.nan,
            'pr2': float(np.corrcoef(y, p)[0, 1]**2) if sd and np.std(p) else np.nan}


def paired_statistics(metrics, c):
    rows = []
    for feature in c['features']:
        for model in ['bert', 'gpt']:
            for bucket in ['all']+GAP_LABELS:
                group = metrics[(metrics.feature == feature) & (metrics.gap_bin == bucket)]
                group = group[group.n_gaps >= (1 if bucket == 'all' else c['evaluation']['min_gaps'])]
                piv = group.pivot(index='site', columns='model', values='mae')
                names = [model, model+'_pretrained']
                piv = piv.reindex(columns=names).dropna()
                diff = (piv[names[1]]-piv[names[0]]).to_numpy()
                row = {'feature': feature, 'reference': model, 'method': names[1],
                       'gap_bin': bucket, 'n_sites': len(diff), 'mean_mae_difference': np.nan,
                       'ci_low': np.nan, 'ci_high': np.nan, 'p_value': np.nan,
                       'wins': int((diff < 0).sum()), 'planned_family': 2*(len(GAP_LABELS)+1)}
                if len(diff):
                    row['mean_mae_difference'] = float(diff.mean())
                if len(diff) >= 2:
                    rng = np.random.default_rng(seed_for(1000, feature, model, bucket))
                    samples = rng.choice(diff, (c['evaluation']['bootstrap'], len(diff)), replace=True).mean(axis=1)
                    row['ci_low'], row['ci_high'] = np.quantile(samples, [.025, .975])
                    row['p_value'] = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.
                rows.append(row)
    frame = pd.DataFrame(rows)
    frame['p_holm'] = np.nan
    for _, group in frame.groupby('feature'):
        known = group.dropna(subset=['p_value']).sort_values('p_value')
        previous = 0.
        for rank, (index, row) in enumerate(known.iterrows()):
            previous = max(previous, min(1., (row.planned_family-rank)*row.p_value))
            frame.loc[index, 'p_holm'] = previous
    return frame


def report(c, manifest):
    from .legacy_transfer import root_for
    root = root_for(c)
    ensembles = []
    for site in c['data']['target_sites']:
        gaps = gap_inventory(c['data']['target_root'], site)
        for feature in c['features']:
            for model in c['models']+['bert_pretrained', 'gpt_pretrained']:
                folds = []
                for fold in manifest['folds'][site]:
                    directory = root/'predictions'/f'{site}__{feature}__{model}__fold{fold}'
                    if not completed(directory, 'predicted.json'):
                        raise RuntimeError(f'Unfinished prediction task: {directory}')
                    f = pd.read_parquet(directory/'predictions.parquet')
                    if folds and not f[['TIMESTAMP_END', 'truth']].equals(folds[0][['TIMESTAMP_END', 'truth']]):
                        raise ValueError(f'Unpaired fold queries: {directory}')
                    folds.append(f)
                ensemble = folds[0][['TIMESTAMP_END', 'truth']].copy()
                ensemble['prediction'] = np.stack([f.prediction for f in folds]).mean(axis=0)
                ensemble = ensemble.merge(gaps, on='TIMESTAMP_END', how='left', validate='one_to_one')
                if ensemble.gap_id.isna().any():
                    raise ValueError(f'Queries absent from gap inventory: {site}')
                ensemble['site'], ensemble['feature'], ensemble['model'] = site, feature, model
                ensemble['n_models'] = len(folds)
                ensembles.append(ensemble)
    points = pd.concat(ensembles, ignore_index=True)
    atomic_frame(points, root/'ensemble_predictions.parquet')
    rows, gap_rows = [], []
    for (site, feature, model), group in points.groupby(['site', 'feature', 'model'], observed=True):
        shared = {'site': site, 'feature': feature, 'model': model}
        rows.append({**shared, 'gap_bin': 'all', **point_metrics(group)})
        # Boundary-censored lengths cannot support a definite length comparison.
        for bucket, frame in group[~group.censored].groupby('gap_bin', observed=True):
            rows.append({**shared, 'gap_bin': bucket, **point_metrics(frame)})
        for gap_id, frame in group.groupby('gap_id', observed=True):
            error = frame.prediction.to_numpy()-frame.truth.to_numpy()
            complete = bool(frame.complete_truth.all() and len(frame) == frame.gap_steps.iloc[0])
            gap_rows.append({**shared, 'gap_id': gap_id, 'gap_steps': int(frame.gap_steps.iloc[0]),
                'gap_bin': frame.gap_bin.iloc[0], 'n_truth': len(frame), 'complete_truth': complete,
                'mae': float(np.abs(error).mean()),
                'observed_support_error_gC': float(error.sum()*1800*12.0107e-9),
                'complete_gap_error_gC': float(error.sum()*1800*12.0107e-9) if complete else np.nan})
    metrics = pd.DataFrame(rows)
    atomic_frame(metrics, root/'metrics_by_site_gap.csv')
    atomic_frame(pd.DataFrame(gap_rows), root/'metrics_by_gap.csv')
    atomic_frame(paired_statistics(metrics, c), root/'paired_comparisons.csv')
    support = points.drop_duplicates(['site', 'TIMESTAMP_END']).groupby(['site', 'gap_bin']).agg(
        n_points=('truth', 'size'), n_gaps=('gap_id', 'nunique')).reset_index()
    atomic_frame(support, root/'gap_support.csv')
    figures(metrics, support, c, root)
    decisions = list(manifest.get('baseline_plan', {}).values())
    baseline_counts = {status: sum(row['status'] == status for row in decisions)
                       for status in ['reuse', 'train_missing', 'retrain_incompatible']}
    atomic_json(root/'completed.json', {'protocol': c['protocol'], 'publication': c['publication'],
        'sites': c['data']['target_sites'], 'folds': manifest['folds'], 'ensemble_rows': len(points),
        'site_model_metrics': int((metrics.gap_bin == 'all').sum()),
        'original_files_written': 0, 'baseline_status_counts': baseline_counts,
        'calibration': 'not performed; point comparison only',
        'gap_definition': 'unavailable runs in raw grid after hiding all original test queries; includes natural missingness',
        'limitations': ['site-ID exclusion, not geographic independence',
                        'extra source training compute is not matched to reused baselines',
                        'original query/saved-anchor windows, not fixed-duration AFM scenes',
                        'within-cohort transfer; source pools overlap between held-out targets',
                        'old baseline random training seeds may be unrecorded; folds are ensemble members, not independent sites']})
    (root/'REPORT.txt').write_text(
        f'Protocol: {c["protocol"]}\nSmoke: {not c["publication"]}\n'
        'Original split files/predictor definitions are reused. Compatible baseline weights are reused; '
        'missing/incompatible baselines are fitted in the new run directory.\n'
        f'Baseline status counts: {baseline_counts}\n'
        'Rebuilt classical baselines use the current implementation/search space; inspect their provenance.json.\n'
        'Each target is excluded from its source pool. Source labels come from corresponding train folds only.\n'
        'Baseline ensemble membership comes from args.json; extra pickle files are ignored.\n'
        'MAE differences are pretrained minus original; negative favors pretraining.\n'
        'NMAE uses evaluated truth standard deviation, as in the original metrics module.\n'
        'Gap bins describe test-plus-natural unavailable runs, not new fixed-length masking experiments.\n'
        'Point comparisons only: old test-fitted scale.json is not reused for independent coverage claims.\n'
        'Added compute, overlapping source pools and neighboring sites limit causal/generalization claims.\n'
        'Fold predictions are averaged before site inference; folds are not treated as independent sites.\n', encoding='utf-8')


def figures(metrics, support, c, root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = root/'figures'
    out.mkdir(exist_ok=True)

    def save(fig, name):
        if not c['publication']:
            fig.suptitle('SMOKE TEST - NOT RESEARCH RESULTS', color='darkred', fontsize=10)
        fig.tight_layout()
        for suffix in ['png', 'pdf']:
            fig.savefig(out/f'{name}.{suffix}', dpi=160, bbox_inches='tight')
        plt.close(fig)

    for feature in c['features']:
        m = metrics[metrics.feature == feature]
        all_metrics = m[m.gap_bin == 'all']
        fig, ax = plt.subplots(figsize=(10, 4))
        all_metrics.groupby('model').mae.mean().sort_values().plot.bar(ax=ax)
        ax.set_ylabel('Mean site MAE (original test queries)')
        save(fig, f'F01_{feature}_overall')
        fig, ax = plt.subplots(figsize=(9, 4))
        for model, group in m[m.gap_bin != 'all'].groupby('model'):
            values = group[group.n_gaps >= c['evaluation']['min_gaps']].groupby('gap_bin').mae.mean().reindex(GAP_LABELS)
            ax.plot(range(len(GAP_LABELS)), values, marker='o', label=model)
        ax.set_xticks(range(len(GAP_LABELS)), GAP_LABELS)
        ax.set_ylabel('Mean site MAE'); ax.legend(fontsize=7)
        save(fig, f'F02_{feature}_gap_length')
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        piv = all_metrics.pivot(index='site', columns='model', values='mae')
        for ax, model in zip(axes, ['bert', 'gpt']):
            delta = piv[model+'_pretrained']-piv[model]
            delta.sort_values().plot.barh(ax=ax)
            ax.axvline(0, color='black', linewidth=.6)
            ax.set_title(model); ax.set_xlabel('Pretrained - original MAE')
        save(fig, f'F03_{feature}_site_transfer')
    fig, ax = plt.subplots(figsize=(9, 5))
    table = support.pivot(index='site', columns='gap_bin', values='n_gaps').reindex(columns=GAP_LABELS).fillna(0)
    im = ax.imshow(table.to_numpy(), aspect='auto')
    ax.set_xticks(range(len(GAP_LABELS)), GAP_LABELS)
    ax.set_yticks(range(len(table)), table.index)
    fig.colorbar(im, ax=ax, label='Gaps with held-out truth')
    save(fig, 'F04_gap_support')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, stage in zip(axes, ['sources', 'adapted']):
        for path in sorted((root/stage).glob('*/learning_curve.csv')):
            curve = pd.read_csv(path)
            ax.plot(curve.epoch, curve.validation_mse, alpha=.3)
        ax.set_title(stage); ax.set_xlabel('Epoch'); ax.set_ylabel('Normalized validation MSE')
    save(fig, 'F05_learning_curves')
