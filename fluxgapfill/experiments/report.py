"""Publication-oriented tables and figures; smoke outputs are visibly labelled."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .io import atomic_frame, atomic_json, read_json
from .runner import root_for


def _read(root, name):
    path = root/name
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def report(c):
    root = root_for(c)
    if not (root/'scored.json').exists():
        raise RuntimeError('Run score before report')
    out = root/'figures'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    suffix = '' if c['publication'] else ' [SMOKE / NOT PUBLICATION RESULTS]'
    generated = []

    def save(fig, name):
        fig.tight_layout()
        for extension in ['png', 'pdf']:
            fig.savefig(out/f'{name}.{extension}', dpi=180, bbox_inches='tight')
        plt.close(fig)
        generated.append(name)

    support = _read(root, 'support.csv')
    sel = support[(support.split == 'test') & (support.scenario == 'fixed')]
    if not sel.empty:
        grid = sel.pivot_table(index='site', columns='gap_steps', values='selected_gaps', aggfunc='mean')
        fig, ax = plt.subplots(figsize=(8, max(3, .35*len(grid))))
        im = ax.imshow(grid, aspect='auto', cmap='Blues', vmin=0)
        ax.set_xticks(range(len(grid.columns)), [f'{g/48:g} d' for g in grid.columns])
        ax.set_yticks(range(len(grid.index)), grid.index)
        for i in range(len(grid)):
            for j in range(len(grid.columns)):
                ax.text(j, i, f'{grid.iloc[i,j]:g}', ha='center', va='center')
        ax.set_title('Test gap support (mean count across seeds)'+suffix)
        fig.colorbar(im, ax=ax, label='Eligible sampled gaps')
        save(fig, 'F01_gap_support')
    metrics = _read(root, 'metrics_by_gap.csv')
    fixed = metrics[metrics.scenario == 'fixed']
    for feature in c['features']:
        frame = fixed[fixed.feature == feature]
        if frame.empty:
            continue
        # All available cells shown descriptively; primary eligibility is supplied in tables.
        bysite = frame.groupby(['site', 'model', 'gap_steps']).nmae.mean().reset_index()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for model, values in bysite.groupby('model'):
            curve = values.groupby('gap_steps').nmae.mean()
            ax.plot(curve.index/48, curve.values, marker='o', label=model)
        ax.set_xscale('log')
        ax.set(xlabel='Gap length (days; logarithmic scale)', ylabel='NMAE (fit standard deviation)',
               title=f'Descriptive gap response: {feature}'+suffix)
        ax.legend(fontsize=8, ncol=2)
        save(fig, f'F02_gap_response_{feature}')
        atomic_frame(bysite, root/f'figure_data_gap_response_{feature}.csv')
    differences = _read(root, 'paired_site_differences.csv')
    if not differences.empty:
        for feature in c['features']:
            frame = differences[(differences.feature == feature)
                                & differences.family.isin(['F1', 'F4_gpt_secondary'])
                                & differences.comparator.isin(['bert_scratch', 'gpt_scratch'])]
            if frame.empty:
                continue
            groups = list(frame.groupby('comparator'))
            fig, axes = plt.subplots(1, len(groups), squeeze=False,
                                     figsize=(7*len(groups), max(3, .35*frame.site.nunique())))
            for ax, (comparator, values) in zip(axes[0], groups):
                values = values.sort_values('delta_nmae')
                ax.barh(values.site, values.delta_nmae, color=np.where(values.delta_nmae < 0, '#287e8d', '#c97650'))
                ax.axvline(0, color='black', lw=.8)
                label = 'FluxGPT' if comparator == 'gpt_scratch' else 'FluxBERT'
                ax.set(xlabel='NMAE(pretrained) - NMAE(scratch)', title=label+' paired site effects'+suffix)
            save(fig, f'F03_pretraining_site_effects_{feature}')
    intervals = _read(root, 'intervals_by_scene.csv')
    if not intervals.empty:
        for feature in c['features']:
            frame = intervals[(intervals.feature == feature) & (intervals.scenario == 'fixed') & intervals.interval_available]
            if frame.empty:
                continue
            curve = frame.groupby(['site', 'model', 'coverage']).block_covered.mean().groupby(['model', 'coverage']).mean()
            fig, ax = plt.subplots(figsize=(6, 4.5))
            for model in curve.index.get_level_values('model').unique():
                values = curve.loc[model]
                ax.plot(values.index, values.values, 'o-', label=model)
            ax.plot([.5, 1], [.5, 1], 'k--', lw=1)
            ax.set(xlabel='Nominal coverage', ylabel='Observed block coverage', ylim=(0, 1.03),
                   title='Calibration assessed on held-out test gaps'+suffix)
            ax.legend(fontsize=8)
            save(fig, f'F04_interval_coverage_{feature}')
    integrated = _read(root, 'integrated_errors.csv')
    if not integrated.empty:
        frame = integrated[integrated.complete_truth & integrated.valid & (integrated.scenario == 'fixed')]
        for feature in c['features']:
            part = frame[frame.feature == feature]
            if part.empty:
                continue
            groups = list(part.groupby('model'))
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.boxplot([v.complete_integrated_error.to_numpy() for _, v in groups], tick_labels=[m for m, _ in groups], showfliers=False)
            ax.axhline(0, color='black', lw=.8)
            ax.tick_params(axis='x', rotation=30)
            ax.set(ylabel='Integrated error (g CH4 m$^{-2}$)', title='Complete-truth gaps only (descriptive)'+suffix)
            save(fig, f'F05_complete_gap_integrals_{feature}')
    curves, audit_rows = [], []
    for folder in ['sources', 'tasks']:
        # Only task IDs in this manifest were created here; curves do not load model artifacts.
        for path in sorted((root/folder).glob('*/learning_curve.csv')):
            frame = pd.read_csv(path)
            frame['task'] = path.parent.name
            frame['role'] = folder
            curves.append(frame)
            val = frame.dropna(subset=['selection_loss'])
            if not val.empty:
                best_row = val.loc[val['selection_loss'].idxmin()]
                last_row = val.iloc[-1]
                summary_path = path.parent/'training_summary.json'
                summary_obj = read_json(summary_path) if summary_path.exists() else {}
                audit_rows.append({
                    'task': path.parent.name, 'role': folder,
                    'final_step': int(frame['step'].iloc[-1]),
                    'max_steps': summary_obj.get('max_steps'),
                    'best_step': int(best_row['step']),
                    'last_validation_step': int(last_row['step']),
                    'best_selection_nmae': float(best_row['selection_loss']),
                    'last_selection_nmae': float(last_row['selection_loss']),
                    'best_at_last_eval': bool(int(best_row['step']) == int(last_row['step'])),
                    'stopped_early': bool(summary_obj.get('stopped_early', False)),
                })
    if audit_rows:
        atomic_frame(pd.DataFrame(audit_rows), root/'convergence_audit.csv')
    if curves:
        frame = pd.concat(curves, ignore_index=True)
        atomic_frame(frame, root/'learning_curves.csv')
        fig, ax = plt.subplots(figsize=(9, 5))
        for task, values in frame.groupby('task'):
            val = values.dropna(subset=['selection_loss'])
            ax.plot(val.step, val.selection_loss, alpha=.7, label=task)
        ax.set(xlabel='Effective optimizer update', ylabel='Selection NMAE', title='Training budget review'+suffix)
        if frame.task.nunique() <= 10:
            ax.legend(fontsize=6)
        save(fig, 'F06_learning_curves')
    counts = {'targets': len(c['data']['target_sites']), 'seeds': len(c['seeds']), 'features': c['features'],
              'models': c['models'], 'publication': c['publication'], 'figures': generated,
              'source_sites': sum(v == 'source' for v in read_json(root/'site_roles.json').values()),
              'primary_eligible_test_cells': int(metrics.primary_eligible.sum()),
              'test_cells': len(metrics),
              'transformer_curves': len(audit_rows),
              'curves_best_at_last_eval': sum(r['best_at_last_eval'] for r in audit_rows),
              'curves_stopped_early': sum(r['stopped_early'] for r in audit_rows)}
    atomic_json(root/'report_summary.json', counts)
    notes = [f"Run: {c['run_id']}", f"Publication flag: {c['publication']}",
             f"Models: {', '.join(c['models'])}", f"Sources after audit: {counts['source_sites']}",
             f"Primary-eligible cells: {counts['primary_eligible_test_cells']}/{counts['test_cells']}",
             f"Convergence audit: {counts['curves_best_at_last_eval']}/{counts['transformer_curves']} curves hit best validation at last eval ({counts['curves_stopped_early']} stopped early).",
             'Sequence models reuse fluxgapfill.models.transformer.FluxBERT / FluxGPT and _SeqEncoderModule.',
             'Negative paired delta favors the reference pretrained model named in each contrast. Seeds are averaged within site.',
             'Fixed-gap conditions are independent scenarios; realistic masks hide all sampled gaps jointly.',
             'Missing predictions and insufficient gap counts are excluded explicitly, not filled with favorable scores.',
             'Site inference and 50-km connected-component cluster sensitivity are reported separately. Inspect missing coordinates and cluster definitions.',
             'Holm families retain planned sizes (F1=6, F2=4, F3=6, F4=2, F5_zeroshot=6, F6_scratch=4, F7_long_gap=3, F8=2) even if some comparators are absent.',
             'FluxGPT uses the original causal attention; no recursive feedback of predictions is added.',
             'Intervals use calibration gaps only. Temporal dependence and distribution shift remain limitations.',
             'MDS, if included, is REddyProc under the visible-window restriction, not full-record operational MDS.',
             'SAITS, if included, uses official native masking and its own validation objective; compute is not matched.',
             'Integrated accuracy is assessed only on complete-truth gaps; no annual true-budget accuracy is claimed.']
    (root/'REPORT.txt').write_text('\n'.join(notes)+'\n', encoding='utf-8')
    print(f'Report: {root / "REPORT.txt"}; {len(generated)} figure pairs', flush=True)
