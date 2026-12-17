#!/usr/bin/env python
"""Run zero-retrain AFM biophysical & statistical diagnostics (E00, E02-E07).

Reuses completed run artifacts in data/afm_runs/ without modifying them.
"""
import argparse
from pathlib import Path
from fluxgapfill.experiments.afm_diagnostics import run_all_diagnostics


def _discover_runs(runs_root, prefixes):
    found = []
    root = Path(runs_root)
    if not root.is_dir():
        return found
    for pref in prefixes:
        matches = sorted(
            [p for p in root.iterdir() if p.is_dir() and p.name.startswith(pref) and (p / 'scored.json').exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            found.append(matches[0])
    return found


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Run zero-retrain AFM diagnostics (E00, E02-E07).')
    p.add_argument('--runs-root', default='data/afm_runs', help='Directory containing completed AFM runs')
    p.add_argument('--baseline-run', default=None, help='Explicit path to Exp1+2 baseline run directory')
    p.add_argument('--extra-runs', nargs='*', default=None, help='Additional completed run directories to include')
    p.add_argument('--out-dir', default='data/afm_runs/fluxbert_afm_diagnostics_v1', help='Output directory for diagnostic CSVs')
    p.add_argument('--feature-map', default='configs/afm/feature_map_verified.csv', help='Verified soil/hydrology map for harmonized WTD')
    p.add_argument('--target-root', default='data', help='Root directory containing raw target site CSVs')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda', help='Device for frozen-checkpoint replay')
    p.add_argument('--skip', nargs='*', default=[], help='Optional diagnostic codes to skip (e.g. e05 e06)')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.baseline_run:
        baseline = Path(args.baseline_run)
    else:
        found = _discover_runs(args.runs_root, ['fluxbert_exp1_2_baseline_v1'])
        if not found:
            raise SystemExit(f'No completed fluxbert_exp1_2_baseline_v1 run found under {args.runs_root}')
        baseline = found[0]

    if args.extra_runs is not None:
        extras = [Path(r) for r in args.extra_runs]
    else:
        extras = _discover_runs(args.runs_root, [
            'fluxbert_exp1_saits_baseline_v1',
            'fluxbert_extra_ml_baselines_v1',
            'fluxbert_extra_bilstm_v1',
            'fluxbert_extra_mds_v1',
            'fluxbert_exp1_2_soil_v1',
            'fluxbert_exp3_frac10_baseline_v1',
            'fluxbert_exp3_frac25_baseline_v1',
            'fluxbert_exp3_frac50_baseline_v1',
            'fluxbert_exp4_14d_baseline_v1',
        ])

    print(f'Baseline run : {baseline}', flush=True)
    print(f'Extra runs   : {[p.name for p in extras]}', flush=True)
    print(f'Output dir   : {args.out_dir}', flush=True)
    run_all_diagnostics(
        baseline_run=baseline,
        extra_runs=extras,
        out_dir=args.out_dir,
        feature_map=args.feature_map if Path(args.feature_map).exists() else None,
        target_root=args.target_root,
        device=args.device,
        skip=tuple(args.skip),
    )


if __name__ == '__main__':
    main()
