"""Manifest-owned experiment execution; no discovery of legacy model artifacts."""
import copy
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from .config import is_causal_model, needs_source
from .data import load_site, prepare_inventory
from .io import atomic_frame, atomic_json, code_hash, digest, environment, file_hash, read_json
from .scenes import build_input, make_scenes, truth


def root_for(c):
    return Path(c['data']['output_root'])/c['run_id']


def check_manifest(c, prepared=True):
    root = root_for(c)
    path = root/'manifest.json'
    if not path.exists():
        raise RuntimeError('Run prepare first')
    manifest = read_json(path)
    if manifest['config_sha256'] != digest(c) or manifest['code_sha256'] != code_hash():
        raise RuntimeError('Configuration or code changed. Use a new run_id; existing runs are immutable.')
    if prepared and not manifest['prepared']:
        raise RuntimeError('Preparation was interrupted; rerun prepare')
    if prepared:
        for name, expected in read_json(root/'input_hashes.json').items():
            if not Path(name).exists() or file_hash(name) != expected:
                raise RuntimeError(f'Input data changed or disappeared: {name}')
        for name, expected in manifest['prepared_artifacts'].items():
            if not (root/name).exists() or file_hash(root/name) != expected:
                raise RuntimeError(f'Prepared artifact changed: {name}')
    return manifest


def prepare(c):
    root = root_for(c)
    root.mkdir(parents=True, exist_ok=True)
    if (root/'manifest.json').exists():
        manifest = check_manifest(c, prepared=False)
        if manifest['prepared']:
            check_manifest(c)
            print(f'Prepared run already verified: {root}', flush=True)
            return
    else:
        manifest = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                    'config': c, 'config_sha256': digest(c), 'code_sha256': code_hash(),
                    'prepared': False, 'environment': environment()}
        atomic_json(root/'manifest.json', manifest)
    print('Auditing target/source data and temporal splits...', flush=True)
    roles = prepare_inventory(c, root)
    scenes, supports = [], []
    mask_config = copy.deepcopy(c)
    mask_config['training']['fit_fraction'] = 1.  # identical evaluation masks across label budgets
    for site, role in roles.items():
        for seed in c['seeds']:
            data = load_site(root, site, c['features'][0], mask_config, seed)
            records, rows = make_scenes(data, seed, c, splits=('selection',) if role == 'source' else ('selection', 'calibration', 'test'))
            scenes.extend(records)
            supports.extend(rows)
        print(f'  {role}: {site}', flush=True)
    atomic_json(root/'scenes.json', scenes)
    atomic_frame(pd.DataFrame(supports), root/'support.csv')
    support_frame = pd.DataFrame(supports)
    counts = support_frame[support_frame.scenario == 'fixed'].groupby(['site', 'seed', 'split']).selected_gaps.sum().reset_index()
    atomic_frame(counts[counts.selected_gaps == 0], root/'unsupported_splits.csv')
    prepared = [root/'inventory.csv', root/'splits.csv', root/'site_roles.json',
                root/'input_hashes.json', root/'scenes.json', root/'support.csv', root/'metadata_warnings.csv',
                root/'unsupported_splits.csv', root/'feature_availability.csv'] + [root/'sites'/f'{s}.parquet' for s in roles]
    manifest.update(prepared=True, prepared_artifacts={str(p.relative_to(root)): file_hash(p) for p in prepared})
    atomic_json(root/'manifest.json', manifest)
    print(f'Prepared {sum(v == "target" for v in roles.values())} targets, '
          f'{sum(v == "source" for v in roles.values())} sources, {len(scenes)} scenes: {root}', flush=True)


def freeze(c):
    root = root_for(c)
    manifest = check_manifest(c)
    evidence = {'config_sha256': digest(c), 'code_sha256': manifest['code_sha256'],
                'scene_sha256': file_hash(root/'scenes.json'), 'frozen_utc': datetime.now(timezone.utc).isoformat(),
                'budgets': c['training'], 'publication': c['publication'],
                'note': 'Freezes this protocol; does not certify convergence or scientific validity.'}
    if (root/'frozen.json').exists():
        return
    # Budget selection must happen in a separate pilot run, before any main test access.
    if c['publication'] and list((root/'tasks').glob('*/predictions.parquet')):
        raise RuntimeError('Cannot freeze a publication protocol after test predictions exist')
    atomic_json(root/'frozen.json', evidence)
    print('Protocol frozen. Pilot decisions must be documented before interpreting main test results.', flush=True)


def require_frozen(c):
    if c['publication']:
        path = root_for(c)/'frozen.json'
        if (not path.exists() or read_json(path)['config_sha256'] != digest(c)
                or read_json(path)['code_sha256'] != code_hash()
                or read_json(path)['scene_sha256'] != file_hash(root_for(c)/'scenes.json')):
            raise RuntimeError('Publication runs require prepare then freeze; choose budgets on a separate selection-only pilot.')


def check_runtime(c, optional):
    path = root_for(c)/'training_environment.json'
    current = {**environment(), **optional}
    if path.exists():
        previous = read_json(path)
        for key in ['packages', 'torch_cuda', 'REddyProc']:
            if previous.get(key) != current.get(key):
                raise RuntimeError(f'Runtime dependency changed ({key}); restore the locked environment or use a new run ID')
    else:
        atomic_json(path, current)


def task_id(site, feature, seed, model):
    return f'{site}__{feature}__{seed}__{model}'


def task_grid(c):
    return [(site, feature, seed, model) for feature in c['features'] for seed in c['seeds']
            for site in c['data']['target_sites'] for model in c['models']]


def completed(directory, name='trained.json'):
    path = directory/name
    if not path.exists():
        return False
    for relative, expected in read_json(path)['artifacts'].items():
        artifact = directory/relative
        if not artifact.exists() or file_hash(artifact) != expected:
            raise RuntimeError(f'Completed artifact modified or missing: {artifact}')
    return True


def mark_complete(directory, files, name='trained.json', extra=None):
    obj = {'artifacts': {str(p.relative_to(directory)): file_hash(p) for p in files}}
    if extra:
        obj.update(extra)
    atomic_json(directory/name, obj)


def source_directory(root, feature, seed, causal):
    return root/'sources'/f'{feature}__{seed}__{"causal" if causal else "bidirectional"}'


def train(c):
    from .baselines import preflight_optional, train_saits, train_tree
    from .network import train_encoder
    root = root_for(c)
    check_manifest(c)
    require_frozen(c)
    optional = preflight_optional(c)
    check_runtime(c, optional)
    roles = read_json(root/'site_roles.json')
    records = read_json(root/'scenes.json')
    available = {(r['site'], r['seed']) for r in records if r['split'] == 'selection' and r['scenario'] == 'fixed'}
    missing = [(site, seed) for site in roles for seed in c['seeds'] if (site, seed) not in available]
    if missing:
        raise ValueError(f'No selection support; review unsupported_splits.csv before training: {missing}')
    for feature in c['features']:
        for seed in c['seeds']:
            seed_records = [r for r in records if r['seed'] == seed]
            source_config = copy.deepcopy(c)
            source_config['training']['fit_fraction'] = 1.  # target-label efficiency does not reduce source data
            sources = [load_site(root, site, feature, source_config, seed) for site, role in roles.items() if role == 'source']
            for causal in [False, True]:
                model_names = ['gpt_pretrained', 'causal_pretrained'] if causal else ['bert_pretrained']
                if not any(name in c['models'] for name in model_names):
                    continue
                directory = source_directory(root, feature, seed, causal)
                if not completed(directory):
                    print(f'Pretraining {feature}, seed {seed}, causal={causal}', flush=True)
                    train_encoder(sources, seed_records, c, seed, directory, c['training']['source_steps'], causal)
                    atomic_json(directory/'preprocessing.json', {s.site: s.state for s in sources})
                    mark_complete(directory, [directory/n for n in ['best.pt', 'last.pt', 'preprocessing.json', 'learning_curve.csv', 'training_summary.json']])
            for site_name in c['data']['target_sites']:
                site = load_site(root, site_name, feature, c, seed)
                for model in c['models']:
                    directory = root/'tasks'/task_id(site_name, feature, seed, model)
                    if completed(directory):
                        continue
                    directory.mkdir(parents=True, exist_ok=True)
                    print(f'Training {directory.name}', flush=True)
                    atomic_json(directory/'preprocessing.json', site.state)
                    started = time.perf_counter()
                    files = [directory/'preprocessing.json']
                    if model in ['xgb', 'xgb_anchor', 'rf']:
                        train_tree(model, site, seed_records, c, seed, directory)
                        files += [directory/'model.joblib', directory/'search.csv']
                    elif model == 'saits':
                        train_saits(site, seed_records, c, seed, directory)
                        files += [directory/'saits.pt']
                    elif model not in ['linear', 'mds']:
                        causal = is_causal_model(model)
                        initialize = source_directory(root, feature, seed, causal)/'best.pt' if model.endswith('pretrained') else None
                        steps = c['training']['long_steps' if model.endswith('_long') else 'joint_steps' if model == 'bert_joint' else 'target_steps']
                        train_encoder([site], seed_records, c, seed, directory, steps, causal,
                                      initialize=initialize, joint_sources=sources if model == 'bert_joint' else None)
                        files += [directory/'best.pt', directory/'last.pt', directory/'learning_curve.csv']
                    else:
                        atomic_json(directory/'training_summary.json', {'training': 'none', 'model': model,
                            'mds_context': 'visible window only; not full-record operational MDS' if model == 'mds' else None})
                    files += [directory/'training_summary.json']
                    mark_complete(directory, files, extra={'elapsed_seconds': time.perf_counter()-started})


def predict(c, splits=('calibration', 'test')):
    from .baselines import Linear, MdsPredictor, load_saits, preflight_optional
    from .network import load_encoder
    root = root_for(c)
    check_manifest(c)
    require_frozen(c)
    check_runtime(c, preflight_optional(c))
    records = read_json(root/'scenes.json')
    available = {(r['site'], r['seed'], r['split']) for r in records}
    missing = [(site, seed, split) for site in c['data']['target_sites'] for seed in c['seeds']
               for split in splits if (site, seed, split) not in available]
    if missing:
        raise ValueError(f'No held-out support; review unsupported_splits.csv: {missing}')
    for site_name, feature, seed, model in task_grid(c):
        directory = root/'tasks'/task_id(site_name, feature, seed, model)
        if not completed(directory):
            raise RuntimeError(f'Train task first: {directory.name}')
        # Only this explicit grid is read; unrelated or stale model files are ignored.
        if completed(directory, 'predicted.json'):
            continue
        site = load_site(root, site_name, feature, c, seed)
        if model == 'linear':
            predictor = Linear()
        elif model == 'mds':
            predictor = MdsPredictor(c['execution']['rscript'])
        elif model in ['xgb', 'xgb_anchor', 'rf']:
            predictor = joblib.load(directory/'model.joblib')
        elif model == 'saits':
            predictor = load_saits(directory/'saits.pt', site, c)
        else:
            predictor = load_encoder(directory/'best.pt', site, c, is_causal_model(model))
        selected = [r for r in records if r['site'] == site_name and r['seed'] == seed and r['split'] in splits]
        if not selected:
            raise ValueError(f'No held-out scenes for {site_name}/{seed}')
        outputs = []
        size = c['training']['batch_size']
        started = time.perf_counter()
        for start in range(0, len(selected), size):
            subset = selected[start:start+size]
            inputs = [build_input(site, r) for r in subset]
            predictions = predictor.predict(inputs)
            for record, inp, values in zip(subset, inputs, predictions):
                if len(values) != record['gap_steps']:
                    raise ValueError('Predictor returned the wrong number of gap steps')
                target = truth(site, record)
                query_indices = np.flatnonzero(inp.query)
                context = np.flatnonzero(inp.observed)
                anchors = int(bool((context < query_indices[0]).any()))+int(bool((context > query_indices[-1]).any()))
                for j, (value, y) in enumerate(zip(values, target)):
                    outputs.append({'site': site_name, 'feature': feature, 'seed': seed, 'model': model,
                                    'split': record['split'], 'scenario': record['scenario'],
                                    'scene_id': record['scene_id'], 'gap_steps': record['gap_steps'],
                                    'timestamp': site.frame.timestamp.iloc[record['start']+j],
                                    'truth': y, 'prediction': float(value), 'y_std': site.state['y_std'],
                                    'anchor_sides': anchors})
        atomic_frame(pd.DataFrame(outputs), directory/'predictions.parquet')
        mark_complete(directory, [directory/'predictions.parquet'], 'predicted.json',
                      {'elapsed_seconds': time.perf_counter()-started, 'scenes': len(selected)})
        print(f'Predicted {directory.name}: {len(selected)} gaps', flush=True)


def read_predictions(c):
    frames = []
    for site, feature, seed, model in task_grid(c):
        directory = root_for(c)/'tasks'/task_id(site, feature, seed, model)
        if not completed(directory, 'predicted.json'):
            raise RuntimeError(f'Missing predictions: {directory.name}')
        frames.append(pd.read_parquet(directory/'predictions.parquet'))
    frame = pd.concat(frames, ignore_index=True)
    for name in ['site', 'feature', 'model', 'split', 'scenario', 'scene_id']:
        frame[name] = frame[name].astype('category')
    return frame


def score(c):
    from .evaluation import calibrate, evaluate, paired_statistics
    root = root_for(c)
    check_manifest(c)
    require_frozen(c)
    predictions = read_predictions(c)
    calibration = calibrate(predictions, c, root)
    metrics, intervals = evaluate(predictions, calibration, c, root)
    paired_statistics(metrics, c, root)
    atomic_json(root/'scored.json', {'prediction_rows': len(predictions), 'test_metrics_cells': len(metrics),
                                    'publication': c['publication']})


def record_failure(c, command, error):
    root = root_for(c)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'failures.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps({'utc': datetime.now(timezone.utc).isoformat(), 'command': command,
                            'type': type(error).__name__, 'message': str(error),
                            'traceback': traceback.format_exc()}, ensure_ascii=False)+'\n')
