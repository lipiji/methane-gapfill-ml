"""Leave-one-site-out transfer using the original split files and fitted models.

All old files are read-only. Explicit fold lists replace glob-based ensembles.
Both pretraining and adaptation call the original sequence training loop.
"""
import copy
import io
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import TARGETS, merge
from .io import atomic_frame, atomic_json, code_hash, digest, environment, file_hash, read_json, seed_for
from .network import load_torch, save_torch
from .runner import completed, mark_complete


DEFAULTS = {
    'protocol': 'legacy17_loso_v1', 'run_id': 'afm_legacy17_met_v1', 'publication': True,
    'data': {'target_root': 'data', 'output_root': 'data/afm_runs', 'target_sites': TARGETS},
    'features': ['meteorological'], 'models': ['lasso', 'ann', 'rf', 'xgb', 'bert', 'gpt'],
    'training': {'source_epochs': 30, 'source_windows_per_epoch': 8192,
                 'source_validation_per_site': 256, 'source_patience': 10,
                 'batch_size': 128, 'seed': 1000,
                 'target_epochs': None, 'target_windows_per_epoch': None},
    'evaluation': {'bootstrap': 2000, 'min_gaps': 5},
    'smoke': {'max_folds': None, 'test_rows': None, 'validation_rows': None},
    'execution': {'device': 'cuda', 'threads': 4},
}
SMOKE = {
    'run_id': 'afm_legacy17_smoke_v1', 'publication': False,
    'data': {'target_sites': ['US-Myb', 'SE-Deg']},
    'models': ['bert', 'gpt'],
    'training': {'source_epochs': 1, 'source_windows_per_epoch': 16,
                 'source_validation_per_site': 16, 'batch_size': 8,
                 'target_epochs': 1, 'target_windows_per_epoch': 16},
    'evaluation': {'bootstrap': 200, 'min_gaps': 1},
    'smoke': {'max_folds': 1, 'test_rows': 64, 'validation_rows': 16},
    'execution': {'device': 'cpu', 'threads': 2},
}


def configuration(path, overrides=None, smoke=False, base_dir=None):
    c = merge(DEFAULTS, read_json(path)) if path else copy.deepcopy(DEFAULTS)
    if smoke:
        c = merge(c, SMOKE)
    if overrides:
        c = merge(c, overrides)
    base = Path(base_dir or Path.cwd())
    for key in ['target_root', 'output_root']:
        c['data'][key] = str((base / Path(os.path.expandvars(c['data'][key])).expanduser()).resolve())
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', c['run_id']):
        raise ValueError('run_id must be a simple directory name')
    if c['protocol'] != DEFAULTS['protocol']:
        raise ValueError('Unknown legacy transfer protocol')
    for key, values in [('target_sites', c['data']['target_sites']),
                        ('models', c['models']), ('features', c['features'])]:
        if not values or len(values) != len(set(values)):
            raise ValueError(f'{key} must be nonempty and unique')
    if len(c['data']['target_sites']) < 2:
        raise ValueError('Leave-one-site-out pretraining requires at least two sites')
    if set(c['models']) - set(DEFAULTS['models']) or not {'bert', 'gpt'} <= set(c['models']):
        raise ValueError('Select original model names and include both bert and gpt')
    if set(c['features']) - {'meteorological', 'temporal', 'knox'}:
        raise ValueError('Transfer supports meteorological/temporal/knox with matching input columns; all is site-specific')
    for k in ['source_epochs', 'source_windows_per_epoch', 'source_validation_per_site', 'source_patience', 'batch_size']:
        if not isinstance(c['training'][k], int) or c['training'][k] < 1:
            raise ValueError(f'training.{k} must be a positive integer')
    for section, keys in [('training', ['target_epochs', 'target_windows_per_epoch']),
                          ('smoke', ['max_folds', 'test_rows', 'validation_rows'])]:
        if any(c[section][k] is not None and (not isinstance(c[section][k], int) or c[section][k] < 1) for k in keys):
            raise ValueError(f'Invalid limits in {section}')
    if c['publication'] and (any(c['smoke'].values()) or c['training']['target_epochs'] is not None
                             or c['training']['target_windows_per_epoch'] is not None):
        raise ValueError('Formal adaptation must retain the original target training budget; truncation is smoke-only')
    if c['execution']['device'] not in ['cpu', 'cuda'] or c['execution']['threads'] < 1:
        raise ValueError('Invalid execution settings')
    if c['evaluation']['bootstrap'] < 1 or c['evaluation']['min_gaps'] < 1:
        raise ValueError('Invalid evaluation settings')
    return c


def root_for(c):
    return Path(c['data']['output_root']) / c['run_id']


def read_split(path):
    frame = pd.read_csv(path, na_values=-9999)
    if not {'TIMESTAMP_END', 'FCH4'} <= set(frame):
        raise ValueError(f'Missing TIMESTAMP_END/FCH4: {path}')
    if frame.TIMESTAMP_END.duplicated().any() or not np.isfinite(frame.FCH4).all() or frame.empty:
        raise ValueError(f'Invalid or empty observed split: {path}')
    pd.to_datetime(frame.TIMESTAMP_END.astype(str), format='%Y%m%d%H%M', errors='raise')
    return frame


def spec(model):
    return {'class': type(model).__name__, 'predictors': list(model.predictors),
            **{k: getattr(model, k) for k in ['seq_len', 'd_model', 'nhead', 'num_layers',
                                            'dim_feedforward', 'dropout', 'n_time_freq', 'causal']}}


def _cpu_storage(blob):
    return torch.load(io.BytesIO(blob), map_location='cpu', weights_only=False)


class _CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return _cpu_storage
        return super().find_class(module, name)


def load_pickle(path):
    # Only trusted, user-owned artifacts. Legacy ANN pickles may contain CUDA
    # storages; load on CPU even on GPU hosts, then let predict migrate the net.
    with Path(path).open('rb') as f:
        obj = _CPUUnpickler(f).load()
    estimator = getattr(obj, 'model', None)
    if getattr(estimator, 'net_', None) is not None and hasattr(estimator, 'device_'):
        estimator.device_ = torch.device('cpu')
    return obj


def baseline_key(site, feature, model, fold):
    return f'{site}/{feature}/{model}/{fold}'


def artifact_incompatibility(error):
    """Recognize known artifact loading/API failures, not arbitrary model errors."""
    message = str(error).lower()
    # XGBoostError inherits ValueError: dispatch before the sklearn-only branch.
    if type(error).__module__.startswith('xgboost.'):
        detail = message.split('stack trace:', 1)[0]
        return any(s in detail for s in ['invalid serialization file', 'invalid serialization header',
                                        'unsupported model format', 'unknown model format',
                                        'model format is not supported',
                                        'loading a serialized model (like pickle in python'])
    if isinstance(error, ValueError):
        return 'node array from the pickle has an incompatible dtype' in message
    if isinstance(error, AttributeError):
        return 'has no attribute' in message or "can't get attribute" in message
    if isinstance(error, ModuleNotFoundError):
        return any((error.name or '').startswith(p) for p in ['sklearn.', 'cuml', 'xgboost'])
    if isinstance(error, (ImportError, TypeError)):
        return any(s in message for s in ['__setstate__', 'unpickle', 'deserialize', 'incompatible'])
    return False


def validation_probe(model, valid):
    """Exercise old preprocessing/estimator APIs using validation covariates only."""
    x = valid.drop(columns='FCH4')
    indices = list(np.linspace(0, len(x)-1, min(16, len(x)), dtype=int))
    for column in x:
        missing = np.flatnonzero(x[column].isna().to_numpy())
        if len(missing):
            indices.append(int(missing[0]))
    probe = x.iloc[np.unique(indices)]
    prediction = np.asarray(model.predict(probe))
    if prediction.shape != (len(probe),) or not np.isfinite(prediction).all():
        raise ValueError('Invalid baseline validation probe predictions')


def inspect_baseline(path, name, predictors, valid):
    from fluxgapfill.models import get_model_class
    expected = get_model_class(name)  # Missing current dependencies must fail here.
    for phase in ['load', 'validation_predict']:
        try:
            if phase == 'load':
                obj = load_pickle(path)
            elif name not in ['bert', 'gpt']:
                validation_probe(obj, valid)
        except Exception as error:
            if name not in ['lasso', 'ann', 'rf', 'xgb'] or not artifact_incompatibility(error):
                raise
            return None, {'status': 'retrain_incompatible', 'reason': str(error),
                          'error_type': type(error).__name__, 'failed_phase': phase}
        if phase == 'load':
            # A wrong model/input schema is not a version-compatibility fallback.
            if type(obj) is not expected:
                raise ValueError(f'Wrong model class: {path}')
            if list(obj.predictor_subset) != predictors:
                raise ValueError(f'{path}: predictor definition differs from the original group file')
    return obj, {'status': 'reuse', 'reason': '', 'error_type': '', 'failed_phase': ''}


def verify_sequence(model, train, valid, test, name):
    from fluxgapfill.models.transformer import FluxBERT, FluxGPT, _timestamps_to_steps
    if type(model) not in [FluxBERT, FluxGPT]:
        raise ValueError(f'{name}: expected original FluxBERT/FluxGPT')
    order = np.argsort(_timestamps_to_steps(train.TIMESTAMP_END), kind='stable')
    steps = _timestamps_to_steps(train.TIMESTAMP_END)[order]
    if not np.array_equal(model._seq_steps, steps):
        raise ValueError(f'{name}: saved anchors do not match train.csv; refusing to reuse')
    values = train.FCH4.to_numpy(np.float32)[order]
    normalized = (values - model._y_mean) / model._y_std
    if not np.allclose(model._seq_fch4n, normalized, rtol=1e-5, atol=1e-5):
        raise ValueError(f'{name}: saved FCH4 anchors do not match train.csv')
    if np.intersect1d(steps, _timestamps_to_steps(pd.concat([valid, test]).TIMESTAMP_END)).size:
        raise ValueError(f'{name}: held-out observations found in saved anchors')
    # Check the stored feature transform as well as label/time alignment.
    _, x = model._prepare_features(train, fit=False)
    if not np.allclose(model._seq_Xmet, x[order], rtol=1e-5, atol=1e-5, equal_nan=False):
        raise ValueError(f'{name}: saved feature preprocessing does not match train.csv')


def prepare(c):
    """Fail before training on bad splits, mismatched weights or changed inputs."""
    root, data = root_for(c), Path(c['data']['target_root'])
    root.mkdir(parents=True, exist_ok=True)
    previous = read_json(root/'manifest.json') if (root/'manifest.json').exists() else None
    signature = {'config_sha256': digest(c), 'code_sha256': code_hash()}
    if previous and any(previous[k] != v for k, v in signature.items()):
        raise ValueError('Code/configuration changed; use a new --run-id')
    inputs, folds, inventory, ignored, baseline_plan = {}, {}, [], [], {}

    def track(path):
        if not path.is_file():
            raise ValueError(f'原实验文件缺失：{path}。请保留原 training、test.csv 和模型文件；不要重新划分已有模型的数据。')
        inputs[str(path.resolve())] = file_hash(path)

    specifications = {}
    predictor_lists = {}
    for feature in c['features']:
        predictor_file = Path(__file__).parents[1]/'predictors'/f'{feature}.txt'
        track(predictor_file)
        predictor_lists[feature] = predictor_file.read_text().splitlines()
    for site in c['data']['target_sites']:
        base = data/site
        for p in [base/'raw.csv', base/'args.json', base/'test.csv']:
            track(p)
        n = read_json(base/'args.json').get('n_train')
        if not isinstance(n, int) or n < 1:
            raise ValueError(f'{site}: args.json requires a positive n_train')
        folds[site] = list(range(1, min(n, c['smoke']['max_folds'] or n)+1))
        test = read_split(base/'test.csv')
        raw = pd.read_csv(base/'raw.csv', usecols=['TIMESTAMP_END', 'FCH4'], na_values=-9999).set_index('TIMESTAMP_END')
        if raw.index.has_duplicates:
            raise ValueError(f'{site}: duplicate raw timestamps')
        for fold in folds[site]:
            pair = [base/'training'/f'{split}{fold}.csv' for split in ['train', 'valid']]
            for p in pair:
                track(p)
            train, valid = [read_split(p) for p in pair]
            partitions = [set(f.TIMESTAMP_END) for f in [train, valid, test]]
            if any(partitions[i] & partitions[j] for i in range(3) for j in range(i)):
                raise ValueError(f'{site}/{fold}: overlapping original splits')
            if set.union(*partitions) != set(raw.index[np.isfinite(raw.FCH4)]):
                raise ValueError(f'{site}/{fold}: splits do not partition observed raw data')
            for frame in [train, valid, test]:
                if not np.allclose(frame.FCH4, raw.loc[frame.TIMESTAMP_END].FCH4, rtol=1e-6, atol=1e-6):
                    raise ValueError(f'{site}/{fold}: raw/split truth mismatch')
            for feature in c['features']:
                for model in c['models']:
                    path = base/'models'/model/feature/f'model{fold}.pkl'
                    key = baseline_key(site, feature, model, fold)
                    decision = {'status': 'train_missing', 'reason': 'original model file absent',
                                'error_type': '', 'failed_phase': ''}
                    if path.exists():
                        track(path)
                        if not previous:
                            obj, decision = inspect_baseline(path, model, predictor_lists[feature], valid)
                            if decision['status'] == 'retrain_incompatible':
                                print(f'  {key}: 旧模型不兼容，将在新目录补训 '
                                      f'({decision["failed_phase"]}: {decision["error_type"]})', flush=True)
                        else:
                            decision = previous['baseline_plan'][key]
                        if model in ['bert', 'gpt'] and not previous:
                            verify_sequence(obj, train, valid, test, str(path))
                            if type(obj).__name__ != {'bert': 'FluxBERT', 'gpt': 'FluxGPT'}[model]:
                                raise ValueError(f'Wrong model class: {path}')
                            schema_key = f'{feature}/{model}'
                            if schema_key in specifications and specifications[schema_key] != spec(obj):
                                raise ValueError(f'{path}: incompatible source/target network or feature columns')
                            specifications[schema_key] = spec(obj)
                    baseline_plan[key] = decision
                    inventory.append({'site': site, 'feature': feature, 'model': model, 'fold': fold,
                                      **decision, 'path': str(path)})
        if (base/'gap_dist.npy').exists():
            track(base/'gap_dist.npy')
        for feature in c['features']:
            for model in c['models']:
                directory = base/'models'/model/feature
                if (directory/'args.json').exists():
                    track(directory/'args.json')
                expected = {f'model{k}.pkl' for k in folds[site]}
                ignored.extend({'site': site, 'model': model, 'feature': feature, 'path': str(p)}
                               for p in directory.glob('*.pkl') if p.name not in expected)
        print(f'  已核对 {site}: {len(folds[site])} 份原划分', flush=True)
    if len({tuple(f) for f in folds.values()}) != 1:
        raise ValueError('All cohort sites must have matching fold counts for corresponding-fold source training')
    if previous:
        if inputs != previous['input_sha256']:
            raise ValueError('Original data/models changed; use a new --run-id, do not mix prior results')
        return previous
    manifest = {**signature, 'config': c, 'input_sha256': inputs, 'folds': folds,
                'model_specs': specifications, 'environment': environment(), 'baseline_plan': baseline_plan,
                'protocol': 'Original train/valid/test; per-target exclusion; sources use corresponding train fold only',
                'spatial_exclusion': 'site ID only, not 50 km independent external sources',
                'uncertainty': 'point metrics only; no test-fitted scale reused as independent calibration'}
    atomic_frame(pd.DataFrame(inventory), root/'inventory.csv')
    atomic_frame(pd.DataFrame(ignored, columns=['site', 'model', 'feature', 'path']), root/'ignored_models.csv')
    atomic_json(root/'source_pools.json', {s: [t for t in folds if t != s] for s in folds})
    atomic_json(root/'manifest.json', manifest)
    return manifest


def pmf_for(c, site, model):
    from fluxgapfill.models.transformer import _default_pmf
    path = Path(c['data']['target_root'])/site/'gap_dist.npy'
    p = np.load(path) if path.exists() else _default_pmf(model.seq_len)
    p = np.asarray(p, float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError(f'Invalid gap distribution: {path}')
    return p/p.sum()


class WindowPool:
    """Original windows, kept within each site's saved training anchors."""
    def __init__(self, models, pmfs, validation=False, limit=None, balanced=False):
        self.models, self.pmfs, self.balanced = models, pmfs, balanced
        self.centers = []
        for model in models:
            n = len(model._seq_steps)
            nval = max(model.seq_len, int(n*.1))
            val = np.arange(max(0, n-nval), n)
            train = np.arange(max(0, n-nval))
            centers = val if validation else (train if len(train) else np.arange(n))
            if validation and limit and len(centers) > limit:
                centers = centers[np.linspace(0, len(centers)-1, limit, dtype=int)]
            self.centers.append(centers)
        self.edges = np.r_[0, np.cumsum([len(v) for v in self.centers])]
        self.cached = None

    def __len__(self):
        return int(self.edges[-1])

    def epoch_indices(self, epoch, cap):
        rng = np.random.default_rng(epoch)
        if not self.balanced:
            return rng.permutation(len(self))[:cap]
        # Equal station representation; large sites do not dominate pretraining.
        count = cap or len(self)
        assignments = np.resize(rng.permutation(len(self.models)), count)
        indices = np.array([self.edges[i]+rng.integers(len(self.centers[i])) for i in assignments])
        return rng.permutation(indices)

    def pmf(self, index):
        return self.pmfs[np.searchsorted(self.edges[1:], index, side='right')]

    def batch(self, item):
        idx = np.arange(*item.indices(len(self))) if isinstance(item, slice) else np.asarray(item)
        if self.cached is not None and np.array_equal(idx, self.cached[0]):
            return self.cached[1]
        owners = np.searchsorted(self.edges[1:], idx, side='right')
        first = self.models[0]
        shape = (len(idx), first.seq_len)
        result = [np.empty((*shape, len(first.predictors)+2*first.n_time_freq), np.float32),
                  np.empty(shape, np.float32), np.ones(shape, np.float32)]
        for i in np.unique(owners):
            m = self.models[i]
            mask = owners == i
            centers = self.centers[i][idx[mask]-self.edges[i]]
            arrays = m._gather_window(m._window_indices(centers, len(m._seq_steps)),
                                     m._seq_steps, m._seq_Xmet, m._seq_fch4n,
                                     np.ones(len(m._seq_steps), np.float32))
            for out, values in zip(result, arrays):
                out[mask] = values
        self.cached = (idx.copy(), result)
        return result

    def arrays(self):
        return tuple(WindowColumn(self, k) for k in range(3))


class WindowColumn:
    def __init__(self, pool, column):
        self.pool, self.column = pool, column
        self.shape = (len(pool), pool.models[0].seq_len)

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, item):
        return self.pool.batch(item)[self.column]

    def epoch_indices(self, epoch, cap):
        return self.pool.epoch_indices(epoch, cap)


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    model.save(tmp)
    os.replace(tmp, path)


def original_model(c, site, feature, model, fold, manifest=None):
    old = Path(c['data']['target_root'])/site/'models'/model/feature/f'model{fold}.pkl'
    if manifest is None and (root_for(c)/'manifest.json').exists():
        manifest = read_json(root_for(c)/'manifest.json')
    decision = (manifest or {}).get('baseline_plan', {}).get(baseline_key(site, feature, model, fold), {})
    incompatible = decision.get('status') == 'retrain_incompatible'
    if old.exists() and not incompatible:
        return load_pickle(old), old
    category = 'replacement_baselines' if incompatible else 'missing_baselines'
    directory = root_for(c)/category/site/feature/model/str(fold)
    path = directory/'model.pkl'
    if not completed(directory):
        from fluxgapfill.models import get_model_class
        from fluxgapfill.predictors import parse_predictors
        predictors = parse_predictors(str(Path(__file__).parents[1]/'predictors'/f'{feature}.txt'), None)[feature]
        data = Path(c['data']['target_root'])/site
        train = read_split(data/'training'/f'train{fold}.csv')
        args_path = old.parent/'args.json'
        args = read_json(args_path) if args_path.exists() else {}
        torch.manual_seed(seed_for(c['training']['seed'], site, model, feature, fold))
        obj = get_model_class(model)(predictor_subset=predictors, cv=args.get('inner_cv', 3),
                                    n_iter=args.get('n_iter', 10), inner_n_jobs=1)
        print(f'  补训{"不兼容" if incompatible else "缺失"}基线 {site}/{feature}/{model}/{fold}', flush=True)
        if model in ['bert', 'gpt']:
            if c['training']['target_epochs'] is not None:
                obj.epochs = c['training']['target_epochs']
                obj.max_windows_per_epoch = c['training']['target_windows_per_epoch']
            obj.fit(train, train.FCH4, sampling_pmf=pmf_for(c, site, obj),
                    device=c['execution']['device'], checkpoint=directory/'last.pt')
        else:
            np.random.seed(seed_for(c['training']['seed'], site, model, feature, fold))
            obj.fit(train, train.FCH4)
            validation_probe(obj, read_split(data/'training'/f'valid{fold}.csv'))
        save_model(obj, path)
        estimator = getattr(obj, 'model', None)
        atomic_json(directory/'provenance.json', {
            'status': decision.get('status', 'train_missing'), 'reason': decision.get('reason', 'original model file absent'),
            'original_path': str(old), 'original_sha256': file_hash(old) if old.exists() else None,
            'training_path': str(data/'training'/f'train{fold}.csv'),
            'training_sha256': file_hash(data/'training'/f'train{fold}.csv'),
            'implementation': f'{type(obj).__module__}.{type(obj).__name__}',
            'estimator': f'{type(estimator).__module__}.{type(estimator).__name__}',
            'inner_cv': obj.cv, 'n_iter': obj.n_iter,
            'environment': environment(), 'test_rows_used': 0,
            'note': 'Fresh fit with current project implementation/search space on original train fold; not old weights.'})
        mark_complete(directory, [path, directory/'provenance.json'])
    return load_pickle(path), path


def transfer(c, manifest):
    cfg, root = c['training'], root_for(c)
    for feature in c['features']:
        for model in ['bert', 'gpt']:
            for fold in next(iter(manifest['folds'].values())):
                # CPU-held fitted preprocessors/anchors reused; weights are reset below.
                originals = {s: original_model(c, s, feature, model, fold, manifest)[0]
                             for s in c['data']['target_sites']}
                first = next(iter(originals.values()))
                if any(spec(v) != spec(first) for v in originals.values()):
                    raise ValueError(f'{feature}/{model}/{fold}: network/feature schema mismatch across sites')
                for site, target in originals.items():
                    prefix = f'{site}__{feature}__{model}__fold{fold}'
                    source_dir, target_dir = root/'sources'/prefix, root/'adapted'/prefix
                    pool_names = [s for s in originals if s != site]
                    assert site not in pool_names
                    if not completed(source_dir):
                        sources = [originals[s] for s in pool_names]
                        pmfs = [pmf_for(c, s, originals[s]) for s in pool_names]
                        tr = WindowPool(sources, pmfs, balanced=True)
                        va = WindowPool(sources, pmfs, validation=True, limit=cfg['source_validation_per_site'])
                        obj = copy.deepcopy(target)
                        torch.manual_seed(seed_for(cfg['seed'], site, feature, model, fold, 'source'))
                        obj.initialize_network(len(target.predictors), c['execution']['device'])
                        obj.epochs, obj.patience = cfg['source_epochs'], cfg['source_patience']
                        obj.max_windows_per_epoch, obj.batch_size = cfg['source_windows_per_epoch'], cfg['batch_size']
                        print(f'预训练 {prefix}: 源站 {",".join(pool_names)}', flush=True)
                        history = obj._train_loop(*tr.arrays(), *va.arrays(), tr.pmf, checkpoint=source_dir/'last.pt')
                        save_torch(source_dir/'best.pt', {'model': obj.net_.state_dict(), 'spec': spec(obj)})
                        atomic_frame(pd.DataFrame(history), source_dir/'learning_curve.csv')
                        atomic_json(source_dir/'provenance.json', {'target': site, 'sources': pool_names, 'fold': fold,
                            'labels': 'corresponding original train fold only', 'target_rows_used': 0,
                            'source_valid_test_rows_used': 0, 'normalization': 'original per-source fitted preprocessing'})
                        mark_complete(source_dir, [source_dir/n for n in ['best.pt', 'last.pt', 'learning_curve.csv', 'provenance.json']])
                        del obj
                    if not completed(target_dir):
                        obj = copy.deepcopy(target)
                        obj.initialize_network(len(target.predictors), c['execution']['device'])
                        saved = load_torch(source_dir/'best.pt')
                        if saved['spec'] != spec(obj):
                            raise ValueError('Pretraining checkpoint schema mismatch')
                        obj.net_.load_state_dict(saved['model'])
                        torch.manual_seed(seed_for(cfg['seed'], site, feature, model, fold, 'adaptation'))
                        if cfg['target_epochs'] is not None:
                            obj.epochs = cfg['target_epochs']
                            obj.max_windows_per_epoch = cfg['target_windows_per_epoch']
                        pmfs = [pmf_for(c, site, target)]
                        tr = WindowPool([target], pmfs)
                        va = WindowPool([target], pmfs, validation=True, limit=c['smoke']['validation_rows'])
                        print(f'适配 {prefix}: 沿用原训练集和训练参数', flush=True)
                        history = obj._train_loop(*tr.arrays(), *va.arrays(), pmfs[0], checkpoint=target_dir/'last.pt')
                        save_model(obj, target_dir/'model.pkl')
                        atomic_frame(pd.DataFrame(history), target_dir/'learning_curve.csv')
                        atomic_json(target_dir/'provenance.json', {'source_checkpoint_sha256': file_hash(source_dir/'best.pt'),
                            'optimizer_reset': True, 'original_preprocessing_and_anchors_reused': True,
                            'epochs_limit': obj.epochs, 'batch_size': obj.batch_size,
                            'max_windows_per_epoch': obj.max_windows_per_epoch, 'spec': spec(obj)})
                        mark_complete(target_dir, [target_dir/n for n in ['model.pkl', 'last.pt', 'learning_curve.csv', 'provenance.json']])
                        del obj


def predict(c, manifest):
    root = root_for(c)
    for site in c['data']['target_sites']:
        test = read_split(Path(c['data']['target_root'])/site/'test.csv')
        # Keep the entire original query table in the prediction context. Smoke
        # only limits rows scored afterwards, so hidden rows cannot become anchors.
        for feature in c['features']:
            for name in c['models'] + ['bert_pretrained', 'gpt_pretrained']:
                base_name = name.removesuffix('_pretrained')
                for fold in manifest['folds'][site]:
                    directory = root/'predictions'/f'{site}__{feature}__{name}__fold{fold}'
                    if completed(directory, 'predicted.json'):
                        continue
                    if name.endswith('_pretrained'):
                        source = root/'adapted'/f'{site}__{feature}__{base_name}__fold{fold}'
                        if not completed(source):
                            raise RuntimeError(f'Missing adapted model: {source}')
                        path = source/'model.pkl'
                        obj = load_pickle(path)
                    else:
                        obj, path = original_model(c, site, feature, name, fold, manifest)
                    if base_name in ['bert', 'gpt']:
                        obj._prediction_device = c['execution']['device']
                        # Batch size affects memory, not the sequence/query context.
                        obj.batch_size = c['training']['batch_size']
                    print(f'预测 {directory.name} ({len(test)} 原测试点)', flush=True)
                    limit = min(len(test), c['smoke']['test_rows'] or len(test))
                    if base_name in ['bert', 'gpt'] and limit < len(test):
                        values = obj.predict(test.drop(columns='FCH4'), query_indices=np.arange(limit))
                    else:
                        values = obj.predict(test.drop(columns='FCH4'))[:limit]
                    if len(values) != limit or not np.isfinite(values).all():
                        raise ValueError(f'Invalid predictions: {directory.name}')
                    frame = test[['TIMESTAMP_END', 'FCH4']].iloc[:limit].rename(columns={'FCH4': 'truth'})
                    frame['prediction'] = values
                    atomic_frame(frame, directory/'predictions.parquet')
                    mark_complete(directory, [directory/'predictions.parquet'], 'predicted.json',
                                  {'model_sha256': file_hash(path), 'model_path': str(path), 'fold': fold})


def run(c, check_only=False):
    torch.set_num_threads(c['execution']['threads'])
    if not check_only and c['execution']['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA 不可用；请检查服务器 PyTorch，或显式 --device cpu。')
    print('[1/4] 核对原数据划分及已有模型（不重做预处理）', flush=True)
    manifest = prepare(c)
    current = environment()
    if any(manifest['environment'][k] != current[k] for k in ['packages', 'torch_cuda']):
        raise ValueError('Dependency versions changed; restore the environment or use a new --run-id')
    if check_only:
        print(f'核对完成：{root_for(c)/"inventory.csv"}', flush=True)
        return root_for(c)
    print('[2/4] 补齐基线、留一站预训练及适配（复用已完成任务）', flush=True)
    for site in c['data']['target_sites']:
        for feature in c['features']:
            for model in c['models']:
                for fold in manifest['folds'][site]:
                    decision = manifest['baseline_plan'][baseline_key(site, feature, model, fold)]
                    if decision['status'] != 'reuse':
                        original_model(c, site, feature, model, fold, manifest)
    transfer(c, manifest)
    print('[3/4] 原测试集预测（加载指定份数的已有基线）', flush=True)
    predict(c, manifest)
    print('[4/4] 配对比较和图表', flush=True)
    from .legacy_report import report
    report(c, manifest)
    return root_for(c)
