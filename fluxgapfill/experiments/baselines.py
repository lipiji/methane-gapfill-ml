"""Visible-context baselines and official optional SAITS/REddyProc adapters."""
import importlib.util
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from .io import atomic_frame, atomic_json, seed_for
from .network import validation_rows
from .scenes import TrainingSampler, build_input, truth


def anchor_features(inp):
    n = len(inp.observed)
    indices = np.arange(n)
    left = np.maximum.accumulate(np.where(inp.observed, indices, -1))
    right = np.minimum.accumulate(np.where(inp.observed, indices, n)[::-1])[::-1]
    lv = inp.visible_y[np.clip(left, 0, n-1)]
    rv = inp.visible_y[np.clip(right, 0, n-1)]
    lv[left < 0], rv[right >= n] = 0., 0.
    return np.column_stack([lv, rv, np.where(left >= 0, (indices-left)/n, 1.),
                            np.where(right < n, (right-indices)/n, 1.), left >= 0, right < n])


class Linear:
    def predict(self, inputs):
        results = []
        for inp in inputs:
            known = np.flatnonzero(inp.observed)
            query = np.flatnonzero(inp.query)
            # One-sided hold; with no context use the fit-only mean. Report context support.
            pred = np.interp(query, known, inp.visible_y[known]) if len(known) else np.zeros(len(query))
            results.append(pred*inp.y_std+inp.y_mean)
        return results


class TreePredictor:
    def __init__(self, model, anchored):
        self.model, self.anchored = model, anchored

    def predict(self, inputs):
        result = []
        for inp in inputs:
            x = np.column_stack([inp.x, anchor_features(inp)]) if self.anchored else inp.x
            result.append(self.model.predict(x[inp.query])*inp.y_std+inp.y_mean)
        return result


def sample_anchor_dataset(sites, n_windows, c, seed_value):
    sampler = TrainingSampler(sites, c, seed_value)
    xx, yy = [], []
    for _ in range(n_windows):
        inp, y, mask = sampler.sample()
        xx.append(np.column_stack([inp.x, anchor_features(inp)])[mask].astype(np.float32))
        yy.append(y[mask].astype(np.float32))
    return np.concatenate(xx), np.concatenate(yy)


def _eval_selection_nmae(predictor, rows, inputs):
    errors = []
    for (s, r), pred in zip(rows, predictor.predict(inputs)):
        target = truth(s, r)
        good = np.isfinite(target)
        errors.append({'site': s.site, 'gap': r['gap_steps'],
                       'nmae': float(np.mean(np.abs(pred[good]-target[good]))/s.state['y_std'])})
    frame = pd.DataFrame(errors)
    return float(frame.groupby(['site', 'gap']).nmae.mean().groupby('site').mean().mean())


def train_tree(kind, site, records, c, seed, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    anchored = kind in ('xgb_anchor', 'rf_anchor')
    if anchored:
        x, y = sample_anchor_dataset([site], c['training']['train_windows'], c,
                                     seed_for(seed, site.site, 'tree_sampler'))
    else:
        a, b = site.bounds['fit']
        good = np.isfinite(site.y[a:b])
        x = site.x[a:b][good]
        y = (site.y[a:b][good]-site.state['y_mean'])/site.state['y_std']
    rows = validation_rows([site], records, c)
    inputs = [build_input(s, r) for s, r in rows]
    rng = np.random.default_rng(seed_for(seed, 'tree_search'))
    trials, best, winner = [], float('inf'), None
    for trial in range(c['training']['xgb_trials']):
        if kind in ('rf', 'rf_anchor'):
            from sklearn.ensemble import RandomForestRegressor
            mf_choice = rng.choice(['sqrt', '0.5', '1.0'])
            max_feat = 'sqrt' if mf_choice == 'sqrt' else float(mf_choice)
            params = {'n_estimators': 500, 'min_samples_leaf': int(rng.choice([1, 5, 20])),
                      'max_features': max_feat}
            model = RandomForestRegressor(**params, n_jobs=c['execution']['threads'], random_state=seed)
        else:
            from xgboost import XGBRegressor
            params = {'n_estimators': int(rng.choice([150, 300, 500])), 'max_depth': int(rng.choice([3, 5, 7])),
                      'learning_rate': float(rng.choice([.03, .07, .1])), 'subsample': .8,
                      'colsample_bytree': .9, 'reg_lambda': float(rng.choice([1., 5., 10.]))}
            model = XGBRegressor(**params, objective='reg:squarederror', tree_method='hist',
                                 n_jobs=c['execution']['threads'], random_state=seed)
        model.fit(x, y)
        predictor = TreePredictor(model, anchored)
        score = _eval_selection_nmae(predictor, rows, inputs)
        trials.append({'trial': trial, 'selection_nmae': score, **params})
        if score < best:
            best, winner = score, predictor
    tmp = directory/'model.joblib.tmp'
    joblib.dump(winner, tmp)
    os.replace(tmp, directory/'model.joblib')
    atomic_frame(pd.DataFrame(trials), directory/'search.csv')
    atomic_json(directory/'training_summary.json', {'fit_samples': int(len(y)), 'trials': len(trials),
                                                   'best_selection_nmae': best, 'device': 'cpu',
                                                   'model': kind, 'anchored': anchored,
                                                   'cross_site_pooled': False})
    return winner


def train_source_tree(sources, records, c, seed, directory, source_dataset=None, kind='xgb_anchor'):
    """Cross-site source-only tree+anchors (direct counterpart to bert_zeroshot_cal)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if source_dataset is None:
        n_win = max(c['training']['train_windows'], len(sources) * 100)
        x, y = sample_anchor_dataset(sources, n_win, c, seed_for(seed, 'source_tree_sampler'))
    else:
        x, y = source_dataset
    rows = validation_rows(sources, records, c)
    inputs = [build_input(s, r) for s, r in rows]
    rng = np.random.default_rng(seed_for(seed, kind, 'source_tree_search'))
    trials, best, winner = [], float('inf'), None
    for trial in range(c['training']['xgb_trials']):
        if kind == 'rf_anchor':
            from sklearn.ensemble import RandomForestRegressor
            mf_choice = rng.choice(['sqrt', '0.5', '1.0'])
            max_feat = 'sqrt' if mf_choice == 'sqrt' else float(mf_choice)
            params = {'n_estimators': 500, 'min_samples_leaf': int(rng.choice([1, 5, 20])),
                      'max_features': max_feat}
            model = RandomForestRegressor(**params, max_samples=min(len(y), 50000),
                                          n_jobs=c['execution']['threads'], random_state=seed)
        else:
            from xgboost import XGBRegressor
            params = {'n_estimators': int(rng.choice([200, 400, 600])), 'max_depth': int(rng.choice([4, 6, 8])),
                      'learning_rate': float(rng.choice([.03, .07, .1])), 'subsample': .8,
                      'colsample_bytree': .9, 'reg_lambda': float(rng.choice([1., 5., 10.]))}
            model = XGBRegressor(**params, objective='reg:squarederror', tree_method='hist',
                                 n_jobs=c['execution']['threads'], random_state=seed)
        model.fit(x, y)
        predictor = TreePredictor(model, anchored=True)
        score = _eval_selection_nmae(predictor, rows, inputs)
        trials.append({'trial': trial, 'selection_nmae': score, **params})
        if score < best:
            best, winner = score, predictor
    tmp = directory/'model.joblib.tmp'
    joblib.dump(winner, tmp)
    os.replace(tmp, directory/'model.joblib')
    atomic_frame(pd.DataFrame(trials), directory/'search.csv')
    atomic_json(directory/'training_summary.json', {
        'fit_samples': int(len(y)), 'trials': len(trials), 'best_selection_nmae': best,
        'device': 'cpu', 'model': f'{kind}_zeroshot_cal', 'anchored': True,
        'cross_site_pooled': True, 'n_source_sites': len(sources),
        'source_sites': sorted(s.site for s in sources),
    })
    return winner


def train_pooled_tree(kind, site, sources, records, c, seed, directory, source_dataset=None):
    """Cross-site pooled (24 sources + target fit) tree with anchors and tuned target weight."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if source_dataset is None:
        n_win = max(c['training']['train_windows'], len(sources) * 100)
        x_src, y_src = sample_anchor_dataset(sources, n_win, c, seed_for(seed, 'source_tree_sampler'))
    else:
        x_src, y_src = source_dataset
    x_tgt, y_tgt = sample_anchor_dataset([site], c['training']['train_windows'], c,
                                         seed_for(seed, site.site, 'tree_sampler'))
    x = np.concatenate([x_src, x_tgt], axis=0)
    y = np.concatenate([y_src, y_tgt], axis=0)
    n_src, n_tgt = len(y_src), len(y_tgt)
    rows = validation_rows([site], records, c)
    inputs = [build_input(s, r) for s, r in rows]
    rng = np.random.default_rng(seed_for(seed, kind, 'pooled_tree_search'))
    trials, best, winner = [], float('inf'), None
    for trial in range(c['training']['xgb_trials']):
        target_ratio = float(rng.choice([0.5, 1.0, 2.0, 4.0]))
        w_src = np.full(n_src, 1.0 / max(1, n_src), dtype=np.float32)
        w_tgt = np.full(n_tgt, target_ratio / max(1, n_tgt), dtype=np.float32)
        sample_weight = np.concatenate([w_src, w_tgt])
        sample_weight *= len(sample_weight) / sample_weight.sum()
        if kind == 'rf_anchor_pooled':
            from sklearn.ensemble import RandomForestRegressor
            mf_choice = rng.choice(['sqrt', '0.5', '1.0'])
            max_feat = 'sqrt' if mf_choice == 'sqrt' else float(mf_choice)
            params = {'n_estimators': 500, 'min_samples_leaf': int(rng.choice([1, 5, 20])),
                      'max_features': max_feat}
            max_samples = min(len(y), 50000)
            model = RandomForestRegressor(**params, max_samples=max_samples,
                                          n_jobs=c['execution']['threads'], random_state=seed)
        else:
            from xgboost import XGBRegressor
            params = {'n_estimators': int(rng.choice([200, 400, 600])), 'max_depth': int(rng.choice([4, 6, 8])),
                      'learning_rate': float(rng.choice([.03, .07, .1])), 'subsample': .8,
                      'colsample_bytree': .9, 'reg_lambda': float(rng.choice([1., 5., 10.]))}
            model = XGBRegressor(**params, objective='reg:squarederror', tree_method='hist',
                                 n_jobs=c['execution']['threads'], random_state=seed)
        model.fit(x, y, sample_weight=sample_weight)
        predictor = TreePredictor(model, anchored=True)
        score = _eval_selection_nmae(predictor, rows, inputs)
        trials.append({'trial': trial, 'selection_nmae': score, 'target_weight_ratio': target_ratio, **params})
        if score < best:
            best, winner = score, predictor
    tmp = directory/'model.joblib.tmp'
    joblib.dump(winner, tmp)
    os.replace(tmp, directory/'model.joblib')
    atomic_frame(pd.DataFrame(trials), directory/'search.csv')
    atomic_json(directory/'training_summary.json', {
        'fit_samples': int(len(y)), 'source_samples': int(n_src), 'target_samples': int(n_tgt),
        'trials': len(trials), 'best_selection_nmae': best, 'device': 'cpu',
        'model': kind, 'anchored': True, 'cross_site_pooled': True,
        'n_source_sites': len(sources), 'source_sites': sorted(s.site for s in sources),
    })
    return winner


def train_mlp(site, records, c, seed, directory):
    """Irvin et al. (2021) point-in-time ANN (MLP) baseline with selection-set tuning."""
    from sklearn.neural_network import MLPRegressor
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    a, b = site.bounds['fit']
    good = np.isfinite(site.y[a:b])
    x = site.x[a:b][good]
    y = (site.y[a:b][good]-site.state['y_mean'])/site.state['y_std']
    rows = validation_rows([site], records, c)
    inputs = [build_input(s, r) for s, r in rows]
    rng = np.random.default_rng(seed_for(seed, 'mlp_search'))
    arch_choices = [(64, 32), (128, 64), (128, 64, 32)]
    trials, best, winner = [], float('inf'), None
    n_trials = min(c['training']['xgb_trials'], 9)
    for trial in range(n_trials):
        arch = arch_choices[int(rng.integers(0, len(arch_choices)))]
        alpha = float(rng.choice([1e-4, 1e-3, 1e-2]))
        lr_init = float(rng.choice([1e-3, 3e-3]))
        model = MLPRegressor(
            hidden_layer_sizes=arch, activation='relu', solver='adam',
            alpha=alpha, learning_rate_init=lr_init, batch_size=min(256, max(16, len(y) // 10)),
            max_iter=200, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=15, random_state=seed + trial,
        )
        model.fit(x, y)
        predictor = TreePredictor(model, anchored=False)
        score = _eval_selection_nmae(predictor, rows, inputs)
        trials.append({'trial': trial, 'selection_nmae': score, 'hidden_layers': str(arch),
                       'alpha': alpha, 'learning_rate_init': lr_init})
        if score < best:
            best, winner = score, predictor
    tmp = directory/'model.joblib.tmp'
    joblib.dump(winner, tmp)
    os.replace(tmp, directory/'model.joblib')
    atomic_frame(pd.DataFrame(trials), directory/'search.csv')
    atomic_json(directory/'training_summary.json', {
        'fit_samples': int(len(y)), 'trials': len(trials), 'best_selection_nmae': best,
        'device': 'cpu', 'model': 'mlp', 'anchored': False, 'cross_site_pooled': False,
    })
    return winner


def preflight_optional(c):
    if 'saits' in c['models'] and importlib.util.find_spec('pypots') is None:
        raise RuntimeError('SAITS requires PyPOTS. Install requirements-afm-optional.txt in the server environment, then run doctor. No substitute model is used.')
    if 'mds' in c['models']:
        executable = shutil.which(c['execution']['rscript'])
        if not executable:
            raise RuntimeError('MDS requires Rscript and R package REddyProc. Set execution.rscript if it is not on PATH.')
        result = subprocess.run([executable, '-e', 'stopifnot(requireNamespace("REddyProc", quietly=TRUE)); cat(as.character(packageVersion("REddyProc")))'],
                                capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise RuntimeError(f'REddyProc check failed: {result.stderr[-2000:]}')
        return {'REddyProc': result.stdout.strip()}
    return {}


def _new_saits(site, c, directory):
    from pypots.imputation import SAITS
    from pypots.optim import Adam
    from .network import resolve_device
    device = resolve_device(c)
    net, tr = c['network'], c['training']
    return SAITS(n_steps=c['scenes']['window'], n_features=site.x.shape[1]+1,
                 n_layers=net['layers'], d_model=net['d_model'], n_heads=net['heads'],
                 d_k=net['d_model']//net['heads'], d_v=net['d_model']//net['heads'],
                 d_ffn=net['feedforward'], dropout=net['dropout'], batch_size=tr['batch_size'],
                 epochs=tr['saits_epochs'], patience=tr['saits_patience'],
                 optimizer=Adam(lr=tr['lr'], weight_decay=tr['weight_decay']),
                 num_workers=0, device=str(device), saving_path=str(directory/'pypots'),
                 model_saving_strategy='best', verbose=False)


def saits_input(inp):
    y = inp.visible_y.copy()
    y[~inp.observed] = np.nan
    return np.column_stack([inp.x, y]).astype(np.float32)


class SaitsPredictor:
    def __init__(self, model):
        self.model = model

    def predict(self, inputs):
        output = self.model.impute({'X': np.stack([saits_input(i) for i in inputs])})
        if isinstance(output, dict):
            output = output['imputation']
        return [o[i.query, -1]*i.y_std+i.y_mean for o, i in zip(output, inputs)]


def train_saits(site, records, c, seed, directory):
    import torch
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed_for(seed, 'saits'))
    np.random.seed(seed_for(seed, 'saits_numpy'))
    sampler = TrainingSampler([site], c, seed_for(seed, site.site, 'saits_windows'))
    windows = []
    for _ in range(c['training']['train_windows']):
        inp, y, mask = sampler.sample()
        x = saits_input(inp)
        x[mask, -1] = y[mask]  # restore known labels; official SAITS applies its native MIT mask
        windows.append(x)
    val_x, val_ori = [], []
    for _, r in validation_rows([site], records, c):
        inp = build_input(site, r)
        x = saits_input(inp)
        original = x.copy()
        original[inp.query, -1] = (truth(site, r)-inp.y_mean)/inp.y_std
        val_x.append(x)
        val_ori.append(original)
    model = _new_saits(site, c, directory)
    model.fit({'X': np.stack(windows)}, {'X': np.stack(val_x), 'X_ori': np.stack(val_ori)})
    from .network import save_torch
    save_torch(directory/'saits.pt', {'model': model.model.state_dict()})
    atomic_json(directory/'training_summary.json', {
        'implementation': 'PyPOTS.SAITS', 'train_windows': len(windows),
        'epochs_max': c['training']['saits_epochs'], 'mask': 'official native MIT random mask',
        'selection': 'official validation MSE on withheld normalized FCH4',
        'compute_matched': False, 'cross_site_pretraining': False})
    return SaitsPredictor(model)


def load_saits(path, site, c):
    from .network import load_torch
    model = _new_saits(site, c, Path(path).parent)
    model.model.load_state_dict(load_torch(path)['model'])
    return SaitsPredictor(model)


class MdsPredictor:
    """Official REddyProc, explicitly restricted to the same visible window.

    NA padding satisfies the package's record-length constraint; it supplies no
    additional observations. This is a window-restricted sensitivity baseline.
    """
    def __init__(self, executable):
        self.executable = executable

    def predict(self, inputs):
        script = Path(__file__).with_name('mds_bridge.R')
        with tempfile.TemporaryDirectory(prefix='afm_mds_') as directory:
            rows = []
            for scene, inp in enumerate(inputs):
                y = inp.visible_y*inp.y_std+inp.y_mean
                y[~inp.observed] = np.nan
                for j in range(len(y)):
                    rows.append([scene, j, pd.Timestamp(inp.timestamps[j]).strftime('%Y-%m-%d %H:%M:%S'),
                                 y[j], *inp.drivers[j]])
            path = Path(directory)
            pd.DataFrame(rows, columns=['scene', 'row', 'timestamp', 'FCH4', 'Rg', 'VPD', 'Tair']).to_csv(path/'input.csv', index=False)
            result = subprocess.run([self.executable, str(script), str(path/'input.csv'), str(path/'output.csv')],
                                    capture_output=True, text=True, timeout=600)
            if result.returncode:
                raise RuntimeError(f'REddyProc failed: {result.stderr[-3000:]}')
            output = pd.read_csv(path/'output.csv')
            return [output[output.scene == j].sort_values('row').prediction.to_numpy()[inp.query]
                    for j, inp in enumerate(inputs)]
