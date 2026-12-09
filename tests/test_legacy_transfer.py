import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import run_afm
from fluxgapfill.experiments import legacy_transfer as lt
from fluxgapfill.experiments.io import atomic_json, file_hash
from fluxgapfill.experiments.network import load_torch
from fluxgapfill.models.transformer import FluxBERT, FluxGPT


@pytest.fixture
def cohort(tmp_path):
    torch.set_num_threads(1)
    data = tmp_path/'data'
    for j, site in enumerate(['A-01', 'B-02']):
        base = data/site
        (base/'training').mkdir(parents=True)
        t = np.arange(180)
        frame = pd.DataFrame({'TIMESTAMP_END': pd.date_range('2020-01-01', periods=len(t), freq='30min').strftime('%Y%m%d%H%M').astype('int64'),
                              'FCH4': np.sin(t/9)+j+1})
        for k, name in enumerate(['TA_F', 'SW_IN_F', 'WS_F', 'PA_F']):
            frame[name] = np.cos(t/(8+k))+k
        frame.loc[[65, 66], 'FCH4'] = np.nan
        test_ids = [*range(60, 65), *range(67, 70), *range(120, 127)]
        valid_ids = list(range(90, 97))
        test, valid = frame.iloc[test_ids], frame.iloc[valid_ids]
        train = frame.drop(test_ids+valid_ids).dropna(subset=['FCH4'])
        frame.to_csv(base/'raw.csv', index=False)
        train.to_csv(base/'training/train1.csv', index=False)
        valid.to_csv(base/'training/valid1.csv', index=False)
        test.to_csv(base/'test.csv', index=False)
        atomic_json(base/'args.json', {'n_train': 1})
        for name, cls in [('bert', FluxBERT), ('gpt', FluxGPT)]:
            torch.manual_seed(20+j)
            obj = cls(['TA_F', 'SW_IN_F', 'WS_F', 'PA_F'], seq_len=8, d_model=8, nhead=2,
                      num_layers=1, dim_feedforward=16, n_time_freq=2, dropout=.1,
                      epochs=2, batch_size=8, max_windows_per_epoch=16)
            obj.fit(train, train.FCH4, device='cpu')
            lt.save_model(obj, base/'models'/name/'meteorological/model1.pkl')
    c = lt.configuration(None, {'publication': False, 'run_id': 'test',
        'data': {'target_root': str(data), 'output_root': str(tmp_path/'outputs'), 'target_sites': ['A-01', 'B-02']},
        'models': ['bert', 'gpt'],
        'training': {'source_epochs': 2, 'source_windows_per_epoch': 16, 'source_validation_per_site': 8,
                     'target_epochs': 2, 'target_windows_per_epoch': 16, 'batch_size': 8},
        'smoke': {'validation_rows': 8}, 'evaluation': {'bootstrap': 50, 'min_gaps': 1},
        'execution': {'device': 'cpu', 'threads': 1}})
    return c


def fingerprints(root):
    return {str(p.relative_to(root)): (file_hash(p), p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file()}


def test_default_launcher_needs_only_original_data_directory(tmp_path, monkeypatch):
    config = run_afm.PROJECT/'configs/afm/legacy17.json'
    project = tmp_path/'server_checkout'
    (project/'data').mkdir(parents=True)
    monkeypatch.setattr(run_afm, 'PROJECT', project)
    monkeypatch.setattr(run_afm, 'DATA_DIR', 'data')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('AFM_ARCHIVE_ROOT', str(tmp_path/'nonexistent_archives'))
    c = run_afm.configuration(run_afm.parse_args(['--config', str(config)]))
    assert c['protocol'] == 'legacy17_loso_v1'
    assert Path(c['data']['target_root']) == project/'data'
    assert len(c['data']['target_sites']) == 17
    assert c['features'] == ['meteorological']
    assert 'archive_root' not in c['data']


def test_manifest_excludes_old_extra_folds_and_detects_changed_inputs(cohort):
    data = Path(cohort['data']['target_root'])
    extra = data/'A-01/models/bert/meteorological/model6.pkl'
    extra.write_bytes(b'must never be loaded')
    m = lt.prepare(cohort)
    assert m['folds']['A-01'] == [1]
    assert str(extra.resolve()) not in m['input_sha256']
    assert 'model6.pkl' in (lt.root_for(cohort)/'ignored_models.csv').read_text()
    extra.write_bytes(b'still ignored')
    lt.prepare(cohort)
    with (data/'A-01/raw.csv').open('a') as f:
        f.write('\n')
    with pytest.raises(ValueError, match='changed'):
        lt.prepare(cohort)


def test_saved_anchor_mismatch_is_rejected_before_training(cohort):
    path = Path(cohort['data']['target_root'])/'A-01/models/bert/meteorological/model1.pkl'
    model = lt.load_pickle(path)
    model._seq_fch4n[0] += 10
    lt.save_model(model, path)
    with pytest.raises(ValueError, match='FCH4 anchors'):
        lt.prepare(cohort)


@pytest.mark.parametrize('name', ['bert', 'gpt'])
def test_original_dense_and_lazy_training_and_epoch_resume_match(cohort, tmp_path, name):
    original, _ = lt.original_model(cohort, 'A-01', 'meteorological', name, 1)
    pmf = lt.pmf_for(cohort, 'A-01', original)
    train = lt.WindowPool([original], [pmf])
    valid = lt.WindowPool([original], [pmf], validation=True)

    def fresh(seed):
        torch.manual_seed(seed)
        obj = copy.deepcopy(original)
        obj.epochs, obj.max_windows_per_epoch = 3, 16
        obj.initialize_network(len(obj.predictors), 'cpu')
        return obj

    dense = fresh(88)
    dense_history = dense._train_loop(*(v[:] for v in train.arrays()), *(v[:] for v in valid.arrays()), pmf)
    lazy = fresh(88)
    lazy_history = lazy._train_loop(*train.arrays(), *valid.arrays(), pmf, checkpoint=tmp_path/'direct/last.pt')
    assert dense_history == lazy_history
    for key, expected in dense.net_.state_dict().items():
        torch.testing.assert_close(lazy.net_.state_dict()[key], expected, rtol=0, atol=0)
    partial = fresh(88)
    partial._train_loop(*train.arrays(), *valid.arrays(), pmf, checkpoint=tmp_path/'resume/last.pt', stop_after_epoch=1)
    resumed = fresh(999)
    history = resumed._train_loop(*train.arrays(), *valid.arrays(), pmf, checkpoint=tmp_path/'resume/last.pt')
    assert history == lazy_history
    a, b = [load_torch(tmp_path/p/'last.pt') for p in ['direct', 'resume']]
    for key in ['model', 'optimizer', 'torch_rng', 'best_model']:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


def test_source_pool_balances_sites_and_does_not_cross_windows(cohort):
    models = [lt.original_model(cohort, s, 'meteorological', 'bert', 1)[0] for s in cohort['data']['target_sites']]
    pmfs = [lt.pmf_for(cohort, s, m) for s, m in zip(cohort['data']['target_sites'], models)]
    pool = lt.WindowPool(models, pmfs, balanced=True)
    idx = pool.epoch_indices(0, 40)
    owners = np.searchsorted(pool.edges[1:], idx, side='right')
    assert np.bincount(owners).tolist() == [20, 20]
    actual = pool.batch(idx)
    for row, (i, owner) in enumerate(zip(idx, owners)):
        m = models[owner]
        center = pool.centers[owner][i-pool.edges[owner]]
        expected = m._gather_window(m._window_indices(np.array([center]), len(m._seq_steps)),
                                    m._seq_steps, m._seq_Xmet, m._seq_fch4n, np.ones(len(m._seq_steps)))
        for a, e in zip(actual, expected):
            np.testing.assert_array_equal(a[row], e[0])


def test_missing_baseline_trains_in_new_run_only(cohort):
    data = Path(cohort['data']['target_root'])
    before = fingerprints(data)
    obj, path = lt.original_model(cohort, 'A-01', 'meteorological', 'lasso', 1)
    assert path.is_relative_to(lt.root_for(cohort))
    assert np.isfinite(obj.predict(lt.read_split(data/'A-01/test.csv'))).all()
    assert fingerprints(data) == before
    saved = fingerprints(path.parent)
    lt.original_model(cohort, 'A-01', 'meteorological', 'lasso', 1)
    assert fingerprints(path.parent) == saved


def test_full_workflow_reuses_baselines_and_source_weights_then_skips(cohort, monkeypatch):
    data, root = Path(cohort['data']['target_root']), lt.root_for(cohort)
    before = fingerprints(data)
    original_loop = FluxBERT._train_loop
    transfers = []

    def observe(self, *args, **kwargs):
        checkpoint = Path(kwargs['checkpoint'])
        if checkpoint.parent.parent.name == 'adapted':
            source = root/'sources'/checkpoint.parent.name/'best.pt'
            state = load_torch(source)['model']
            for key, expected in state.items():
                torch.testing.assert_close(self.net_.state_dict()[key], expected, rtol=0, atol=0)
            transfers.append(type(self).__name__)
        return original_loop(self, *args, **kwargs)

    monkeypatch.setattr(FluxBERT.__base__, '_train_loop', observe)
    run_afm.launch(cohort)
    assert sorted(transfers) == ['FluxBERT', 'FluxBERT', 'FluxGPT', 'FluxGPT']
    assert fingerprints(data) == before
    for path in (root/'sources').glob('*/provenance.json'):
        info = json.loads(path.read_text())
        assert info['target'] not in info['sources'] and len(info['sources']) == 1
        assert info['target_rows_used'] == info['source_valid_test_rows_used'] == 0
    assert len(list((root/'figures').glob('*.png'))) == 5
    summary = json.loads((root/'completed.json').read_text())
    assert summary['site_model_metrics'] == 8
    assert not (root/'.lock').exists()
    snapshots = {stage: fingerprints(root/stage) for stage in ['sources', 'adapted', 'predictions']}
    monkeypatch.setattr(FluxBERT.__base__, '_train_loop', lambda *a, **kw: pytest.fail('retrained completed model'))
    run_afm.launch(cohort)
    assert {stage: fingerprints(root/stage) for stage in snapshots} == snapshots
    assert fingerprints(data) == before


def test_gap_lengths_include_natural_missingness(cohort):
    from fluxgapfill.experiments.legacy_report import gap_inventory, point_metrics
    gaps = gap_inventory(cohort['data']['target_root'], 'A-01')
    assert gaps.iloc[0].gap_steps == 10  # 8 test observations + 2 naturally missing
    assert not gaps.iloc[0].complete_truth
    assert gaps.iloc[-1].gap_steps == 7
    assert gaps.iloc[-1].complete_truth
    frame = pd.DataFrame({'truth': [1., 3.], 'prediction': [2., 4.], 'gap_id': ['a', 'a']})
    scores = point_metrics(frame)
    assert scores['mae'] == scores['nmae'] == scores['bias'] == 1.


def test_check_only_does_not_train_or_require_cuda(cohort, monkeypatch):
    cohort['execution']['device'] = 'cuda'
    monkeypatch.setattr(lt, 'transfer', lambda *args: pytest.fail('check-only trained'))
    root = run_afm.launch(cohort, check_only=True)
    assert (root/'manifest.json').exists() and not (root/'sources').exists()
    assert not (root/'.lock').exists()


def test_legacy_torch_pickle_loads_on_cpu_and_updates_ann_device(tmp_path, monkeypatch):
    import pickle
    from types import SimpleNamespace
    obj = SimpleNamespace(model=SimpleNamespace(net_=torch.nn.Linear(2, 1), device_=torch.device('cuda')))
    path = tmp_path/'legacy_ann.pkl'
    path.write_bytes(pickle.dumps(obj))
    original = torch.load
    locations = []

    def observe(*args, **kwargs):
        locations.append(kwargs.get('map_location'))
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, 'load', observe)
    loaded = lt.load_pickle(path)
    assert locations and set(locations) == {'cpu'}
    assert loaded.model.device_.type == 'cpu'
    assert next(loaded.model.net_.parameters()).device.type == 'cpu'


@pytest.mark.parametrize('name', ['bert', 'gpt'])
def test_prediction_subset_retains_full_original_query_context(cohort, name):
    obj, _ = lt.original_model(cohort, 'A-01', 'meteorological', name, 1)
    test = lt.read_split(Path(cohort['data']['target_root'])/'A-01/test.csv')
    selected = np.array([8, 0, 3, 10])
    full = obj.predict(test)
    np.testing.assert_allclose(obj.predict(test, query_indices=selected), full[selected], rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match='unique'):
        obj.predict(test, query_indices=[0, 0])


def write_rf_checkpoint(c, site, old_nodes=False):
    """Create an actual pre-missing_go_to_left tree pickle without installing old sklearn."""
    import pickle
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.tree import _tree
    from fluxgapfill.models.models import RandomForest

    class LegacyTreePickler(pickle.Pickler):
        def reducer_override(self, obj):
            if isinstance(obj, _tree.Tree):
                constructor, args, state = obj.__reduce__()
                state = state.copy()
                nodes = state['nodes']
                names = [n for n in nodes.dtype.names if n != 'missing_go_to_left']
                old = np.empty(nodes.shape, dtype=[(n, nodes.dtype.fields[n][0]) for n in names])
                for name in names:
                    old[name] = nodes[name]
                state['nodes'] = old
                return constructor, args, state
            return NotImplemented

    base = Path(c['data']['target_root'])/site
    train = lt.read_split(base/'training/train1.csv')
    columns = ['TA_F', 'SW_IN_F', 'WS_F', 'PA_F']
    obj = RandomForest(predictor_subset=columns, cv=2, n_iter=1)
    obj.model = RandomForestRegressor(n_estimators=2, max_depth=2, random_state=4).fit(train[columns], train.FCH4)
    obj.predictors, obj.imputer, obj._dropped_nan_cols = columns, None, []
    path = base/'models/rf/meteorological/model1.pkl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        (LegacyTreePickler if old_nodes else pickle.Pickler)(f).dump(obj)
    atomic_json(path.parent/'args.json', {'inner_cv': 2, 'n_iter': 1})
    return path


def write_xgb_checkpoint(c, site):
    from xgboost import XGBRegressor
    from fluxgapfill.models.models import XGBoost
    base = Path(c['data']['target_root'])/site
    train = lt.read_split(base/'training/train1.csv')
    columns = ['TA_F', 'SW_IN_F', 'WS_F', 'PA_F']
    obj = XGBoost(predictor_subset=columns, cv=2, n_iter=1)
    obj.model = XGBRegressor(n_estimators=2, max_depth=2, n_jobs=1, device='cpu').fit(train[columns], train.FCH4)
    obj.predictors, obj.imputer, obj._dropped_nan_cols = columns, None, []
    path = base/'models/xgb/meteorological/model1.pkl'
    lt.save_model(obj, path)
    atomic_json(path.parent/'args.json', {'inner_cv': 2, 'n_iter': 1})
    return path


@pytest.mark.parametrize('name', ['rf', 'xgb'])
def test_incompatible_pickle_is_rebuilt_without_overwriting_or_retraining_compatible_models(cohort, monkeypatch, name):
    from fluxgapfill.models.models import get_model_class
    cohort['models'].append(name)
    if name == 'rf':
        old = write_rf_checkpoint(cohort, 'A-01', old_nodes=True)
        compatible = write_rf_checkpoint(cohort, 'B-02')
        with pytest.raises(ValueError, match='node array from the pickle has an incompatible dtype'):
            lt.load_pickle(old)
        reason = 'missing_go_to_left'
    else:
        from xgboost.core import XGBoostError
        old = write_xgb_checkpoint(cohort, 'A-01')
        compatible = write_xgb_checkpoint(cohort, 'B-02')
        original_load = lt.load_pickle

        def old_snapshot_load(path):
            if Path(path) == old:
                # Reproduce the server exception with its real ValueError subclass;
                # current-version pickles exercise actual replacement/reuse below.
                raise XGBoostError('Check failed: std::isalpha(header[1]): Invalid serialization file.\n'
                                   'Stack trace:\nXGBoosterUnserializeFromBuffer')
            return original_load(path)

        monkeypatch.setattr(lt, 'load_pickle', old_snapshot_load)
        reason = 'Invalid serialization file'
    before = fingerprints(Path(cohort['data']['target_root']))
    root = run_afm.launch(cohort, check_only=True)
    assert not (root/'replacement_baselines').exists()
    manifest = json.loads((root/'manifest.json').read_text())
    decision = manifest['baseline_plan'][f'A-01/meteorological/{name}/1']
    assert decision['status'] == 'retrain_incompatible' and decision['failed_phase'] == 'load'
    assert reason in decision['reason']
    assert manifest['baseline_plan'][f'B-02/meteorological/{name}/1']['status'] == 'reuse'
    cls = get_model_class(name)
    original_fit, trained = cls.fit, []

    def quick_fit(self, x, y):
        trained.append(len(x))
        expected = lt.read_split(Path(cohort['data']['target_root'])/'A-01/training/train1.csv')
        pd.testing.assert_frame_equal(x, expected)
        assert self.cv == 2 and self.n_iter == 1
        self.param_dist = {'n_estimators': [2], 'max_depth': [2]}
        return original_fit(self, x, y)

    monkeypatch.setattr(cls, 'fit', quick_fit)
    run_afm.launch(cohort)
    assert len(trained) == 1
    rebuilt = root/f'replacement_baselines/A-01/meteorological/{name}/1'
    provenance = json.loads((rebuilt/'provenance.json').read_text())
    assert provenance['original_sha256'] == file_hash(old)
    assert provenance['test_rows_used'] == 0
    assert {'rf': 'RandomForestRegressor', 'xgb': 'XGBRegressor'}[name] in provenance['estimator']
    assert lt.original_model(cohort, 'B-02', 'meteorological', name, 1, manifest)[1] == compatible
    prediction_dir = root/f'predictions/A-01__meteorological__{name}__fold1'
    prediction = json.loads((prediction_dir/'predicted.json').read_text())
    assert prediction['model_path'] == str(rebuilt/'model.pkl')
    assert prediction['model_sha256'] == file_hash(rebuilt/'model.pkl')
    assert json.loads((root/'completed.json').read_text())['baseline_status_counts']['retrain_incompatible'] == 1
    assert fingerprints(Path(cohort['data']['target_root'])) == before
    saved = fingerprints(rebuilt)
    monkeypatch.setattr(cls, 'fit', lambda *a, **kw: pytest.fail('retrained replacement'))
    run_afm.launch(cohort)
    assert fingerprints(rebuilt) == saved
    assert fingerprints(Path(cohort['data']['target_root'])) == before


@pytest.mark.parametrize('message, expected', [
    ('Check failed: std::isalpha(header[1]): Invalid serialization file.', True),
    ('Invalid serialization header', True),
    ('If you are loading a serialized model (like pickle in Python) generated by an older version', True),
    ('feature_names mismatch: expected TA_F', False),
    ('CUDA driver version is insufficient for CUDA runtime version', False),
    ('CUDA out of memory\nStack trace:\nXGBoosterUnserializeFromBuffer serialization.cc', False),
])
def test_xgboost_error_subclass_distinguishes_snapshot_from_data_and_device_errors(message, expected):
    from xgboost.core import XGBoostError
    error = XGBoostError(message)
    assert isinstance(error, ValueError)
    assert lt.artifact_incompatibility(error) is expected
    assert not lt.artifact_incompatibility(ValueError(message))


def test_old_estimator_api_failure_is_detected_using_validation_features(cohort, monkeypatch):
    from fluxgapfill.models.models import RandomForest
    cohort['models'].append('rf')
    write_rf_checkpoint(cohort, 'A-01')
    write_rf_checkpoint(cohort, 'B-02')

    def incompatible_predict(self, x):
        assert 'FCH4' not in x
        raise AttributeError("'OldEstimator' object has no attribute 'monotonic_cst'")

    monkeypatch.setattr(RandomForest, 'predict', incompatible_predict)
    manifest = lt.prepare(cohort)
    assert all(manifest['baseline_plan'][f'{s}/meteorological/rf/1']['failed_phase'] == 'validation_predict'
               for s in cohort['data']['target_sites'])


@pytest.mark.parametrize('error', [ValueError('feature columns are wrong'),
                                 RuntimeError('CUDA out of memory'), EOFError('truncated pickle')])
def test_noncompatibility_failures_are_not_hidden_by_retraining(cohort, monkeypatch, error):
    cohort['models'].append('rf')
    path = write_rf_checkpoint(cohort, 'A-01')
    original = lt.load_pickle

    def fail(p):
        if Path(p) == path:
            raise error
        return original(p)

    monkeypatch.setattr(lt, 'load_pickle', fail)
    with pytest.raises(type(error), match=str(error)):
        lt.prepare(cohort)


def test_sequence_load_failure_never_automatically_retrains_existing_weights(cohort, monkeypatch):
    original = lt.load_pickle

    def fail(path):
        if '/bert/' in Path(path).as_posix():
            raise AttributeError("'StandardScaler' object has no attribute 'old_version_attribute'")
        return original(path)

    monkeypatch.setattr(lt, 'load_pickle', fail)
    with pytest.raises(AttributeError, match='old_version_attribute'):
        lt.prepare(cohort)
