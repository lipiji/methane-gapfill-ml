"""Scientific integrity tests for the independent AFM runner."""
import copy
import json
import pickle
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from fluxgapfill.experiments.config import DEFAULTS, MET, load_config, validate
from fluxgapfill.experiments.data import canonical_frame, load_site, prepare_inventory, read_raw
from fluxgapfill.experiments.evaluation import FACTOR, block_quantile, calibrate, holm, scene_metrics
from fluxgapfill.experiments.io import atomic_frame, atomic_json
from fluxgapfill.experiments.network import (create_model, forward_batch, load_encoder, load_torch,
                                              model_spec, restore_model, train_encoder, window_arguments)
from fluxgapfill.experiments.scenes import TrainingSampler, build_input, make_scenes
from fluxgapfill.models.transformer import FluxBERT, FluxGPT, _SeqEncoderModule


def small_config(tmp_path):
    c = copy.deepcopy(DEFAULTS)
    c.update(run_id='test', publication=False, features=['met_time_v2'], seeds=[11],
             models=['linear', 'bert_scratch'])
    c['data'].update(target_root=str(tmp_path/'raw'), output_root=str(tmp_path/'runs'),
                     target_sites=['T-01'], excluded_source_sites=['T-01'], source_min_fit_observations=2)
    c['scenes'].update(window=24, gaps=[1, 6, 18], max_gaps=4, min_summary_gaps=2, realistic_fractions=[])
    c['network'].update(d_model=12, heads=2, layers=1, feedforward=24, dropout=.1, time_frequencies=2)
    c['training'].update(source_steps=4, target_steps=4, long_steps=8, joint_steps=8,
                         batch_size=2, accumulate=1, validate_every=2, checkpoint_every=2,
                         train_windows=10, xgb_trials=1, validation_gaps=2)
    c['evaluation'].update(bootstrap=20)
    c['execution'].update(device='cpu', threads=1)
    return c


def raw_frame(n=1200):
    rng = np.random.default_rng(123)
    t = pd.date_range('2020-01-01 00:30', periods=n, freq='30min')
    f = pd.DataFrame({'TIMESTAMP_END': t.strftime('%Y%m%d%H%M').astype('int64'),
                      'FCH4': 4+np.sin(np.arange(n)/10)+rng.normal(0, .1, n)})
    for j, col in enumerate(MET):
        f[col] = j+np.cos(np.arange(n)/(20+j))
    f.loc[np.arange(n) % 13 == 0, 'FCH4'] = np.nan
    return f


@pytest.fixture
def fixture_site(tmp_path):
    c = small_config(tmp_path)
    path = Path(c['data']['target_root'])/'T-01'/'raw.csv'
    path.parent.mkdir(parents=True)
    raw_frame().to_csv(path, index=False)
    root = tmp_path/'prepared'
    prepare_inventory(c, root)
    site = load_site(root, 'T-01', 'met_time_v2', c, 11)
    records, _ = make_scenes(site, 11, c)
    return c, root, site, records


def test_hidden_truth_is_not_model_input(fixture_site):
    c, root, site, records = fixture_site
    r = next(r for r in records if r['gap_steps'] == 6)
    before = build_input(site, r)
    site.y[r['start']:r['stop']] = 1e12
    after = build_input(site, r)
    np.testing.assert_array_equal(before.tensor(), after.tensor())
    assert not after.observed[after.query].any()
    assert np.all(after.visible_y[after.query] == 0)
    assert len(after.x) == c['scenes']['window']
    assert np.all(np.diff(after.timestamps) == np.timedelta64(30, 'm'))


def test_joint_masks_hide_other_simulated_gaps(fixture_site):
    _, _, site, records = fixture_site
    r = copy.deepcopy(next(r for r in records if r['gap_steps'] == 6))
    other = r['window_start']+2
    site.y[other:other+2] = 999.
    r['joint_intervals'] = [[other, other+2]]
    inp = build_input(site, r)
    assert not inp.observed[2:4].any()
    assert not inp.query[2:4].any()


def test_pairing_split_boundaries_and_nonoverlap(fixture_site):
    c, _, site, records = fixture_site
    repeated, _ = make_scenes(site, 11, c)
    assert records == repeated
    for split in ['selection', 'calibration', 'test']:
        a, b = site.bounds[split]
        for gap in c['scenes']['gaps']:
            subset = [r for r in records if r['split'] == split and r['gap_steps'] == gap]
            covered = set()
            for r in subset:
                assert a <= r['window_start'] < r['window_stop'] <= b
                indices = set(range(r['start'], r['stop']))
                assert not covered & indices
                covered |= indices


def test_fit_only_preprocessing(fixture_site):
    c, root, before, _ = fixture_site
    frame = pd.read_parquet(root/'sites/T-01.parquet')
    start = before.bounds['selection'][0]
    frame.loc[start:, 'FCH4'] = 1e10
    frame.loc[start:, MET] = -1e8
    atomic_frame(frame, root/'sites/T-01.parquet')
    after = load_site(root, 'T-01', 'met_time_v2', c, 11)
    assert before.state == after.state
    np.testing.assert_array_equal(before.x[:start], after.x[:start])


def test_subsampled_labels_cannot_be_anchors(fixture_site):
    c, root, _, _ = fixture_site
    c['training']['fit_fraction'] = .25
    site = load_site(root, 'T-01', 'met_time_v2', c, 11)
    sampler = TrainingSampler([site], c, 123)
    for _ in range(20):
        inp, y, mask = sampler.sample()
        assert mask.sum() > 0
        assert not (mask & inp.observed).any()
    a, b = site.bounds['fit']
    assert np.isfinite(site.y[a:b]).sum() < np.isfinite(site.frame.FCH4.iloc[a:b]).sum()/2
    assert site.state['y_mean'] == pytest.approx(np.nanmean(site.y[a:b]))


@pytest.mark.parametrize('causal', [False, True], ids=['FluxBERT', 'FluxGPT'])
@pytest.mark.parametrize('joint', [False, True], ids=['target', 'joint'])
def test_resume_restores_optimizer_and_rng_exactly(fixture_site, tmp_path, causal, joint):
    c, _, site, records = fixture_site
    c['training']['accumulate'] = 2
    c['training']['joint_source_probability'] = .5
    source = copy.deepcopy(site)
    source.site = 'S-01'
    source.y += .5
    kwargs = {'causal': causal, 'joint_sources': [source] if joint else None}
    direct, resumed = tmp_path/'direct', tmp_path/'resumed'
    train_encoder([site], records, c, 11, direct, 4, **kwargs)
    train_encoder([site], records, c, 11, resumed, 4, stop_after=2, **kwargs)
    train_encoder([site], records, c, 11, resumed, 4, **kwargs)
    first, second = load_torch(direct/'last.pt'), load_torch(resumed/'last.pt')
    assert first['step'] == second['step'] == 4
    for key in first['model']:
        torch.testing.assert_close(first['model'][key], second['model'][key], rtol=0, atol=0)
    assert first['sampler_rng'] == second['sampler_rng']
    assert first['source_rng'] == second['source_rng']
    assert first['choice_rng'] == second['choice_rng']
    assert first['pool_counts'] == second['pool_counts']
    torch.testing.assert_close(first['optimizer'], second['optimizer'], rtol=0, atol=0)
    torch.testing.assert_close(first['torch_rng'], second['torch_rng'], rtol=0, atol=0)


def test_causal_attention_excludes_future_inputs(fixture_site):
    c, _, site, records = fixture_site
    model = create_model(site.x.shape[1], c, causal=True)
    assert type(model) is FluxGPT
    model.net_.eval()
    inp = build_input(site, records[0])
    with torch.inference_mode():
        before = forward_batch(model, [inp])
        inp.x[15:] += 100
        inp.visible_y[15:] += 100
        after = forward_batch(model, [inp])
    torch.testing.assert_close(before[:, :15], after[:, :15])


@pytest.mark.parametrize('causal', [False, True], ids=['FluxBERT', 'FluxGPT'])
def test_formal_window_architecture_forward_backward_on_cpu(tmp_path, causal):
    torch.set_num_threads(2)
    c = small_config(tmp_path)
    c['network'] = copy.deepcopy(DEFAULTS['network'])
    c['scenes']['window'] = 384
    model = create_model(16, c, causal)
    assert type(model) is (FluxGPT if causal else FluxBERT)
    assert type(model.net_) is _SeqEncoderModule
    static = torch.randn(2, 384, 16+2*c['network']['time_frequencies'])
    output = model.forward_windows(static, torch.zeros(2, 384), torch.zeros(2, 384, dtype=torch.bool))
    assert output.shape == (2, 384)
    output[:, 24:360].abs().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.net_.parameters())


@pytest.mark.parametrize('causal', [False, True], ids=['FluxBERT', 'FluxGPT'])
def test_original_time_encoding_mask_and_prediction_are_reused(fixture_site, causal):
    c, _, site, records = fixture_site
    model = create_model(site.x.shape[1], c, causal)
    inp = build_input(site, next(r for r in records if r['gap_steps'] == 6))
    # Compare the adapter input with the original gather/assemble path.
    steps = ((inp.timestamps-np.datetime64('2000-01-01T00:00'))/np.timedelta64(30, 'm')).astype('int64')
    original = model._gather_window(np.arange(len(steps))[None, :], steps, inp.x,
                                    inp.visible_y, inp.observed)
    adapted = model.window_arrays(*window_arguments([inp]))
    for expected, actual in zip(original, adapted):
        np.testing.assert_array_equal(expected, actual)
    model.net_.eval()
    with torch.inference_mode():
        expected = model.net_(model._assemble_input(*(torch.as_tensor(a) for a in original))).numpy()
    actual = model.predict_windows(*window_arguments([inp]))
    np.testing.assert_array_equal(expected, actual)
    # A missing/hidden target cannot leak through the new window API.
    inp.visible_y[~inp.observed] = np.nan
    np.testing.assert_array_equal(actual, model.predict_windows(*window_arguments([inp])))
    shifted = copy.deepcopy(inp)
    shifted.timestamps += np.timedelta64(365, 'D')
    np.testing.assert_array_equal(actual, model.predict_windows(*window_arguments([shifted])))


@pytest.mark.parametrize('causal', [False, True], ids=['FluxBERT', 'FluxGPT'])
def test_pretraining_weights_transfer_and_optimizer_restarts(fixture_site, tmp_path, monkeypatch, causal):
    c, _, site, records = fixture_site
    source, target = tmp_path/'source', tmp_path/'target'
    train_encoder([site], records, c, 11, source, 4, causal)
    source_state = load_torch(source/'best.pt')
    cls = FluxGPT if causal else FluxBERT
    original = cls.forward_windows
    first_forward = []

    def inspect(self, *args):
        if not first_forward:
            for key, expected in source_state['model'].items():
                torch.testing.assert_close(self.net_.state_dict()[key], expected, rtol=0, atol=0)
            first_forward.append(True)
        return original(self, *args)

    monkeypatch.setattr(cls, 'forward_windows', inspect)
    predictor = train_encoder([site], records, c, 11, target, 4, causal, initialize=source/'best.pt')
    assert first_forward and type(predictor.model) is cls
    last = load_torch(target/'last.pt')
    assert all(float(s['step']) == 4 for s in last['optimizer']['state'].values())
    loaded = load_encoder(target/'best.pt', site, c, causal)
    inputs = [build_input(site, records[0])]
    np.testing.assert_array_equal(predictor.predict(inputs), loaded.predict(inputs))


def test_checkpoint_cannot_switch_model_class_or_load_old_gap_encoder(tmp_path):
    c = small_config(tmp_path)
    bert = create_model(5, c)
    state = {'model': bert.net_.state_dict(), 'model_spec': model_spec(bert)}
    with pytest.raises(RuntimeError, match='implementation/configuration differs'):
        restore_model(create_model(5, c, causal=True), state)
    with pytest.raises(RuntimeError, match='implementation/configuration differs'):
        restore_model(bert, {'model': state['model']})


@pytest.mark.parametrize('cls', [FluxBERT, FluxGPT], ids=['FluxBERT', 'FluxGPT'])
def test_original_fit_predict_and_pickle_still_work(tmp_path, monkeypatch, cls):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    torch.set_num_threads(1)
    torch.manual_seed(11)
    frame = raw_frame(160)
    train = frame.iloc[:128].dropna(subset=['FCH4'])
    query = frame.iloc[128:].copy()
    model = cls(MET, seq_len=24, d_model=12, nhead=2, num_layers=1,
                dim_feedforward=24, n_time_freq=2, epochs=2, batch_size=8,
                max_windows_per_epoch=16)
    model.fit(train, train.FCH4)
    assert type(model.net_) is _SeqEncoderModule
    before = model.predict(query)
    assert before.shape == (len(query),) and np.isfinite(before).all()
    query['FCH4'] = 1e12
    np.testing.assert_array_equal(before, model.predict(query))
    np.testing.assert_allclose(before, model.predict(query.iloc[::-1])[::-1], rtol=1e-5, atol=1e-6)
    path = tmp_path/'model.pkl'
    model.save(path)
    with path.open('rb') as stream:
        restored = pickle.load(stream)
    np.testing.assert_array_equal(before, restored.predict(query))


def test_gpt_paired_contrast_uses_gpt_reference(tmp_path):
    from fluxgapfill.experiments.evaluation import paired_statistics
    c = small_config(tmp_path)
    pd.DataFrame([dict(site='T-01', role='target', lat=0., lon=0.)]).to_csv(tmp_path/'inventory.csv', index=False)
    common = dict(site='T-01', feature='met_time_v2', seed=11, scenario='fixed',
                  primary_eligible=True, gap_steps=6)
    metrics = pd.DataFrame([{**common, 'model': model, 'nmae': value}
                            for model, value in [('bert_pretrained', 100.), ('gpt_pretrained', 1.), ('gpt_scratch', 2.)]])
    contrasts = paired_statistics(metrics, c, tmp_path)
    gpt = contrasts[contrasts.family == 'F4_gpt_secondary']
    assert set(gpt.reference) == {'gpt_pretrained'}
    assert (gpt.delta_nmae == -1.).all()
    assert (gpt.planned_family_size == 2).all()


def test_source_inventory_excludes_target_neighbors_and_policy(tmp_path):
    c = small_config(tmp_path)
    c['models'] = ['bert_pretrained']
    folder = Path(c['data']['target_root'])/'T-01'
    folder.mkdir(parents=True)
    raw_frame().to_csv(folder/'raw.csv', index=False)
    archive = tmp_path/'archives'
    archive.mkdir()
    metadata = []
    for site, lon, policy in [('T-01', 0., 'CCBY4.0'), ('S-near', .01, 'CCBY4.0'),
                               ('S-far', 30., 'CCBY4.0'), ('S-restricted', 40., 'Restricted')]:
        metadata.append({'SITE_ID': site, 'LAT': 0., 'LON': lon, 'SITE_CLASSIFICATION': 'Fen', 'FLUXNET-CH4_DATA_POLICY': policy})
        with zipfile.ZipFile(archive/f'FLX_{site}_FLUXNET-CH4_2020-2020_1-1.zip', 'w') as z:
            z.writestr(f'FLX_{site}_HH_2020.csv', raw_frame().to_csv(index=False))
    meta = tmp_path/'metadata.csv'
    pd.DataFrame(metadata).to_csv(meta, index=False)
    c['data'].update(archive_root=str(archive), metadata_path=str(meta))
    roles = prepare_inventory(c, tmp_path/'out')
    assert roles == {'T-01': 'target', 'S-far': 'source'}
    inventory = pd.read_csv(tmp_path/'out/inventory.csv').set_index('site')
    # Target also has an explicitly excluded archive row; no source/target overlap.
    assert inventory.loc['S-near', 'reason'] == 'near_target'
    assert inventory.loc['S-restricted', 'reason'] == 'data_policy'


def prediction_fixture():
    rows = []
    for split in ['calibration', 'test']:
        for scene in range(5):
            for j in range(3):
                rows.append(dict(site='T-01', feature='met_time_v2', seed=11, model='linear', scenario='fixed',
                                 gap_steps=3, split=split, scene_id=f'{split}/{scene}', truth=float(j),
                                 prediction=float(j+scene+1), y_std=2.))
    return pd.DataFrame(rows)


def test_calibration_independent_of_test_values(tmp_path):
    c = small_config(tmp_path)
    pred = prediction_fixture()
    first = calibrate(pred, c, tmp_path/'a')
    pred.loc[pred.split == 'test', ['truth', 'prediction']] = [-99999, 123456]
    second = calibrate(pred, c, tmp_path/'b')
    pd.testing.assert_frame_equal(first, second)
    assert first.loc[first.coverage == .95, 'half_width'].isna().all()
    assert block_quantile([1, 2, 3, 4, 5], .5) == 3


def test_integral_requires_complete_truth():
    pred = prediction_fixture()
    pred.loc[0, 'truth'] = np.nan
    metrics = scene_metrics(pred)
    partial = metrics[metrics.scene_id == 'calibration/0'].iloc[0]
    complete = metrics[metrics.scene_id == 'calibration/1'].iloc[0]
    assert not partial.complete_truth and np.isnan(partial.complete_integrated_error)
    assert partial.observed_support_integrated_error == pytest.approx(2*FACTOR)
    assert complete.complete_integrated_error == pytest.approx(6*FACTOR)


def test_holm_preserves_missing_planned_comparisons():
    np.testing.assert_allclose(holm([.01, .02], family_size=6), [.06, .1])


def test_realistic_fraction_counts_only_newly_hidden_observations(fixture_site):
    c, _, site, _ = fixture_site
    c['scenes']['realistic_fractions'] = [.2]
    records, support = make_scenes(site, 11, c)
    for split in ['selection', 'calibration', 'test']:
        subset = [r for r in records if r['split'] == split and r['scenario'].startswith('realistic')]
        assert subset
        joint = subset[0]['joint_intervals']
        a, b = site.bounds[split]
        used = np.zeros(b-a, bool)
        for start, stop in joint:
            used[start-a:stop-a] = True
        expected = np.sum(used & np.isfinite(site.y[a:b]))/np.isfinite(site.y[a:b]).sum()
        row = next(r for r in support if r['split'] == split and r['scenario'].startswith('realistic'))
        assert row['achieved_fraction'] == pytest.approx(expected)
        assert expected >= .2


def test_spatial_clusters_preserve_nearby_sites(tmp_path):
    from fluxgapfill.experiments.evaluation import spatial_clusters
    c = small_config(tmp_path)
    pd.DataFrame([dict(site='A', role='target', lat=0., lon=0.),
                  dict(site='B', role='target', lat=0., lon=.1),
                  dict(site='C', role='target', lat=0., lon=10.)]).to_csv(tmp_path/'inventory.csv', index=False)
    groups, complete = spatial_clusters(tmp_path, c)
    assert complete and groups['A'] == groups['B'] and groups['A'] != groups['C']


def test_optional_dependency_failure_is_explicit(tmp_path, monkeypatch):
    from fluxgapfill.experiments.baselines import preflight_optional
    c = small_config(tmp_path)
    c['models'] = ['saits']
    monkeypatch.setattr('importlib.util.find_spec', lambda _: None)
    with pytest.raises(RuntimeError, match='No substitute'):
        preflight_optional(c)


def test_config_rejects_typos_and_publication_truncation(tmp_path):
    path = tmp_path/'config.json'
    path.write_text(json.dumps({'training': {'source_step': 2}}))
    with pytest.raises(ValueError, match='Unknown configuration'):
        load_config(path)
    c = small_config(tmp_path)
    c['publication'], c['data']['max_rows'] = True, 100
    with pytest.raises(ValueError, match='truncate'):
        validate(c)


def test_timestamp_duplicates_rejected(tmp_path):
    frame = raw_frame()
    frame.loc[2, 'TIMESTAMP_END'] = frame.loc[1, 'TIMESTAMP_END']
    path = tmp_path/'raw.csv'
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match='Duplicate'):
        read_raw(path)


def test_manifest_rejects_changed_data_and_code(fixture_site, monkeypatch):
    from fluxgapfill.experiments import runner
    c, _, _, _ = fixture_site
    runner.prepare(c)
    runner.check_manifest(c)
    monkeypatch.setattr(runner, 'code_hash', lambda: 'modified')
    with pytest.raises(RuntimeError, match='code changed'):
        runner.check_manifest(c)
    monkeypatch.undo()
    raw = Path(c['data']['target_root'])/'T-01/raw.csv'
    with raw.open('a') as f:
        f.write('\n')
    with pytest.raises(RuntimeError, match='Input data changed'):
        runner.check_manifest(c)


def test_small_end_to_end_uses_only_manifest_tasks(fixture_site):
    from fluxgapfill.experiments import runner
    from fluxgapfill.experiments.report import report
    c, _, _, _ = fixture_site
    c['models'].append('gpt_scratch')
    runner.prepare(c)
    runner.train(c)
    # A stale artifact must not be loaded by inference.
    stale = runner.root_for(c)/'tasks/stale'
    stale.mkdir(parents=True)
    (stale/'model.joblib').write_bytes(b'not a model')
    runner.predict(c)
    runner.score(c)
    report(c)
    pred = runner.read_predictions(c)
    assert set(pred.model) == set(c['models'])
    assert (runner.root_for(c)/'figures/F01_gap_support.pdf').exists()
    # Completed task reuse is allowed only while its content hash matches.
    assert runner.completed(runner.root_for(c)/'tasks/T-01__met_time_v2__11__linear')
