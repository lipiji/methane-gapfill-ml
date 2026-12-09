import json
from pathlib import Path
import pytest

import run_afm
from fluxgapfill.experiments import runner
from fluxgapfill.experiments.io import code_hash, digest
from fluxgapfill.experiments.config import load_config


def test_metadata_detection_is_unambiguous(tmp_path):
    one = tmp_path/'FLX_AA-Flx_CH4-META_one.csv'
    one.touch()
    assert run_afm.find_metadata(tmp_path) == one
    (tmp_path/'FLX_AA-Flx_CH4-META_two.csv').touch()
    with pytest.raises(ValueError, match='--metadata-path'):
        run_afm.find_metadata(tmp_path)


def test_defaults_and_compatible_run_reuse(tmp_path, monkeypatch):
    monkeypatch.chdir(run_afm.PROJECT)
    meta = tmp_path/'metadata.csv'
    meta.touch()
    args = run_afm.parse_args(['--protocol', 'external', '--smoke', '--data-dir', str(tmp_path), '--metadata-path', str(meta),
                              '--output-root', str(tmp_path/'outputs')])
    c = run_afm.configuration(args)
    assert not c['publication'] and c['execution']['device'] == 'cpu'
    assert {'bert_scratch', 'bert_pretrained', 'gpt_scratch', 'gpt_pretrained'} <= set(c['models'])
    assert Path(c['data']['metadata_path']) == meta
    root = runner.root_for(c)
    root.mkdir(parents=True)
    manifest = root/'manifest.json'
    manifest.write_text(json.dumps({'config_sha256': digest(c), 'code_sha256': code_hash()}))
    assert run_afm.configuration(args) == c
    manifest.write_text(json.dumps({'config_sha256': digest(c), 'code_sha256': 'earlier_code'}))
    changed = run_afm.configuration(args)
    assert changed['run_id'] != c['run_id']
    assert run_afm.configuration(args)['run_id'] == changed['run_id']
    assert manifest.exists()  # previous results are preserved


def test_relative_layout_moves_with_project_and_ignores_launch_directory(tmp_path, monkeypatch):
    config = run_afm.PROJECT/'configs/afm/smoke.json'
    monkeypatch.setattr(run_afm, 'DATA_DIR', 'data/FLUXNET_CH4')
    monkeypatch.setattr(run_afm, 'METADATA_PATH', '')
    monkeypatch.delenv('AFM_ARCHIVE_ROOT', raising=False)
    monkeypatch.delenv('AFM_METADATA_PATH', raising=False)
    elsewhere = tmp_path/'unrelated_working_directory'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    for name in ['local_checkout', 'server_checkout']:
        project = tmp_path/name
        archive = project/'data/FLUXNET_CH4'
        archive.mkdir(parents=True)
        metadata = archive/'FLX_AA-Flx_CH4-META_example.csv'
        metadata.touch()
        monkeypatch.setattr(run_afm, 'PROJECT', project)
        c = run_afm.configuration(run_afm.parse_args(['--protocol', 'external', '--config', str(config)]))
        assert Path(c['data']['archive_root']) == archive
        assert Path(c['data']['metadata_path']) == metadata
        assert Path(c['data']['target_root']) == project/'data'
        assert Path(c['data']['output_root']) == project/'data/afm_runs'


def test_step_config_finds_relative_data_without_environment_variables(tmp_path, monkeypatch):
    config = run_afm.PROJECT/'configs/afm/main.json'
    monkeypatch.delenv('AFM_ARCHIVE_ROOT', raising=False)
    monkeypatch.delenv('AFM_METADATA_PATH', raising=False)
    archive = tmp_path/'data/FLUXNET_CH4'
    archive.mkdir(parents=True)
    metadata = archive/'metadata.csv'
    metadata.touch()
    monkeypatch.chdir(tmp_path)
    c = load_config(config)
    assert Path(c['data']['archive_root']) == archive
    assert Path(c['data']['metadata_path']) == metadata


def test_explicit_paths_override_environment_and_relative_defaults(tmp_path, monkeypatch):
    config = run_afm.PROJECT/'configs/afm/main.json'
    environment = tmp_path/'environment_archives'
    explicit = tmp_path/'explicit_archives'
    for directory in [environment, explicit]:
        directory.mkdir()
        (directory/'metadata.csv').touch()
    monkeypatch.setenv('AFM_ARCHIVE_ROOT', str(environment))
    monkeypatch.setenv('AFM_METADATA_PATH', str(environment/'metadata.csv'))
    c = load_config(config)
    assert Path(c['data']['archive_root']) == environment
    assert Path(c['data']['metadata_path']) == environment/'metadata.csv'
    c = load_config(config, {'data': {'archive_root': str(explicit), 'metadata_path': None}})
    assert Path(c['data']['archive_root']) == explicit
    assert Path(c['data']['metadata_path']) == explicit/'metadata.csv'


@pytest.mark.parametrize('model', ['bert_scratch', 'gpt_scratch'])
def test_one_command_records_protocol_before_training(tmp_path, monkeypatch, model):
    from fluxgapfill.experiments import baselines, network, report
    c = {'run_id': 'single', 'publication': True, 'models': [model],
         'execution': {'device': 'cuda'}, 'data': {'output_root': str(tmp_path)}}
    calls = []
    monkeypatch.setattr(baselines, 'preflight_optional', lambda _: calls.append('dependencies'))
    monkeypatch.setattr(network, 'resolve_device', lambda _: calls.append('device'))
    for name in ['prepare', 'freeze', 'train', 'predict', 'score']:
        monkeypatch.setattr(runner, name, lambda _, name=name: calls.append(name))
    monkeypatch.setattr(report, 'report', lambda _: calls.append('report'))
    root = run_afm.launch(c)
    assert calls == ['dependencies', 'device', 'prepare', 'freeze', 'train', 'predict', 'score', 'report']
    assert not (root/'.lock').exists()
    assert '[7/7]' in (root/'run.log').read_text(encoding='utf-8')


def test_failed_training_does_not_evaluate_and_releases_lock(tmp_path, monkeypatch):
    from fluxgapfill.experiments import baselines, report
    c = {'run_id': 'failure', 'publication': False, 'models': ['linear'],
         'execution': {'device': 'cpu'}, 'data': {'output_root': str(tmp_path)}}
    calls = []
    monkeypatch.setattr(baselines, 'preflight_optional', lambda _: None)
    for name in ['prepare', 'freeze', 'predict', 'score']:
        monkeypatch.setattr(runner, name, lambda _, name=name: calls.append(name))
    monkeypatch.setattr(report, 'report', lambda _: calls.append('report'))

    def fail(_):
        raise RuntimeError('training interrupted')

    monkeypatch.setattr(runner, 'train', fail)
    with pytest.raises(RuntimeError, match='training interrupted'):
        run_afm.launch(c)
    assert calls == ['prepare', 'freeze']
    root = runner.root_for(c)
    assert not (root/'.lock').exists()
    assert 'training interrupted' in (root/'failures.jsonl').read_text(encoding='utf-8')
