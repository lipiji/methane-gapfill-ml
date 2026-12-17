"""Strict, portable configuration with relative-file inheritance."""
import copy
import json
import os
import re
from pathlib import Path

TARGETS = ['US-Uaf', 'US-Los', 'SE-Deg', 'FI-Sii', 'US-Twt', 'FI-Si2',
           'CA-SCB', 'NZ-Kop', 'FI-Lom', 'JP-Mse', 'JP-BBY', 'BR-Npw',
           'US-Tw4', 'US-WPT', 'US-Myb', 'US-Tw1', 'US-OWC']
MET = ['TA_F', 'SW_IN_F', 'VPD_F', 'WS_F', 'PA_F']
BASELINE_MET = ['TA_F', 'SW_IN_F', 'WS_F', 'PA_F']
FEATURE_GROUPS = {'met_time_v2', 'soil_hydro_v2', 'baseline', 'baseline_soil_hydro'}
SOIL_FEATURE_GROUPS = {'soil_hydro_v2', 'baseline_soil_hydro'}
UNMANAGED_WETLAND_CLASSES = ['Bog', 'Fen', 'Marsh', 'Swamp',
                             'Wet tundra', 'Salt marsh', 'Mangrove', 'MANGROVE']
MODELS = ['linear', 'xgb', 'xgb_anchor', 'rf', 'rf_anchor', 'mlp',
          'xgb_anchor_zeroshot_cal', 'rf_anchor_zeroshot_cal',
          'xgb_anchor_pooled', 'rf_anchor_pooled',
          'saits', 'mds',
          'bilstm_scratch', 'bilstm_pretrained', 'bilstm_zeroshot_cal',
          'bert_scratch', 'bert_pretrained', 'bert_scratch_long', 'bert_joint',
          'bert_zeroshot', 'bert_zeroshot_cal',
          'gpt_scratch', 'gpt_pretrained',
          'causal_scratch', 'causal_pretrained']
DEFAULTS = {
    'run_id': 'afm_main', 'publication': True,
    'data': {'target_root': 'data', 'archive_root': None, 'metadata_path': None,
             'output_root': 'data/afm_runs', 'feature_map': None, 'source_run_id': None,
             'target_sites': TARGETS, 'excluded_source_sites': TARGETS,
             'source_sites': [], 'source_limit': None, 'source_distance_km': 50.,
             'source_classes': ['Bog', 'Fen', 'Marsh', 'Swamp', 'Rice',
                                'Wet tundra', 'Salt marsh', 'Mangrove', 'MANGROVE'],
             'source_min_fit_observations': 2000, 'max_rows': None},
    'split': {'fit': .6, 'selection': .15, 'calibration': .1, 'test': .15},
    'features': ['met_time_v2', 'soil_hydro_v2'],
    'seeds': [101, 202, 303],
    'models': ['linear', 'mds', 'xgb', 'xgb_anchor', 'saits',
               'bert_scratch', 'bert_pretrained', 'gpt_scratch', 'gpt_pretrained'],
    'scenes': {'window': 384, 'gaps': [1, 12, 48, 144, 336], 'max_gaps': 32,
               'truth_fraction': .25, 'min_summary_gaps': 5,
               'realistic_fractions': [.1, .3]},
    'network': {'d_model': 96, 'heads': 4, 'layers': 3, 'feedforward': 192,
                'dropout': .1, 'time_frequencies': 6,
                'norm_first': False, 'activation': 'relu'},
    'training': {'source_steps': 4000, 'target_steps': 1000, 'long_steps': 5000,
                 'joint_steps': 5000, 'joint_source_probability': .8,
                 'batch_size': 4, 'accumulate': 4, 'lr': .0005,
                 'weight_decay': .01, 'validate_every': 100,
                 'checkpoint_every': 100, 'fit_fraction': 1.,
                 'fit_sampling': 'uniform_days',
                 'lr_schedule': 'constant', 'warmup_steps': 0, 'min_lr_ratio': .05,
                 'patience_validations': None, 'min_steps': 0, 'amp': False,
                 'keep_resume_checkpoint': True,
                 'train_windows': 1500, 'xgb_trials': 12,
                 'saits_epochs': 20, 'saits_patience': 4, 'validation_gaps': 8},
    'evaluation': {'coverages': [.5, .8, .9, .95], 'bootstrap': 5000,
                   'min_calibration_blocks': 20, 'spatial_cluster_km': 50.},
    'execution': {'device': 'cuda', 'threads': 4, 'rscript': 'Rscript'}
}


def merge(base, update, where=''):
    result = copy.deepcopy(base)
    for key, value in update.items():
        if key not in result:
            raise ValueError(f'Unknown configuration field: {where}{key}')
        if isinstance(result[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f'{where}{key} must be an object')
            result[key] = merge(result[key], value, f'{where}{key}.')
        else:
            result[key] = value
    return result


def find_metadata(directory):
    directory = Path(directory)
    candidates = sorted(directory.glob('FLX_*_CH4-META_*.csv'))
    if not candidates and (directory/'metadata.csv').is_file():
        candidates = [directory/'metadata.csv']
    if len(candidates) != 1:
        raise ValueError(f'{directory} 中找到 {len(candidates)} 份元数据；请用 --metadata-path 指定那一份 CSV。')
    return candidates[0]


def load_config(path, overrides=None, base_dir=None):
    def read(p, seen):
        p = Path(p).resolve()
        if p in seen:
            raise ValueError(f'Configuration inheritance cycle: {p}')
        obj = json.loads(p.read_text(encoding='utf-8-sig'))
        parent = obj.pop('extends', None)
        base = read(p.parent / parent, seen | {p}) if parent else DEFAULTS
        return merge(base, obj)
    c = read(path, set())
    # CLI > environment > JSON. Relative defaults work without environment setup.
    for key, variable in [('archive_root', 'AFM_ARCHIVE_ROOT'), ('metadata_path', 'AFM_METADATA_PATH')]:
        if os.environ.get(variable):
            c['data'][key] = os.environ[variable]
    if overrides:
        c = merge(c, overrides)
    base_dir = Path(base_dir).resolve() if base_dir is not None else Path.cwd()
    for key in ['target_root', 'archive_root', 'metadata_path', 'output_root', 'feature_map']:
        v = c['data'][key]
        if v:
            v = os.path.expandvars(v)
            if '$' in v or re.search(r'%\w+%', v):
                raise ValueError(f'Unresolved environment variable in data.{key}: {v}')
            c['data'][key] = str((base_dir / Path(v).expanduser()).resolve())
    directory = c['data']['archive_root']
    if directory and Path(directory).is_dir() and not c['data']['metadata_path']:
        c['data']['metadata_path'] = str(find_metadata(directory))
    validate(c)
    return c


def validate(c):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', c['run_id']):
        raise ValueError('run_id must be a simple name, not a path')
    if any(v <= 0 for v in c['split'].values()) or abs(sum(c['split'].values()) - 1) > 1e-9:
        raise ValueError('Positive split fractions must sum to 1')
    for key in ['models', 'features', 'seeds']:
        if not c[key] or len(c[key]) != len(set(c[key])):
            raise ValueError(f'{key} must be nonempty and unique')
    if set(c['models']) - set(MODELS):
        raise ValueError(f'Unsupported models: {set(c["models"]) - set(MODELS)}')
    if set(c['features']) - FEATURE_GROUPS:
        raise ValueError('Unknown feature group')
    if any(f in SOIL_FEATURE_GROUPS for f in c['features']) and not c['data']['feature_map']:
        raise ValueError('Soil/hydrology feature group requires a reviewed data.feature_map CSV')
    if c['data']['source_run_id'] is not None and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', c['data']['source_run_id']):
        raise ValueError('data.source_run_id must be a simple run ID, not a path')
    s = c['scenes']
    if s['window'] < 4 or not s['gaps'] or any(not isinstance(x, int) or x < 1 or x >= s['window'] for x in s['gaps']):
        raise ValueError('Every positive integer gap must be smaller than the window')
    if len(set(s['gaps'])) != len(s['gaps']) or not 0 < s['truth_fraction'] <= 1:
        raise ValueError('Invalid gaps/truth_fraction')
    if any(not 0 < f < 1 for f in s['realistic_fractions']):
        raise ValueError('realistic_fractions must lie in (0,1)')
    if c['network']['d_model'] % c['network']['heads']:
        raise ValueError('d_model must be divisible by heads')
    if not isinstance(c['network']['norm_first'], bool):
        raise ValueError('network.norm_first must be a boolean')
    if c['network']['activation'] not in {'relu', 'gelu'}:
        raise ValueError('network.activation must be relu or gelu')
    for key in ['window', 'max_gaps', 'min_summary_gaps']:
        if not isinstance(s[key], int) or s[key] < 1:
            raise ValueError(f'scenes.{key} must be a positive integer')
    for key in ['bootstrap', 'min_calibration_blocks']:
        if not isinstance(c['evaluation'][key], int) or c['evaluation'][key] < 1:
            raise ValueError(f'evaluation.{key} must be a positive integer')
    if c['evaluation']['spatial_cluster_km'] <= 0:
        raise ValueError('spatial_cluster_km must be positive')
    for key in ['source_steps', 'target_steps', 'long_steps', 'joint_steps', 'batch_size',
                'accumulate', 'validate_every', 'checkpoint_every', 'train_windows', 'xgb_trials',
                'saits_epochs', 'saits_patience', 'validation_gaps']:
        if not isinstance(c['training'][key], int) or c['training'][key] < 1:
            raise ValueError(f'training.{key} must be a positive integer')
    if any(not isinstance(seed, int) or seed < 0 or seed >= 2**32 for seed in c['seeds']):
        raise ValueError('seeds must be unsigned 32-bit integers')
    if c['execution']['threads'] < 1:
        raise ValueError('execution.threads must be positive')
    if 'bert_scratch_long' in c['models'] and c['training']['long_steps'] != c['training']['source_steps']+c['training']['target_steps']:
        raise ValueError('Matched-compute control requires long_steps = source_steps + target_steps')
    if not 0 < c['training']['fit_fraction'] <= 1:
        raise ValueError('fit_fraction must lie in (0,1]')
    if c['training']['fit_sampling'] not in {'uniform_days', 'stratified_observed_days'}:
        raise ValueError('training.fit_sampling must be uniform_days or stratified_observed_days')
    if c['training']['lr_schedule'] not in {'constant', 'warmup_cosine'}:
        raise ValueError('training.lr_schedule must be constant or warmup_cosine')
    if not isinstance(c['training']['warmup_steps'], int) or c['training']['warmup_steps'] < 0:
        raise ValueError('training.warmup_steps must be a non-negative integer')
    if not 0 < c['training']['min_lr_ratio'] <= 1:
        raise ValueError('training.min_lr_ratio must lie in (0,1]')
    if c['training']['patience_validations'] is not None and (
            not isinstance(c['training']['patience_validations'], int) or c['training']['patience_validations'] < 1):
        raise ValueError('training.patience_validations must be a positive integer or None')
    if not isinstance(c['training']['min_steps'], int) or c['training']['min_steps'] < 0:
        raise ValueError('training.min_steps must be a non-negative integer')
    if not isinstance(c['training']['amp'], bool):
        raise ValueError('training.amp must be a boolean')
    if not isinstance(c['training']['keep_resume_checkpoint'], bool):
        raise ValueError('training.keep_resume_checkpoint must be a boolean')
    if not 0 < c['training']['joint_source_probability'] < 1:
        raise ValueError('joint_source_probability must lie in (0,1)')
    if c['publication'] and (c['data']['max_rows'] or c['data']['source_limit']):
        raise ValueError('Publication runs cannot truncate rows or use a smoke source limit')
    if not c['data']['target_sites'] or len(set(c['data']['target_sites'])) != len(c['data']['target_sites']):
        raise ValueError('target_sites must be nonempty and unique')
    if not set(c['data']['target_sites']) <= set(c['data']['excluded_source_sites']):
        raise ValueError('Every target must be excluded from the source pool')
    if set(c['data']['source_sites']) & set(c['data']['excluded_source_sites']):
        raise ValueError('Source/target overlap')
    if any(not 0 < q < 1 for q in c['evaluation']['coverages']):
        raise ValueError('Invalid nominal coverage')


def needs_source(c):
    return any(m.endswith('pretrained') or m in {
        'bert_joint', 'bert_zeroshot', 'bert_zeroshot_cal',
        'bilstm_zeroshot_cal',
        'xgb_anchor_zeroshot_cal', 'rf_anchor_zeroshot_cal',
        'xgb_anchor_pooled', 'rf_anchor_pooled',
    } for m in c['models'])


def is_causal_model(name):
    # causal_* remains an alias for older AFM configuration files.
    return name.startswith(('gpt_', 'causal_'))


def encoder_backbone(name):
    if name.startswith('bilstm_'):
        return 'bilstm'
    if is_causal_model(name):
        return 'causal'
    return 'bidirectional'
