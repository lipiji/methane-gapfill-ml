"""AFM training adapter for the project's existing FluxBERT and FluxGPT."""
from contextlib import nullcontext
import math
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

from fluxgapfill.models.transformer import FluxBERT, FluxBiLSTM, FluxGPT

from .io import atomic_frame, atomic_json, file_hash, seed_for
from .scenes import TrainingSampler, build_input, truth


def create_model(n_features, c, causal=False, backbone=None):
    """Instantiate the original model class; no AFM-specific neural network."""
    cfg = c['network']
    if backbone is None:
        backbone = 'causal' if causal else 'bidirectional'
    if backbone == 'bilstm':
        cls = FluxBiLSTM
    elif backbone == 'causal':
        cls = FluxGPT
    else:
        cls = FluxBERT
    model = cls(predictor_subset=[], seq_len=c['scenes']['window'],
                d_model=cfg['d_model'], nhead=cfg['heads'], num_layers=cfg['layers'],
                dim_feedforward=cfg['feedforward'], dropout=cfg['dropout'],
                n_time_freq=cfg['time_frequencies'], batch_size=c['training']['batch_size'],
                lr=c['training']['lr'], weight_decay=c['training']['weight_decay'],
                norm_first=cfg.get('norm_first', False),
                activation=cfg.get('activation', 'relu'))
    return model.initialize_network(n_features, resolve_device(c))


def model_spec(model):
    return {'implementation': f'{type(model).__module__}.{type(model).__name__}',
            'network': f'{type(model.net_).__module__}.{type(model.net_).__name__}',
            'input_layout': 'drivers_relative_time_fch4_observed_v1',
            'input_dim': model.net_.input_proj[0].in_features,
            **{key: getattr(model, key) for key in ['seq_len', 'd_model', 'nhead', 'num_layers',
                                                   'dim_feedforward', 'dropout', 'n_time_freq',
                                                   'causal', 'norm_first', 'activation']}}


def restore_model(model, state):
    if state.get('model_spec') != model_spec(model):
        raise RuntimeError('Checkpoint model implementation/configuration differs. '
                           'Use a matching FluxBERT/FluxGPT checkpoint from this AFM protocol.')
    model.net_.load_state_dict(state['model'])


def window_arguments(inputs):
    return tuple(np.stack([getattr(i, key) for i in inputs])
                 for key in ['x', 'visible_y', 'observed', 'timestamps'])


def forward_batch(model, inputs):
    arrays = model.window_arrays(*window_arguments(inputs))
    device = next(model.net_.parameters()).device
    nb = device.type == 'cuda'
    static, values, flags = (torch.as_tensor(a).to(device, non_blocking=nb) for a in arrays)
    return model.forward_windows(static, values, flags.bool())


def resolve_device(c):
    device = torch.device(c['execution']['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable. Install a CUDA-enabled PyTorch on the GPU server; CPU smoke requires --device cpu.')
    if c['publication'] and device.type != 'cuda':
        raise ValueError('Publication sequence training requires CUDA; use publication=false for CPU validation')
    torch.set_num_threads(c['execution']['threads'])
    return device


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def load_torch(path):
    # Only load checkpoints created in the fingerprinted run directory.
    return torch.load(path, map_location='cpu', weights_only=False)


def validation_rows(sites, records, c):
    by_site = {s.site: s for s in sites}
    counts, rows = {}, []
    for r in records:
        if r['site'] not in by_site or r['split'] != 'selection' or r['scenario'] != 'fixed':
            continue
        key = (r['site'], r['gap_steps'])
        counts[key] = counts.get(key, 0)+1
        if counts[key] <= c['training']['validation_gaps']:
            rows.append((by_site[r['site']], r))
    if not rows:
        raise ValueError('No eligible selection scenes; cannot choose a checkpoint')
    missing = set(by_site) - {s.site for s, _ in rows}
    if missing:
        raise ValueError(f'Sites without selection support: {sorted(missing)}')
    return rows


def prepare_validation_batches(rows, batch_size):
    """Precompute validation inputs and ground truth once per training run."""
    batches = []
    for start in range(0, len(rows), batch_size):
        subset = rows[start:start+batch_size]
        inputs = [build_input(s, r) for s, r in subset]
        truths = [truth(s, r) for s, r in subset]
        batches.append((subset, inputs, truths))
    return batches


def validation_score(model, rows, device, batch_size, precomputed=None, amp_dtype=None):
    model.net_.eval()
    errors = []
    batches = precomputed if precomputed is not None else prepare_validation_batches(rows, batch_size)
    use_amp = amp_dtype is not None and torch.device(device).type == 'cuda'
    ctx = torch.amp.autocast('cuda', dtype=amp_dtype) if use_amp else nullcontext()
    with torch.inference_mode(), ctx:
        for subset, inputs, truths in batches:
            outputs = model.predict_windows(*window_arguments(inputs))
            for (s, r), inp, y, output in zip(subset, inputs, truths, outputs):
                good = np.isfinite(y)
                pred = output[inp.query]
                errors.append((s.site, r['gap_steps'], float(np.mean(np.abs(pred[good]-(y[good]-inp.y_mean)/inp.y_std)))))
    # Equal gap and site weights; labels within a densely observed site do not dominate.
    frame = pd.DataFrame(errors, columns=['site', 'gap', 'mae'])
    return float(frame.groupby(['site', 'gap']).mae.mean().groupby('site').mean().mean())


def _build_scheduler(optimizer, cfg, total_steps):
    if cfg.get('lr_schedule', 'constant') == 'warmup_cosine':
        warmup = min(int(cfg.get('warmup_steps', 0)), max(0, total_steps - 1))
        min_ratio = float(cfg.get('min_lr_ratio', 0.05))
        decay_steps = max(1, total_steps - warmup)

        def lr_lambda(current_step):
            if warmup > 0 and current_step < warmup:
                return float(current_step + 1) / float(warmup + 1)
            progress = min(1.0, float(current_step - warmup) / float(decay_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=1.)


def compute_source_y_stats(sources):
    """Compute FCH4 normalization statistics strictly from source sites' fit splits."""
    fit_values = []
    site_means, site_stds = [], []
    for s in sources:
        a, b = s.bounds['fit']
        obs = s.y[a:b]
        obs = obs[np.isfinite(obs)]
        if len(obs):
            fit_values.append(obs)
            site_means.append(float(s.state['y_mean']))
            site_stds.append(float(s.state['y_std']))
    if not fit_values:
        raise ValueError('No observed source FCH4 values available for zero-shot scale')
    pooled = np.concatenate(fit_values)
    pooled_std = float(np.std(pooled))
    if pooled_std < 1e-8:
        raise ValueError('Source pool FCH4 has near-zero variance')
    return {
        'pooled_mean': float(np.mean(pooled)),
        'pooled_std': pooled_std,
        'site_mean_median': float(np.median(site_means)),
        'site_std_median': float(np.median(site_stds)),
        'n_source_sites': len(sources),
        'n_source_fit_obs': int(len(pooled)),
        'source_sites': sorted(s.site for s in sources),
    }


def train_encoder(sites, records, c, seed, directory, steps, causal=False,
                  initialize=None, joint_sources=None, stop_after=None, backbone=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = resolve_device(c)
    if backbone is None:
        backbone = 'causal' if causal else 'bidirectional'
    causal = (backbone == 'causal')
    init_seed = seed_for(seed, 'encoder_init', 'bilstm' if backbone == 'bilstm' else causal)
    torch.manual_seed(init_seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(init_seed)
        torch.cuda.reset_peak_memory_stats(device)
    # Disable benchmarking for reproducibility; enable TF32 on Ampere+ GPUs.
    torch.backends.cudnn.benchmark = False
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    flux_model = create_model(sites[0].x.shape[1], c, causal=causal, backbone=backbone)
    model = flux_model.net_
    spec = model_spec(flux_model)
    cfg = c['training']
    if device.type == 'cuda':
        try:
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                                          weight_decay=cfg['weight_decay'], fused=True)
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                                          weight_decay=cfg['weight_decay'])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                                      weight_decay=cfg['weight_decay'])
    scheduler = _build_scheduler(optimizer, cfg, steps)
    use_amp = bool(cfg.get('amp', False)) and device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp and amp_dtype == torch.float16)
    sampler = TrainingSampler(sites, c, seed_for(seed, 'fit_sampler'))
    source_sampler = TrainingSampler(joint_sources, c, seed_for(seed, 'joint_sampler')) if joint_sources else None
    choice_rng = np.random.default_rng(seed_for(seed, 'joint_choice'))
    rows = validation_rows(sites, records, c)
    val_batches = prepare_validation_batches(rows, cfg['batch_size'])
    best, best_state, history, step, previous_seconds = float('inf'), None, [], 0, 0.
    no_improve, stopped_early = 0, False
    pool_counts = {'primary_pool_microbatches': 0, 'joint_source_microbatches': 0}
    last = directory/'last.pt'
    if last.exists():
        state = load_torch(last)
        restore_model(flux_model, state)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        step, best, best_state, history = state['step'], state['best'], state['best_model'], state['history']
        previous_seconds = state['elapsed_seconds']
        pool_counts = state['pool_counts']
        no_improve = state.get('no_improve', 0)
        stopped_early = state.get('stopped_early', False)
        if state.get('scaler') is not None and scaler.is_enabled():
            scaler.load_state_dict(state['scaler'])
        sampler.rng.bit_generator.state = state['sampler_rng']
        choice_rng.bit_generator.state = state['choice_rng']
        if source_sampler:
            source_sampler.rng.bit_generator.state = state['source_rng']
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    elif initialize:
        restore_model(flux_model, load_torch(initialize))
    started = time.perf_counter()
    limit = min(steps, stop_after) if stop_after is not None else steps
    patience = cfg.get('patience_validations')
    min_steps = int(cfg.get('min_steps', 0))
    while step < limit and not stopped_early:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(cfg['accumulate']):
            selected = source_sampler if source_sampler and choice_rng.random() < cfg['joint_source_probability'] else sampler
            pool_counts['joint_source_microbatches' if selected is source_sampler else 'primary_pool_microbatches'] += 1
            inputs, y, mask = selected.batch_scenes(cfg['batch_size'])
            nb = device.type == 'cuda'
            y = torch.as_tensor(y).to(device, non_blocking=nb)
            mask = torch.as_tensor(mask).to(device, non_blocking=nb)
            ctx = torch.amp.autocast('cuda', dtype=amp_dtype) if use_amp else nullcontext()
            with ctx:
                output = forward_batch(flux_model, inputs)
                loss = flux_model.masked_loss(output, y, mask)
            scaled_loss = loss/cfg['accumulate']
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            losses.append(float(loss.detach().cpu()))
        step_lr = float(optimizer.param_groups[0]['lr'])
        stepped = True
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            stepped = scaler.get_scale() >= prev_scale
        else:
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        if stepped:
            scheduler.step()
        step += 1
        entry = {'step': step, 'fit_loss': float(np.mean(losses)), 'selection_loss': None,
                 'lr': step_lr,
                 'elapsed_seconds': previous_seconds+time.perf_counter()-started}
        if step % cfg['validate_every'] == 0 or step == steps:
            score = validation_score(flux_model, rows, device, cfg['batch_size'],
                                     precomputed=val_batches,
                                     amp_dtype=amp_dtype if use_amp else None)
            if not np.isfinite(score):
                raise RuntimeError(f'{directory.name}: non-finite selection NMAE at update {step}')
            entry['selection_loss'] = score
            if score < best:
                best = score
                no_improve = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_torch(directory/'best.pt', {'model': best_state, 'model_spec': spec,
                                               'step': step, 'selection_loss': best})
            else:
                no_improve += 1
            print(f'  {directory.name}: update {step}/{steps}, selection NMAE={score:.4f}', flush=True)
            if patience is not None and step >= min_steps and no_improve >= patience:
                stopped_early = True
                print(f'  {directory.name}: early stopping at update {step}/{steps} (best NMAE={best:.4f})', flush=True)
        entry['elapsed_seconds'] = previous_seconds+time.perf_counter()-started
        history.append(entry)
        if step % cfg['checkpoint_every'] == 0 or step == limit or stopped_early:
            save_torch(last, {'model': model.state_dict(), 'model_spec': spec, 'optimizer': optimizer.state_dict(),
                             'scheduler': scheduler.state_dict(), 'step': step, 'best': best,
                             'best_model': best_state, 'history': history,
                             'no_improve': no_improve, 'stopped_early': stopped_early,
                             'scaler': scaler.state_dict() if scaler.is_enabled() else None,
                             'elapsed_seconds': previous_seconds+time.perf_counter()-started,
                             'pool_counts': pool_counts,
                             'sampler_rng': sampler.rng.bit_generator.state,
                             'source_rng': source_sampler.rng.bit_generator.state if source_sampler else None,
                             'choice_rng': choice_rng.bit_generator.state,
                             'torch_rng': torch.get_rng_state(),
                             'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None})
            atomic_frame(pd.DataFrame(history), directory/'learning_curve.csv')
    if step < steps and not stopped_early:
        return None
    # Recreate the best artifact from last.pt if an interruption occurred between writes.
    validated = [h for h in history if h['selection_loss'] is not None]
    best_entry = min(validated, key=lambda h: h['selection_loss'])
    last_val_entry = validated[-1]
    save_torch(directory/'best.pt', {'model': best_state, 'model_spec': spec,
                                     'step': best_entry['step'], 'selection_loss': best})
    precision = str(amp_dtype).split('.')[-1] if use_amp else 'float32'
    atomic_json(directory/'training_summary.json', {
        'model_spec': spec, 'training_loss': 'masked_mse',
        'input_preprocessing': 'AFM fit-only per-site scaling; original relative-time encoding and masked FCH4 channels',
        'initialization_checkpoint_sha256': file_hash(initialize) if initialize else None,
        'effective_updates': step, 'max_steps': steps, 'best_step': best_entry['step'],
        'last_validation_step': last_val_entry['step'],
        'best_at_last_eval': bool(best_entry['step'] == last_val_entry['step']),
        'stopped_early': bool(stopped_early),
        'lr_schedule': cfg.get('lr_schedule', 'constant'),
        'effective_batch': cfg['batch_size']*cfg['accumulate'],
        'elapsed_seconds': history[-1]['elapsed_seconds'], 'best_selection_nmae': best,
        'last_selection_nmae': float(last_val_entry['selection_loss']),
        'device': str(device), 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
        'parameters': sum(p.numel() for p in model.parameters()), 'precision': precision,
        'amp': use_amp,
        'optimizer_reset_on_adaptation': bool(initialize), 'causal_attention': causal,
        'recursive_generation': False, **pool_counts})
    if not cfg.get('keep_resume_checkpoint', True) and last.exists():
        last.unlink()
    model.load_state_dict(best_state)
    model.eval()
    return EncoderPredictor(flux_model)


class EncoderPredictor:
    def __init__(self, model):
        self.model = model

    def predict(self, inputs):
        outputs = self.model.predict_windows(*window_arguments(inputs))
        return [o[i.query]*i.y_std+i.y_mean for o, i in zip(outputs, inputs)]


def load_encoder(path, site, c, causal=False, backbone=None):
    model = create_model(site.x.shape[1], c, causal=causal, backbone=backbone)
    restore_model(model, load_torch(path))
    return EncoderPredictor(model)
