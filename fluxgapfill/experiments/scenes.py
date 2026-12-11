"""Reproducible masks. Model inputs never contain the withheld target values."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

from .io import seed_for


@dataclass
class SceneInput:
    x: np.ndarray
    visible_y: np.ndarray  # standardized; absent values are zero
    observed: np.ndarray
    query: np.ndarray
    timestamps: np.ndarray
    drivers: np.ndarray  # original-unit Rg, VPD, Tair for the external MDS adapter
    y_mean: float
    y_std: float

    def tensor(self):
        return np.column_stack([self.x, self.visible_y, self.observed]).astype(np.float32)


def missing_lengths(y):
    """Exclude left/right censored natural missing runs."""
    missing = ~np.isfinite(y)
    edges = np.diff(np.r_[False, missing, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return ends[(starts > 0) & (ends < len(y))] - starts[(starts > 0) & (ends < len(y))]


def make_scenes(site, seed, c, splits=('selection', 'calibration', 'test')):
    cfg = c['scenes']
    window = cfg['window']
    records, support = [], []
    # Sampling decisions depend only on availability, never on flux magnitude.
    known = np.isfinite(site.y)
    count = np.r_[0, np.cumsum(known)]
    fit_a, fit_b = site.bounds['fit']
    empirical = missing_lengths(site.y[fit_a:fit_b])
    for split in splits:
        a, b = site.bounds[split]
        for gap in cfg['gaps']:
            rng = np.random.default_rng(seed_for(seed, site.site, split, gap, 'mask'))
            left = (window-gap)//2
            starts = np.arange(a+left, b-window+left+1)
            eligible = starts[(count[starts+gap]-count[starts]) >= np.ceil(gap*cfg['truth_fraction'])]
            used = np.zeros(b-a, bool)
            chosen = []
            for start in rng.permutation(eligible):
                if not used[start-a:start-a+gap].any():
                    chosen.append(int(start))
                    used[start-a:start-a+gap] = True
                    if len(chosen) == cfg['max_gaps']:
                        break
            for start in sorted(chosen):
                records.append(_record(site.site, seed, split, 'fixed', start, gap,
                                       start-left, window, int(count[start+gap]-count[start])))
            support.append({'site': site.site, 'seed': seed, 'split': split,
                            'scenario': 'fixed', 'gap_steps': gap, 'eligible_starts': len(eligible),
                            'selected_gaps': len(chosen), 'primary_eligible': len(chosen) >= cfg['min_summary_gaps']})
        for fraction in cfg['realistic_fractions']:
            # All sampled gaps are masked jointly, including gaps not chosen for scoring.
            scenario = f'realistic_{fraction:g}'
            rng = np.random.default_rng(seed_for(seed, site.site, split, scenario, 'mask'))
            used = np.zeros(b-a, bool)
            intervals, rejected = [], 0
            attempts = 0
            n_observed = int(known[a:b].sum())
            n_hidden = 0
            supported = bool(empirical.size and (empirical < window).any())
            while supported and n_observed and n_hidden/n_observed < fraction and attempts < 20*(b-a):
                attempts += 1
                gap = int(rng.choice(empirical))
                if gap >= window:
                    rejected += 1
                    continue  # report unsupported runs; do not truncate their length
                left = (window-gap)//2
                start = int(rng.integers(a+left, b-window+left+1))
                if used[start-a:start-a+gap].any():
                    continue
                intervals.append((start, gap))
                used[start-a:start-a+gap] = True
                n_hidden += int(count[start+gap]-count[start])
            candidates = [(start, gap) for start, gap in intervals
                          if count[start+gap]-count[start] >= np.ceil(gap*cfg['truth_fraction'])]
            if len(candidates) > cfg['max_gaps']:
                indices = rng.choice(len(candidates), cfg['max_gaps'], replace=False)
                candidates = [candidates[i] for i in indices]
            # Compact JSON-serializable list retained in every selected scene.
            joint = [[s, s+g] for s, g in intervals]
            for start, gap in sorted(candidates):
                r = _record(site.site, seed, split, scenario, start, gap,
                            start-(window-gap)//2, window, int(count[start+gap]-count[start]))
                r['joint_intervals'] = joint
                records.append(r)
            support.append({'site': site.site, 'seed': seed, 'split': split,
                            'scenario': scenario, 'gap_steps': 0, 'eligible_starts': len(candidates),
                            'selected_gaps': len(candidates), 'primary_eligible': False,
                            'requested_fraction': fraction, 'achieved_fraction': n_hidden/n_observed if n_observed else 0.,
                            'masked_time_fraction': float(used.mean()),
                            'unsupported_length_draws': rejected,
                            'empirical_runs': len(empirical),
                            'empirical_unsupported_runs': int((empirical >= window).sum())})
    return records, support


def _record(site, seed, split, scenario, start, gap, window_start, window, n):
    return {'scene_id': f'{site}/{seed}/{split}/{scenario}/{gap}/{start}',
            'site': site, 'seed': seed, 'split': split, 'scenario': scenario,
            'gap_steps': gap, 'start': start, 'stop': start+gap,
            'window_start': window_start, 'window_stop': window_start+window,
            'n_truth': n, 'joint_intervals': []}


def build_input(site, record, y_norm=None):
    a, b = record['window_start'], record['window_stop']
    y = site.y[a:b].copy()
    query = np.zeros(b-a, bool)
    query[record['start']-a:record['stop']-a] = True
    for start, stop in record.get('joint_intervals', []):
        if start < b and stop > a:
            y[max(0, start-a):min(b-a, stop-a)] = np.nan
    y[query] = np.nan
    observed = np.isfinite(y)
    mu, sd = (site.state['y_mean'], site.state['y_std']) if y_norm is None else y_norm
    visible = np.where(observed, (y-mu)/sd, 0.).astype(np.float32)
    timestamps = site.timestamps[a:b] if site.timestamps is not None else site.frame.timestamp.iloc[a:b].to_numpy()
    drivers = site.drivers[a:b] if site.drivers is not None else site.frame[['SW_IN_F', 'VPD_F', 'TA_F']].iloc[a:b].to_numpy(float)
    return SceneInput(site.x[a:b].copy(), visible, observed, query,
                      timestamps, drivers, float(mu), float(sd))


def truth(site, record):
    """Called by loss/scoring, never by a predictor."""
    return site.y[record['start']:record['stop']].copy()


class TrainingSampler:
    def __init__(self, sites, c, seed):
        self.sites = list(sites)
        self.c = c
        self.rng = np.random.default_rng(seed)
        self.eligible = {}
        self.cum_finite = {}
        self.gaps = tuple(c['scenes']['gaps'])
        self.window = int(c['scenes']['window'])
        for s in self.sites:
            a, b = s.bounds['fit']
            counts = np.r_[0, np.cumsum(np.isfinite(s.y))]
            starts = np.arange(a, b-self.window+1)
            starts = starts[counts[starts+self.window]-counts[starts] > 0]
            if not len(starts):
                raise ValueError(f'{s.site}: no train windows with retained labels')
            self.eligible[s.site] = starts
            self.cum_finite[s.site] = counts

    def sample(self):
        # Uniform by site, not by number of observations.
        s = self.sites[int(self.rng.integers(len(self.sites)))]
        w = self.window
        elig = self.eligible[s.site]
        a = int(elig[int(self.rng.integers(len(elig)))])
        gap = self.gaps[int(self.rng.integers(len(self.gaps)))]
        cs = self.cum_finite[s.site]
        valid_offsets = np.flatnonzero((cs[a+gap:a+w+1] - cs[a:a+w-gap+1]) > 0)
        start = a + int(valid_offsets[int(self.rng.integers(len(valid_offsets)))])
        r = _record(s.site, 0, 'fit', 'training', start, gap, a, w, 0)
        inp = build_input(s, r)
        y = (s.y[a:a+w]-inp.y_mean)/inp.y_std
        loss_mask = inp.query & np.isfinite(y)
        return inp, np.nan_to_num(y).astype(np.float32), loss_mask

    def batch(self, n):
        inputs, y, mask = self.batch_scenes(n)
        return np.stack([s.tensor() for s in inputs]), y, mask

    def batch_scenes(self, n):
        """Retain timestamps for the original FluxBERT/FluxGPT time encoding."""
        rows = [self.sample() for _ in range(n)]
        return ([s for s, _, _ in rows], np.stack([y for _, y, _ in rows]),
                np.stack([m for _, _, m in rows]))
