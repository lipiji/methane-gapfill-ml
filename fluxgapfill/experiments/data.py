"""Site inventory, source exclusion and fit-only preprocessing."""
import csv
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from .config import BASELINE_MET, MET, SOIL_FEATURE_GROUPS, needs_source
from .io import atomic_frame, atomic_json, file_hash, seed_for

SPLITS = ['fit', 'selection', 'calibration', 'test']
SOIL = ['soil_temperature', 'water_table_depth', 'soil_water_content']


def met_columns(group):
    return BASELINE_MET if group in {'baseline', 'baseline_soil_hydro'} else MET


def uses_soil(features):
    return any(f in SOIL_FEATURE_GROUPS for f in features)


def read_metadata(path):
    """Accept the original TSV and CSV-wrapped TSV exported by spreadsheets."""
    if not path:
        return {}
    blob = Path(path).read_bytes()
    for encoding in ['utf-8-sig', 'cp1252', 'gb18030']:
        try:
            text = blob.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError('Cannot decode metadata without loss')
    if text.splitlines()[0].startswith('"') and '\t' in text.splitlines()[0]:
        rows = []
        for row in csv.reader(io.StringIO(text)):
            while row and not row[-1]:
                row.pop()
            rows.append(','.join(row).split('\t'))
    else:
        rows = list(csv.reader(io.StringIO(text), delimiter='\t' if '\t' in text.splitlines()[0] else ','))
    header = [s.strip().strip('"') for s in rows[0]]
    if not {'SITE_ID', 'LAT', 'LON'} <= set(header):
        raise ValueError('Metadata requires SITE_ID, LAT, LON')
    result = {}
    for row in rows[1:]:
        if not row or not ''.join(row).strip():
            continue
        if len(row) != len(header):
            raise ValueError(f'Malformed metadata row: {row[0]} ({len(row)} vs {len(header)} columns)')
        obj = dict(zip(header, row))
        site = obj['SITE_ID'].strip()
        if site in result:
            raise ValueError(f'Duplicate metadata site: {site}')
        for field, limit in [('LAT', 90), ('LON', 180)]:
            obj[field] = float(obj[field])
            if not np.isfinite(obj[field]) or abs(obj[field]) > limit:
                raise ValueError(f'Invalid {field}: {site}')
        result[site] = obj
    return result


def distance_km(a, b):
    la, lo, lb, lob = np.radians([a['LAT'], a['LON'], b['LAT'], b['LON']])
    v = np.sin((la-lb)/2)**2 + np.cos(la)*np.cos(lb)*np.sin((lo-lob)/2)**2
    return float(6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(v, 0, 1))))


def read_raw(path, max_rows=None):
    path = Path(path)
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as z:
            hh = [n for n in z.namelist() if '_HH_' in n and n.endswith('.csv')]
            if len(hh) != 1:
                raise ValueError(f'Expected exactly one HH CSV in {path}')
            with z.open(hh[0]) as f:
                frame = pd.read_csv(f, na_values=-9999)
    else:
        frame = pd.read_csv(path, na_values=-9999)
    if not {'TIMESTAMP_END', 'FCH4'} <= set(frame):
        raise ValueError(f'Missing required columns: {path}')
    time = pd.to_datetime(frame.TIMESTAMP_END.astype('int64').astype(str), format='%Y%m%d%H%M')
    if time.duplicated().any() or not time.is_monotonic_increasing:
        raise ValueError(f'Duplicate or unordered timestamps: {path}')
    if not (np.diff(time.to_numpy(dtype='datetime64[ns]')) == np.timedelta64(30, 'm')).all():
        raise ValueError(f'Non-30-minute grid: {path}; explicitly repair inventory before running')
    frame['timestamp'] = time
    frame['FCH4'] = pd.to_numeric(frame.FCH4, errors='raise').replace([np.inf, -np.inf], np.nan)
    if max_rows:
        # Smoke only: avoid selecting years preceding installation of the CH4 instrument.
        # Crop by availability, never by flux magnitude; retain a continuous half-hour grid.
        observed = np.flatnonzero(frame.FCH4.notna().to_numpy())
        start = int(observed[0]//48*48) if len(observed) else 0
        frame = frame.iloc[start:start+max_rows].reset_index(drop=True)
    return frame


def split_bounds(n, fractions):
    edges = np.r_[0, np.floor(n * np.cumsum([fractions[k] for k in SPLITS])).astype(int)]
    edges[-1] = n
    return {name: (int(edges[i]), int(edges[i+1])) for i, name in enumerate(SPLITS)}


def feature_mapping(path):
    if not path:
        return {}
    df = pd.read_csv(path, keep_default_na=False)
    required = {'site', 'channel', 'column', 'multiplier', 'offset', 'verified'}
    if not required <= set(df):
        raise ValueError(f'feature_map requires {sorted(required)}')
    if df.duplicated(['site', 'channel']).any():
        raise ValueError('Duplicate site/channel in feature_map')
    result = {}
    for r in df.to_dict('records'):
        if str(r['verified']).lower() not in ['true', '1', 'yes']:
            raise ValueError(f'Unreviewed feature mapping: {r["site"]}/{r["channel"]}')
        if r['channel'] not in SOIL or 'FCH4' in r['column'] or r['column'].startswith('TIMESTAMP'):
            raise ValueError('Invalid or target-derived feature mapping')
        result[(r['site'], r['channel'])] = r
    return result


def canonical_frame(frame, site, mappings, use_soil):
    out = frame[['timestamp', 'FCH4']].copy()
    for col in MET:
        out[col] = pd.to_numeric(frame[col], errors='raise') if col in frame else np.nan
    if use_soil:
        for channel in SOIL:
            key = (site, channel)
            if key not in mappings:
                raise ValueError(f'feature_map needs {site}/{channel}; use an explicit empty column for unavailable channels')
            m = mappings[key]
            if m['column']:
                if m['column'] not in frame:
                    raise ValueError(f'Mapped column missing: {site}/{m["column"]}')
                out[channel] = pd.to_numeric(frame[m['column']], errors='raise') * float(m['multiplier']) + float(m['offset'])
            else:
                out[channel] = np.nan
    return out.replace([np.inf, -np.inf], np.nan)


def prepare_inventory(c, root):
    root = Path(root)
    meta = read_metadata(c['data']['metadata_path'])
    mappings = feature_mapping(c['data']['feature_map'])
    use_soil = uses_soil(c['features'])
    rows, inputs, sites, split_rows, feature_rows = [], {}, {}, [], []
    max_rows = c['data']['max_rows']
    metadata_warnings = [{'site': site, 'field': 'SITE_CLASSIFICATION',
                          'value': m.get('SITE_CLASSIFICATION'),
                          'warning': 'Mangrove classification at absolute latitude > 40; verify original metadata. No automatic correction.'}
                         for site, m in meta.items()
                         if m.get('SITE_CLASSIFICATION', '').lower() == 'mangrove' and abs(m['LAT']) > 40]
    excluded = set(c['data']['excluded_source_sites'])

    def nearest_target_info(site_id):
        m = meta.get(site_id)
        if not m:
            return '', np.nan
        targets_with_meta = [t for t in sorted(excluded) if t in meta and t != site_id]
        if not targets_with_meta:
            return '', np.nan
        best_t = min(targets_with_meta, key=lambda t: distance_km(m, meta[t]))
        return best_t, round(distance_km(m, meta[best_t]), 3)

    def add(site, path, role):
        frame = read_raw(path, max_rows)
        bounds = split_bounds(len(frame), c['split'])
        nf = int(frame.FCH4.iloc[slice(*bounds['fit'])].notna().sum())
        if role == 'source' and nf < c['data']['source_min_fit_observations']:
            return False, 'insufficient_fit_observations'
        if role == 'source' and frame.FCH4.iloc[slice(*bounds['fit'])].std() < 1e-8:
            return False, 'insufficient_fit_variance'
        if any(b-a < c['scenes']['window'] for a, b in bounds.values()):
            if role == 'source':
                return False, 'short_split'
            raise ValueError(f'{site}: a split is shorter than window; adjust smoke size or documented cohort')
        if role == 'source':
            a, b = bounds['selection']
            known = np.r_[0, np.cumsum(frame.FCH4.notna().to_numpy())]
            supported = False
            for gap in c['scenes']['gaps']:
                left = (c['scenes']['window']-gap)//2
                starts = np.arange(a+left, b-c['scenes']['window']+left+1)
                if np.any(known[starts+gap]-known[starts] >= np.ceil(gap*c['scenes']['truth_fraction'])):
                    supported = True
                    break
            if not supported:
                return False, 'no_selection_gap_support'
        if nf < 2:
            raise ValueError(f'{site}: insufficient target fit observations')
        out = canonical_frame(frame, site, mappings, use_soil)
        atomic_frame(out, root / 'sites' / f'{site}.parquet')
        inputs[str(Path(path).resolve())] = file_hash(path)
        sites[site] = role
        info = meta.get(site, {})
        nt_site, nt_km = nearest_target_info(site) if role == 'source' else ('', np.nan)
        rows.append({'site': site, 'role': role, 'reason': 'included',
                     'rows': len(out), 'observed': int(out.FCH4.notna().sum()),
                     'fit_observed': nf, 'lat': info.get('LAT'), 'lon': info.get('LON'),
                     'class': info.get('SITE_CLASSIFICATION', ''),
                     'igbp': info.get('IGBP', ''),
                     'site_name': info.get('SITE_NAME', ''),
                     'policy': info.get('FLUXNET-CH4_DATA_POLICY', ''),
                     'nearest_target': nt_site, 'nearest_target_km': nt_km,
                     'input_sha256': inputs[str(Path(path).resolve())]})
        for split, (a, b) in bounds.items():
            split_rows.append({'site': site, 'split': split, 'start': a, 'stop': b,
                               'first_timestamp': str(out.timestamp.iloc[a]),
                               'last_timestamp': str(out.timestamp.iloc[b-1])})
            for col in ['FCH4'] + MET + (SOIL if use_soil else []):
                feature_rows.append({'site': site, 'role': role, 'split': split, 'variable': col,
                                     'n_rows': b-a, 'n_available': int(out[col].iloc[a:b].notna().sum()),
                                     'available_fraction': float(out[col].iloc[a:b].notna().mean())})
        return True, 'included'

    for site in c['data']['target_sites']:
        add(site, Path(c['data']['target_root']) / site / 'raw.csv', 'target')
    if needs_source(c):
        if not meta or not c['data']['archive_root']:
            raise ValueError('Pretraining requires metadata_path and archive_root for source audit')
        missing = excluded - set(meta)
        if missing:
            raise ValueError(f'Excluded target coordinates missing: {sorted(missing)}')
        archives = {}
        for p in sorted(Path(c['data']['archive_root']).glob('FLX_*_FLUXNET-CH4_*.zip')):
            site = p.name.split('_')[1]
            if site in archives:
                raise ValueError(f'Multiple source archives for {site}: select one version before training')
            archives[site] = p
        requested = set(c['data']['source_sites'])
        if requested - set(archives):
            raise ValueError(f'Requested source archives absent: {sorted(requested-set(archives))}')
        n = 0
        for site, path in archives.items():
            reason = None
            if site in excluded:
                reason = 'target_or_excluded'
            elif requested and site not in requested:
                reason = 'not_requested'
            elif site not in meta:
                reason = 'missing_metadata'
            else:
                m = meta[site]
                if m.get('SITE_CLASSIFICATION') not in c['data']['source_classes']:
                    reason = 'ecosystem_excluded'
                elif re.sub(r'[^a-z0-9]', '', m.get('FLUXNET-CH4_DATA_POLICY', '').lower()) != 'ccby40':
                    reason = 'data_policy'
                elif min(distance_km(m, meta[t]) for t in excluded) < c['data']['source_distance_km']:
                    reason = 'near_target'
                elif c['data']['source_limit'] and n >= c['data']['source_limit']:
                    reason = 'smoke_source_limit'
            if reason is None:
                ok, reason = add(site, path, 'source')
                if ok:
                    n += 1
                    continue
            info = meta.get(site, {})
            nt_site, nt_km = nearest_target_info(site)
            rows.append({'site': site, 'role': 'excluded', 'reason': reason,
                         'lat': info.get('LAT'), 'lon': info.get('LON'),
                         'class': info.get('SITE_CLASSIFICATION', ''),
                         'igbp': info.get('IGBP', ''),
                         'site_name': info.get('SITE_NAME', ''),
                         'policy': info.get('FLUXNET-CH4_DATA_POLICY', ''),
                         'nearest_target': nt_site, 'nearest_target_km': nt_km})
        if not n:
            raise ValueError('No eligible source sites; inspect metadata/policy/distance/support rules')
    for key in ['metadata_path', 'feature_map']:
        if c['data'][key]:
            inputs[c['data'][key]] = file_hash(c['data'][key])
    inv = pd.DataFrame(rows)
    atomic_frame(inv, root / 'inventory.csv')
    atomic_frame(inv[inv.role == 'target'].reset_index(drop=True), root / 'target_sites.csv')
    atomic_frame(inv[inv.role == 'source'].reset_index(drop=True), root / 'source_sites.csv')
    atomic_frame(inv[inv.role == 'excluded'].reset_index(drop=True), root / 'site_exclusion_log.csv')
    atomic_frame(pd.DataFrame(split_rows), root / 'splits.csv')
    atomic_frame(pd.DataFrame(feature_rows), root / 'feature_availability.csv')
    atomic_json(root / 'input_hashes.json', inputs)
    atomic_json(root / 'site_roles.json', sites)
    atomic_frame(pd.DataFrame(metadata_warnings, columns=['site', 'field', 'value', 'warning']), root / 'metadata_warnings.csv')
    return sites


@dataclass
class SiteData:
    site: str
    frame: pd.DataFrame
    bounds: dict
    x: np.ndarray
    y: np.ndarray
    state: dict
    timestamps: np.ndarray = None
    drivers: np.ndarray = None

    def __post_init__(self):
        if self.timestamps is None:
            self.timestamps = self.frame['timestamp'].to_numpy()
        if self.drivers is None:
            self.drivers = self.frame[['SW_IN_F', 'VPD_F', 'TA_F']].to_numpy(dtype=float, copy=True)


def load_site(root, site, group, c, seed):
    frame = pd.read_parquet(Path(root) / 'sites' / f'{site}.parquet')
    bounds = split_bounds(len(frame), c['split'])
    y = frame.FCH4.to_numpy(dtype=float, copy=True)
    a, b = bounds['fit']
    # Whole-day block subsampling; omitted training labels cannot be anchors.
    sampling_mode = c['training'].get('fit_sampling', 'uniform_days')
    if c['training']['fit_fraction'] < 1:
        n_blocks = (b-a+47)//48
        day_ids = np.arange(b-a)//48
        rng = np.random.default_rng(seed_for(seed, site, 'fit_fraction'))
        if sampling_mode == 'stratified_observed_days':
            obs_blocks = np.array([blk for blk in range(n_blocks)
                                   if np.isfinite(y[a+blk*48:min(b, a+(blk+1)*48)]).any()], dtype=int)
            if len(obs_blocks) < 2:
                raise ValueError(f'{site}: too few observed days in fit split for stratified sampling')
            n_pick = min(len(obs_blocks), max(2, int(round(len(obs_blocks)*c['training']['fit_fraction']))))
            strata = np.array_split(obs_blocks, n_pick)
            selected = np.array([int(rng.choice(st)) for st in strata], dtype=int)
        else:
            blocks = np.arange(n_blocks)
            selected = rng.choice(blocks, max(1, int(np.ceil(len(blocks)*c['training']['fit_fraction']))), replace=False)
        allowed = np.isin(day_ids, selected)
        y[a:b][~allowed] = np.nan
    cols = met_columns(group) + (SOIL if group in SOIL_FEATURE_GROUPS else [])
    raw = frame[cols].to_numpy(dtype=float)
    fit = raw[a:b]
    # In low-data experiments preprocess statistics use only retained days.
    if c['training']['fit_fraction'] < 1:
        fit = fit[allowed]
    active = np.isfinite(fit).any(axis=0)
    means = np.array([np.mean(fit[np.isfinite(fit[:, j]), j]) if active[j] else 0. for j in range(len(cols))])
    stds = np.array([np.std(fit[np.isfinite(fit[:, j]), j]) if active[j] else 1. for j in range(len(cols))])
    stds[stds < 1e-8] = 1.
    visible = np.isfinite(raw) & active
    values = np.where(visible, (raw-means)/stds, 0.)
    t = frame.timestamp.dt
    frac_day = (t.hour.to_numpy() + t.minute.to_numpy()/60) / 24
    days_year = np.where(t.is_leap_year.to_numpy(), 366., 365.)
    phase = (t.dayofyear.to_numpy()-1+frac_day)/days_year
    cyc = np.column_stack([np.sin(2*np.pi*phase), np.cos(2*np.pi*phase),
                           np.sin(2*np.pi*frac_day), np.cos(2*np.pi*frac_day)])
    x = np.column_stack([values, visible.astype(float), cyc]).astype(np.float32)
    observed = y[a:b][np.isfinite(y[a:b])]
    if len(observed) < 2 or np.std(observed) < 1e-8:
        raise ValueError(f'{site}: insufficient variance/observations in allowed fit labels')
    state = {'columns': cols, 'mean': means.tolist(), 'std': stds.tolist(),
             'active': active.tolist(), 'y_mean': float(observed.mean()),
             'y_std': float(observed.std()), 'fit_fraction': c['training']['fit_fraction'],
             'fit_sampling': sampling_mode, 'fit_observed_retained': int(len(observed))}
    return SiteData(site, frame, bounds, x, y, state)
