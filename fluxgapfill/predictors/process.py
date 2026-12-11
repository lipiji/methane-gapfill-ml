import numpy as np
import pandas as pd


# Columns that are bookkeeping/time indices, not physical drivers. The legacy
# 'all' set accidentally included them, letting tree models interpolate in time.
CLEAN_EXCLUDE = ('TIMESTAMP_END', 'year', 'Year')


def add_all_predictors(predictor_subset, columns, exclude=()):
    """Add in all predictors in columns to predictor_subset.

    exclude: column names never added (see CLEAN_EXCLUDE).
    """
    other_predictors = []
    for predictor in columns:
        if predictor in exclude:
            continue
        if predictor not in predictor_subset and 'FCH4' not in predictor:
           other_predictors.append(predictor)
        elif predictor == 'FCH4':
            continue
        elif 'FCH4' in predictor:
            print(f"Ignoring predictor {predictor}.")

    predictor_subset += other_predictors
    predictor_subset.remove('all')
    
    return predictor_subset


def process_wind_direction_predictor(X):
    X = X.copy()
    X['WD'] = X['WD'] / 180 * np.pi
    notna = ~X['WD'].isna()
    X.loc[notna, 'WD_sin'] = np.sin(X.loc[notna, 'WD'])
    X.loc[notna, 'WD_cos'] = np.cos(X.loc[notna, 'WD'])
    X.drop('WD', axis=1, inplace=True)
    return X


_TIME_REFERENCE = pd.Timestamp('2000-01-01')


def get_temporal_predictors(timestamp, fixed_reference=False):
    """Cyclic yearly features plus a time-since-reference trend column.

    Legacy behaviour (fixed_reference=False) measures 'delta' from the first
    row of whatever table is passed, so train/test/gap tables get different
    origins. fixed_reference=True uses one global origin for all tables.
    """
    # add sinusoidal functions
    timestamp = pd.to_datetime(timestamp, format='%Y%m%d%H%M').rename('delta')
    doy = timestamp.dt.dayofyear
    sin = np.sin(2 * np.pi * (doy - 1) / 365).rename('yearly_sin')
    cos = np.cos(2 * np.pi * (doy - 1) / 365).rename('yearly_cos')

    # add time deltas
    origin = _TIME_REFERENCE if fixed_reference else timestamp.iloc[0]
    delta = (timestamp - origin) / pd.to_timedelta(1, unit='D')

    return pd.concat([sin, cos, delta], axis=1)
