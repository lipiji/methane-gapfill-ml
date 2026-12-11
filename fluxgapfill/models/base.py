import numpy as np
import pandas as pd
import pickle as pkl
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV

from fluxgapfill.predictors import *
from fluxgapfill.metrics import metric_dict


class BaseModel(object):
    """Base class for all models."""

    # When True: 'all' excludes TIMESTAMP_END/year and the temporal 'delta'
    # uses a global time origin. Legacy models (and old pickles, which fall
    # back to this class attribute) keep the original behaviour.
    clean_features = False

    def __init__(self, predictor_subset, cv=5, n_iter=20, inner_n_jobs=1):
        self.predictor_subset = predictor_subset
        self.cv = cv
        self.n_iter = n_iter
        self.inner_n_jobs = inner_n_jobs

    def preprocess(self, X):
        """Prepare X to be input to the model."""
        X = X.copy()
        predictor_subset = self.predictor_subset.copy()
        if 'all' in predictor_subset:
            predictor_subset = add_all_predictors(
                predictor_subset, X.columns,
                exclude=CLEAN_EXCLUDE if self.clean_features else ()
            )
        
        use_temporal = 'temporal' in predictor_subset
        if use_temporal:
            X_temporal = get_temporal_predictors(
                X['TIMESTAMP_END'],
                fixed_reference=self.clean_features
            )
            predictor_subset.remove('temporal')

        X = X[predictor_subset]

        if use_temporal:
            X = pd.concat([X, X_temporal], axis=1)

        if 'WD' in predictor_subset:
            X = process_wind_direction_predictor(X)

        return X

    def impute(self, X):
        """Impute missing predictors."""
        # Columns that are entirely NaN cannot be imputed; drop and remember them.
        all_nan_cols = X.columns[X.isna().all()].tolist()
        self._dropped_nan_cols = all_nan_cols
        if all_nan_cols:
            X = X.drop(columns=all_nan_cols)

        if X.isna().any().any():
            self.imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
            X = pd.DataFrame(
                self.imputer.fit_transform(X), index=X.index, columns=X.columns
            )
        else:
            self.imputer = None
        return X

    def fit(self, X, y):
        """Train on a training set and select optimal hyperparameters."""
        X = self.preprocess(X)
        X = self.impute(X)

        if self.scaler is not None:
            X = pd.DataFrame(
                self.scaler.fit_transform(X), index=X.index, columns=X.columns
            )
        random_search = RandomizedSearchCV(
            estimator=self.model,
            param_distributions=self.param_dist,
            n_iter=self.n_iter,
            cv=self.cv,
            scoring="neg_mean_squared_error",
            n_jobs=self.inner_n_jobs
        )

        random_search.fit(X, y)
        self.model = random_search.best_estimator_
        self.predictors = X.columns.tolist()

    def predict(self, X):
        X = self.preprocess(X)
        # Mirror the all-NaN column drops applied during fit.
        dropped = getattr(self, '_dropped_nan_cols', None)
        if dropped:
            X = X.drop(columns=[c for c in dropped if c in X.columns])
        if self.imputer is not None:
            X = pd.DataFrame(
                self.imputer.transform(X), index=X.index, columns=X.columns
            )
        if self.scaler is not None:
            X = pd.DataFrame(
                self.scaler.transform(X), index=X.index, columns=X.columns
            )
        return self.model.predict(X)

    def evaluate(self, X, y, metric):
        y_hat = self.predict(X)
        if metric not in metric_dict:
            raise ValueError(f"Metric {metric} not supported.")
        metric_fn = metric_dict[metric]
        return metric_fn(y, y_hat)

    def save(self, path):
        """Save model to path."""
        with open(path, 'wb') as f:
            pkl.dump(self, f)

    @property
    def feature_importances(self):
        weights = self.model.feature_importances_
        return dict(sorted(zip(
            self.predictors, weights),
            key=lambda x: x[-1],
            reverse=True
        ))
