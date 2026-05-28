import subprocess
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost.sklearn import XGBRegressor
from sklearn.preprocessing import StandardScaler

from .base import BaseModel


def _get_xgb_gpu_params():
    """Return XGBoost GPU params if CUDA is available, else empty dict."""
    try:
        subprocess.check_output(['nvidia-smi'], stderr=subprocess.DEVNULL)
    except Exception:
        return {}
    try:
        import xgboost as xgb
        if int(xgb.__version__.split('.')[0]) >= 2:
            return {'device': 'cuda', 'tree_method': 'hist'}
        return {'tree_method': 'gpu_hist'}
    except Exception:
        return {}


_XGB_GPU_PARAMS = _get_xgb_gpu_params()


class Lasso(BaseModel):
    """Class for Lasso model."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = LassoCV(
            eps=0.001,
            n_alphas=100,
            max_iter=10000,
            tol=1e-4,
            cv=self.cv
        )
        self.scaler = StandardScaler()

    def fit(self, X, y):
        X = self.preprocess(X)
        X = self.impute(X)

        X = pd.DataFrame(
            self.scaler.fit_transform(X), index=X.index, columns=X.columns
        )

        self.model.fit(X, y)
        self.predictors = X.columns.tolist() + ['intercept']
        self.model.feature_importances_ = np.concatenate(
            (self.model.coef_, np.expand_dims(self.model.intercept_, 0))
        )


class ANN(BaseModel):
    """Class for Artificial Neural Network model."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = MLPRegressor()
        self.param_dist = {
            "hidden_layer_sizes": [(i, ) for i in range(5, 30)] +
                                  [(i, int(i * 0.5)) for i in range(5, 30)] +
                                  [(i, int(i * 0.75)) for i in range(5, 30)],
            "solver": ["adam"],
            "learning_rate_init": [0.01, 0.001, 0.0001],
            "max_iter": [500],
            "tol": [1e-4],
            "activation": ["tanh", "relu"],
            "early_stopping": [True],
            "n_iter_no_change": [10],
        }
        self.scaler = StandardScaler()


    @property
    def feature_importances(self):
        # MLP has no intrinsic feature importance values.
        self.model.feature_importances_ = [
            -float("inf") for _ in self.predictors
        ]


class RandomForest(BaseModel):
    """Class for Random Forest model."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = RandomForestRegressor(n_jobs=1)
        self.param_dist = {
            "n_estimators": np.linspace(start=50, stop=500, num=10).astype(int),
            "max_features": [1.0, 'sqrt'],
            "max_depth": list(np.linspace(10, 110, num=11).astype(int)) + [None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "bootstrap": [True, False]
        }
        self.scaler = None


class XGBoost(BaseModel):
    """Class for XGBoost model."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = XGBRegressor(**_XGB_GPU_PARAMS)
        self.param_dist = {
            "n_estimators": np.linspace(start=50, stop=500, num=10).astype(int),
            "max_depth": np.linspace(10, 110, num=11).astype(int),
            "min_child_weight": [2, 5, 10],
            "subsample": [i / 100.0 for i in range(75, 100, 10)],
            "gamma": [i / 10.0 for i in range(0, 5, 2)],
            "colsample_bytree": [i / 10.0 for i in range(6, 10)],
            "objective": ["reg:squarederror"],
            "booster": ["gbtree"],
            "learning_rate": [0.1],
            "scale_pos_weight": [1]
        }
        if not _XGB_GPU_PARAMS:
            self.param_dist["n_jobs"] = [-1]
        self.scaler = None

    def fit(self, X, y):
        X = self.preprocess(X)
        X = self.impute(X)
        if _XGB_GPU_PARAMS:
            try:
                self._run_search(X, y, XGBRegressor(**_XGB_GPU_PARAMS), self.param_dist)
                return
            except Exception as e:
                print(f" - XGBoost GPU failed ({type(e).__name__}: {e}), retrying on CPU.")
        cpu_dist = dict(self.param_dist, n_jobs=[-1])
        self._run_search(X, y, XGBRegressor(n_jobs=-1), cpu_dist)

    def _run_search(self, X, y, estimator, param_dist):
        rs = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_dist,
            n_iter=self.n_iter,
            cv=self.cv,
            scoring="neg_mean_squared_error",
            n_jobs=self.inner_n_jobs,
        )
        rs.fit(X, y)
        self.model = rs.best_estimator_
        self.predictors = X.columns.tolist()


def get_model_class(model):
    model_dict = {
        "lasso": Lasso,
        "ann": ANN,
        "rf": RandomForest,
        "xgb": XGBoost
    }
    return model_dict[model]
