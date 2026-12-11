import subprocess
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LassoCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from xgboost.sklearn import XGBRegressor
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    from sklearn.neural_network import MLPRegressor
    _TORCH_AVAILABLE = False

try:
    from cuml.ensemble import RandomForestRegressor as _cuRFR
    _CUML_AVAILABLE = True
except ImportError:
    _CUML_AVAILABLE = False

from .base import BaseModel
from .transformer import (
    FluxBERT, FluxGPT, FluxBERTv2_S, FluxBERTv2_M, FluxBERTv2_L,
    FluxBERTv2_XL, FluxBERTv2_M_ctx128, FluxBERTv2_M_ctx256,
)


# ---------------------------------------------------------------------------
# XGBoost GPU detection
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# PyTorch MLP (sklearn-compatible)
# ---------------------------------------------------------------------------

class _TorchMLPRegressor(RegressorMixin, BaseEstimator):
    """Sklearn-compatible MLP regressor backed by PyTorch (GPU-capable).

    Inherits RegressorMixin + BaseEstimator so sklearn clone() and
    RandomizedSearchCV work without extra plumbing.
    """

    def __init__(self, hidden_layer_sizes=(16,), activation='relu',
                 learning_rate_init=0.001, max_iter=500, tol=1e-4,
                 n_iter_no_change=10):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change

    def _build_net(self, input_dim):
        act = nn.Tanh if self.activation == 'tanh' else nn.ReLU
        sizes = [input_dim] + list(self.hidden_layer_sizes)
        layers = []
        for i in range(len(sizes) - 1):
            layers += [nn.Linear(sizes[i], sizes[i + 1]), act()]
        layers.append(nn.Linear(sizes[-1], 1))
        return nn.Sequential(*layers)

    @staticmethod
    def _as_float32(arr):
        if hasattr(arr, 'values'):
            arr = arr.values
        return np.ascontiguousarray(np.asarray(arr, dtype=np.float32))

    def _train(self, X_np, y_np, device):
        """Core training loop on the specified device."""
        Xt = torch.tensor(X_np, device=device)
        yt = torch.tensor(y_np, device=device)

        n = len(Xt)
        perm = torch.randperm(n, device=device)
        # Require at least 1 training sample after val split
        n_val = max(1, n // 10) if n > 1 else 0
        if n_val > 0:
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            Xtr, Xval = Xt[tr_idx], Xt[val_idx]
            ytr, yval = yt[tr_idx], yt[val_idx]
        else:
            Xtr, ytr = Xt, yt
            Xval, yval = Xt, yt  # degenerate: no early stopping

        net = self._build_net(Xt.shape[1]).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=self.learning_rate_init)
        mse = nn.MSELoss()

        best_val = float('inf')
        no_improve = 0
        best_state = None

        for _ in range(self.max_iter):
            net.train()
            opt.zero_grad()
            mse(net(Xtr).squeeze(-1), ytr).backward()
            opt.step()

            net.eval()
            with torch.no_grad():
                val_loss = mse(net(Xval).squeeze(-1), yval).item()

            if best_val - val_loss > self.tol:
                best_val = val_loss
                no_improve = 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= self.n_iter_no_change:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        return net

    def fit(self, X, y):
        X_np = self._as_float32(X)
        y_np = self._as_float32(y)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cuda':
            try:
                net = self._train(X_np, y_np, device)
                torch.cuda.empty_cache()
            except RuntimeError as e:
                if 'cuda' in str(e).lower() or 'out of memory' in str(e).lower():
                    print(f" - ANN GPU failed ({type(e).__name__}), retrying on CPU.")
                    torch.cuda.empty_cache()
                    device = torch.device('cpu')
                    net = self._train(X_np, y_np, device)
                else:
                    raise
        else:
            net = self._train(X_np, y_np, device)

        self.net_ = net
        self.device_ = device
        return self

    def predict(self, X):
        X_np = self._as_float32(X)
        # Migrate model if loaded on a host with different CUDA availability
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device != self.device_:
            self.net_ = self.net_.to(device)
            self.device_ = device
        Xt = torch.tensor(X_np, device=self.device_)
        self.net_.eval()
        with torch.no_grad():
            return self.net_(Xt).squeeze(-1).cpu().numpy()


# ---------------------------------------------------------------------------
# Model classes
# ---------------------------------------------------------------------------

class Lasso(BaseModel):
    """Class for Lasso model."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = LassoCV(
            eps=0.001,
            # Number of alphas along the regularisation path. Older sklearn
            # accepted alphas=<int>; current versions require n_alphas here
            # (alphas must be an explicit array or None).
            n_alphas=100,
            max_iter=100000,
            tol=1e-3,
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
    """MLP regressor using PyTorch for GPU acceleration (falls back to
    sklearn MLPRegressor if torch is not installed)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if _TORCH_AVAILABLE:
            self.model = _TorchMLPRegressor()
            self.param_dist = {
                "hidden_layer_sizes": [(i,) for i in range(5, 30)] +
                                      [(i, int(i * 0.5)) for i in range(5, 30)] +
                                      [(i, int(i * 0.75)) for i in range(5, 30)],
                "learning_rate_init": [0.01, 0.001, 0.0001],
                "activation": ["tanh", "relu"],
            }
        else:
            self.model = MLPRegressor()
            self.param_dist = {
                "hidden_layer_sizes": [(i,) for i in range(5, 30)] +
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
        self.model.feature_importances_ = [-float("inf") for _ in self.predictors]


class RandomForest(BaseModel):
    """Class for Random Forest model. Uses cuML GPU RF when available, else sklearn."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if _CUML_AVAILABLE:
            self.model = _cuRFR()
            self.param_dist = {
                "n_estimators": np.linspace(start=50, stop=500, num=10).astype(int),
                "max_features": [1.0, 'sqrt'],
                # cuML uses -1 for unlimited depth (sklearn uses None)
                "max_depth": list(np.linspace(10, 110, num=11).astype(int)) + [-1],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "bootstrap": [True, False],
            }
            print(" - RandomForest: using cuML GPU backend")
        else:
            # n_jobs=-1: parallel tree building cuts per-fit time by ~7x on this
            # dataset (187s -> 27s/fit on benchmark). Inner CV n_jobs is kept at
            # inner_n_jobs (=1 when outer folds run in parallel) to avoid
            # process-count explosion, but RF's own workers are efficient here.
            self.model = RandomForestRegressor(n_jobs=-1)
            self.param_dist = {
                # Reduced from [50..500]: n_est=150 saturates performance on tabular
                # data; upper tail adds cost without gain
                "n_estimators": [50, 100, 150, 200],
                "max_features": [1.0, 'sqrt'],
                # Reduced from [10..110]: depth>30 never wins on this dataset,
                # and depth=110 was measured 7x slower than depth=20
                "max_depth": [5, 10, 15, 20, 30, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "bootstrap": [True, False],
            }
        self.scaler = None

    def fit(self, X, y):
        X = self.preprocess(X)
        X = self.impute(X)
        if _CUML_AVAILABLE:
            # cuML requires float32; it manages its own GPU parallelism
            X = X.astype(np.float32)
            y = np.asarray(y, dtype=np.float32)
        rs = RandomizedSearchCV(
            estimator=self.model,
            param_distributions=self.param_dist,
            n_iter=self.n_iter,
            cv=self.cv,
            scoring="neg_mean_squared_error",
            n_jobs=1 if _CUML_AVAILABLE else self.inner_n_jobs,
        )
        rs.fit(X, y)
        self.model = rs.best_estimator_
        self.predictors = X.columns.tolist()

    def predict(self, X):
        X = self.preprocess(X)
        dropped = getattr(self, '_dropped_nan_cols', None)
        if dropped:
            X = X.drop(columns=[c for c in dropped if c in X.columns])
        if self.imputer is not None:
            X = pd.DataFrame(self.imputer.transform(X), index=X.index, columns=X.columns)
        if _CUML_AVAILABLE:
            X = X.astype(np.float32)
        return self.model.predict(X)


class XGBoost(BaseModel):
    """Class for XGBoost model."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = XGBRegressor(**_XGB_GPU_PARAMS)
        self.param_dist = {
            "n_estimators": [100, 200, 300, 500],
            # depth 10-110 was the single biggest bottleneck: 157x slower than
            # depth=6 per benchmark. Standard XGB range is 3-10.
            "max_depth": [3, 4, 5, 6, 8, 10],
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
                self._run_search(X, y, XGBRegressor(**_XGB_GPU_PARAMS), self.param_dist, use_gpu=True)
                return
            except Exception as e:
                print(f" - XGBoost GPU failed ({type(e).__name__}: {e}), retrying on CPU.")
        cpu_dist = dict(self.param_dist, n_jobs=[-1])
        self._run_search(X, y, XGBRegressor(n_jobs=-1), cpu_dist, use_gpu=False)

    def _run_search(self, X, y, estimator, param_dist, use_gpu=False):
        rs = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_dist,
            n_iter=self.n_iter,
            cv=self.cv,
            scoring="neg_mean_squared_error",
            # GPU estimator manages its own parallelism; outer joblib would compete for VRAM
            n_jobs=1 if use_gpu else self.inner_n_jobs,
        )
        # RandomizedSearchCV's internal CV scoring calls the booster's
        # inplace_predict on CPU-resident fold data while the GPU booster lives
        # on cuda:0, which emits a harmless device-mismatch UserWarning (XGBoost
        # transparently falls back to a DMatrix). Silence just that message; the
        # filter runs inside each parallel fold process, so it covers them all.
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*mismatched devices.*", category=UserWarning
            )
            rs.fit(X, y)
        self.model = rs.best_estimator_
        self.predictors = X.columns.tolist()

    def predict(self, X):
        X = self.preprocess(X)
        dropped = getattr(self, '_dropped_nan_cols', None)
        if dropped:
            X = X.drop(columns=[c for c in dropped if c in X.columns])
        if self.imputer is not None:
            X = pd.DataFrame(self.imputer.transform(X), index=X.index, columns=X.columns)
        if _XGB_GPU_PARAMS:
            import xgboost as xgb
            device = _XGB_GPU_PARAMS.get('device', 'cuda')
            # Prefer GPU DMatrix (XGBoost >= 2.0); fall back to CPU DMatrix on
            # older builds.  Always use booster.predict(dmat) to avoid the
            # sklearn inplace_predict path which warns on device mismatch.
            try:
                dmat = xgb.DMatrix(X, device=device)
            except TypeError:
                dmat = xgb.DMatrix(X)
            return self.model.get_booster().predict(dmat)
        return self.model.predict(X)


# Baselines with the cleaned feature pipeline (no TIMESTAMP_END/year in 'all',
# global temporal origin). Separate names => separate model directories, so
# legacy models are never overwritten or mixed in.
class LassoClean(Lasso):
    clean_features = True


class ANNClean(ANN):
    clean_features = True


class RandomForestClean(RandomForest):
    clean_features = True


class XGBoostClean(XGBoost):
    clean_features = True


def get_model_class(model):
    model_dict = {
        "lasso": Lasso,
        "ann": ANN,
        "rf": RandomForest,
        "xgb": XGBoost,
        "bert": FluxBERT,
        "gpt": FluxGPT,
        # cleaned baselines
        "lasso_c": LassoClean,
        "ann_c": ANNClean,
        "rf_c": RandomForestClean,
        "xgb_c": XGBoostClean,
        # FluxBERT v2 and size / context presets
        "bert2": FluxBERTv2_M,
        "bert2_s": FluxBERTv2_S,
        "bert2_m": FluxBERTv2_M,
        "bert2_l": FluxBERTv2_L,
        "bert2_xl": FluxBERTv2_XL,
        "bert2_m_ctx128": FluxBERTv2_M_ctx128,
        "bert2_m_ctx256": FluxBERTv2_M_ctx256,
    }
    return model_dict[model]
