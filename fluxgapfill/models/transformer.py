"""
Sequence Transformer models for flux gap-filling: FluxBERT and FluxGPT.

Why the previous design under-performed
---------------------------------------
The point-in-time models (RF / XGBoost / Lasso / ANN) map met features to
FCH4 one row at a time.  A Transformer can only beat them if it exploits
something they cannot: the *temporal structure* of FCH4 — in particular the
observed FCH4 values that surround a gap.

The earlier FluxBERT failed to do this for two reasons:

  1. It never fed FCH4 as an input.  It was a fancy met->FCH4 regressor with
     temporal smoothing, so it had no structural edge over an MLP.

  2. It built sliding windows over the *rows of train.csv / test.csv*, but the
     preprocessing pipeline extracts artificial-gap rows into a NON-CONTIGUOUS
     table.  test.csv rows can be days apart, so a 48-"step" window spanned
     unrelated points and the temporal context was meaningless.

New design (this module)
------------------------
Both models treat gap-filling the way it actually works:

  * FCH4 is an input channel that is *masked* at the positions to predict.
    Observed FCH4 at neighbouring time steps becomes an anchor the model
    interpolates / extrapolates from — exactly what RF/XGB cannot do.

  * Sequences are reconstructed from the real TIMESTAMP_END, not row order.
    At inference the model merges its stored training observations with the
    query rows, sorts by real time, and builds each window from true temporal
    neighbours.  A relative-time encoding tells the model how far apart the
    (irregularly spaced) observations are.

  * FluxBERT uses bidirectional attention (past AND future anchors).
    FluxGPT uses causal attention (past anchors only); the query sits at the
    end of its window.

Training objective (BERT-style masked modelling) is identical to the
downstream task: hide observed FCH4 at chosen positions (always the window
centre, plus random consecutive runs drawn from the site gap-length PMF) and
predict them from context.  This is a direct match to gap-filling, so a
position that is unobserved at inference looks exactly like a masked position
seen during training.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .base import BaseModel

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# Fixed reference epoch so that TIMESTAMP_END -> integer step index is
# consistent between fit() and predict() (30-minute resolution).
_EPOCH = np.datetime64('2000-01-01T00:00')
_STEP = np.timedelta64(30, 'm')


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------

def _timestamps_to_steps(ts) -> np.ndarray:
    """Convert TIMESTAMP_END (YYYYMMDDHHmm) to integer 30-min step indices.

    The absolute origin is arbitrary but shared across fit/predict so that
    training anchors and query rows land on the same axis.
    """
    s = pd.to_numeric(pd.Series(ts).astype('int64'), errors='raise')
    dt = pd.to_datetime(s.astype(str), format='%Y%m%d%H%M').values  # datetime64[ns]
    steps = ((dt - _EPOCH) / _STEP)
    return np.rint(steps.astype(np.float64)).astype(np.int64)


def _time_encoding(delta_steps: np.ndarray, n_freq: int) -> np.ndarray:
    """Sinusoidal encoding of a *relative* time offset (in 30-min steps).

    delta_steps : (...,) signed offset from the window centre.
    Returns (..., 2 * n_freq) float32.  Multi-scale frequencies span roughly
    1 step (30 min) up to ~10^4 steps (~7 months), so the model can tell
    "half an hour apart" from "three days apart".
    """
    delta = delta_steps.astype(np.float32)
    # Geometric frequencies, same spirit as Transformer positional encodings.
    freqs = np.exp(
        np.arange(n_freq, dtype=np.float32) * (-np.log(10000.0) / max(1, n_freq))
    )  # (n_freq,)
    ang = delta[..., None] * freqs  # (..., n_freq)
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Consecutive-run masking (mimics real gap-length distribution)
# ---------------------------------------------------------------------------

def _sample_gap_mask(
    n_timesteps: int,
    sampling_pmf: np.ndarray,
    mask_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Boolean mask with consecutive True runs drawn from sampling_pmf.

    Gap lengths are sampled i.i.d. from sampling_pmf (index = length), matching
    the site-specific empirical gap structure used in preprocess/artificial.py.
    """
    mask = np.zeros(n_timesteps, dtype=bool)
    n_to_mask = max(1, int(round(n_timesteps * mask_frac)))
    available = np.ones(n_timesteps, dtype=bool)
    n_masked = 0

    for _ in range(n_timesteps * 4):
        if n_masked >= n_to_mask:
            break
        avail_idx = np.where(available)[0]
        if len(avail_idx) == 0:
            break
        start = int(rng.choice(avail_idx))
        gap_len = int(rng.choice(len(sampling_pmf), p=sampling_pmf))
        if gap_len == 0:
            continue
        end = min(start + gap_len, n_timesteps)
        if not np.all(available[start:end]):
            continue
        mask[start:end] = True
        available[start:end] = False
        n_masked += end - start

    return mask


def _sample_gap_mask_fast(
    n_timesteps: int,
    sampling_pmf: np.ndarray,
    mask_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Same idea as _sample_gap_mask, O(1) per draw (no np.where per draw).

    Rejection-samples a start position instead of enumerating free slots, and
    inverts the PMF's CDF directly. Different random stream than the legacy
    sampler, so it is opt-in (``fast_mask``) to keep old runs reproducible.
    """
    mask = np.zeros(n_timesteps, dtype=bool)
    n_to_mask = max(1, int(round(n_timesteps * mask_frac)))
    cdf = np.cumsum(sampling_pmf)
    cdf /= cdf[-1]
    last = len(sampling_pmf) - 1
    n_masked = 0
    for _ in range(n_timesteps * 4):
        if n_masked >= n_to_mask:
            break
        gap_len = min(int(np.searchsorted(cdf, rng.random(), side='right')), last)
        if gap_len == 0:
            continue
        start = int(rng.integers(n_timesteps))
        end = min(start + gap_len, n_timesteps)
        if mask[start:end].any():
            continue
        mask[start:end] = True
        n_masked += end - start
    return mask


def _default_pmf(seq_len: int) -> np.ndarray:
    """Geometric fallback gap-length PMF (used if no site PMF supplied)."""
    max_gap = min(96, seq_len * 2)
    p = 0.3
    k = np.arange(max_gap + 1)
    pmf = np.zeros(max_gap + 1, dtype=np.float64)
    pmf[1:] = (1.0 - p) ** (k[1:] - 1) * p
    return pmf / pmf.sum()


# ---------------------------------------------------------------------------
# PyTorch module
# ---------------------------------------------------------------------------

class _SeqEncoderModule(nn.Module):
    """Transformer encoder over an irregular temporal window.

    Input already carries a relative-time encoding, so no absolute positional
    encoding is added here.  ``causal=True`` restricts each position to attend
    to itself and earlier positions (GPT); ``False`` is fully bidirectional
    (BERT).
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 192,
        dropout: float = 0.1,
        causal: bool = False,
        norm_first: bool = False,
        activation: str = 'relu',
    ):
        super().__init__()
        self.causal = causal

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=not norm_first,
        )
        self.pred_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """x : (B, T, input_dim) -> (B, T) FCH4 prediction at every position."""
        h = self.input_proj(x)
        mask = None
        if self.causal:
            T = x.size(1)
            mask = torch.triu(
                torch.full((T, T), float('-inf'), device=x.device), diagonal=1
            )
        h = self.encoder(h, mask=mask)
        return self.pred_head(h).squeeze(-1)


class _BiLSTMEncoderModule(nn.Module):
    """Bidirectional LSTM sequence encoder over the identical FluxBERT input layout."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 96,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError('BiLSTM requires an even d_model')
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.pred_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
        h = self.input_proj(x)
        h, _ = self.encoder(h)
        h = self.norm(h)
        return self.pred_head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# Shared BaseModel subclass
# ---------------------------------------------------------------------------

class _FluxSeqBase(BaseModel):
    """Shared implementation for FluxBERT (bidirectional) and FluxGPT (causal).

    Subclasses set ``causal`` and ``center_at_end``.
    """

    # Signals for train.py / the ensemble.
    accepts_sampling_pmf = True   # fit() takes a site gap-length PMF
    is_gpu_sequence = True        # folds must run sequentially (one GPU/CPU model)

    causal = False
    center_at_end = False

    # --- optional improvements; class defaults == legacy behaviour so that old
    # pickles and old runs are unaffected. FluxBERTv2 presets switch them on.
    fast_mask = False            # O(1)-per-draw gap-mask sampler
    loss_type = 'mse'            # 'mse' | 'huber'
    huber_delta = 1.0            # in standardised flux units
    missing_flags = False        # append 0/1 "driver was missing" channels
    accepts_seed = False         # train.py passes a per-fold seed
    accepts_valid_set = False    # train.py passes the fold's valid set

    # Default fraction of positions masked during training.  Causal (GPT)
    # models mask more so that more positions contribute a next-value loss
    # (each masked token is predicted from its unmasked past neighbours).
    default_mask_ratio = 0.3

    def __init__(
        self,
        predictor_subset,
        cv: int = 5,
        n_iter: int = 20,
        inner_n_jobs: int = 1,
        seq_len: int = 64,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 192,
        dropout: float = 0.1,
        n_time_freq: int = 6,
        epochs: int = 150,
        mask_ratio: float = None,
        batch_size: int = 128,
        lr: float = 5e-4,
        weight_decay: float = 0.01,
        patience: int = 15,
        max_windows_per_epoch: int = None,
        loss: str = None,
        huber_delta: float = None,
        missing_flags: bool = None,
        fast_mask: bool = None,
        clean_features: bool = None,
        norm_first: bool = False,
        activation: str = 'relu',
    ):
        super().__init__(predictor_subset, cv, n_iter, inner_n_jobs)
        if loss is not None:
            if loss not in ('mse', 'huber'):
                raise ValueError("loss must be 'mse' or 'huber'")
            self.loss_type = loss
        if huber_delta is not None:
            self.huber_delta = float(huber_delta)
        if missing_flags is not None:
            self.missing_flags = bool(missing_flags)
        if fast_mask is not None:
            self.fast_mask = bool(fast_mask)
        if clean_features is not None:
            self.clean_features = bool(clean_features)

        if not _TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required for sequence models. "
                "Install with: pip install torch"
            )

        self.seq_len = seq_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.norm_first = bool(norm_first)
        self.activation = str(activation)
        self.n_time_freq = n_time_freq
        self.epochs = epochs
        self.mask_ratio = self.default_mask_ratio if mask_ratio is None else mask_ratio
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        # Cap windows seen per epoch (stochastic subsampling of centres).
        # None = use every training centre each epoch (GPU default).
        self.max_windows_per_epoch = max_windows_per_epoch

        # BaseModel.predict is fully overridden; ensure no stray scaler is used.
        self.scaler = None

        # Window geometry
        if self.center_at_end:
            self._offsets = np.arange(-(seq_len - 1), 1, dtype=np.int64)
            self._center_pos = seq_len - 1
        else:
            half = seq_len // 2
            self._offsets = np.arange(-half, seq_len - half, dtype=np.int64)
            self._center_pos = half

        # Fitted attributes
        self.net_ = None
        self._device = None
        self.scaler_ = StandardScaler()
        self._y_mean = 0.0
        self._y_std = 1.0
        # Stored training sequence (sorted by time) used as anchors at inference
        self._seq_steps = None    # (n_tr,) int64
        self._seq_Xmet = None     # (n_tr, F) float32, scaled
        self._seq_fch4n = None    # (n_tr,) float32, normalised
        self._miss_cols = []      # drivers that get a missing-flag channel
        self._seed = None

    # ------------------------------------------------------------------
    # Feature / sequence preparation
    # ------------------------------------------------------------------

    def _prepare_features(self, X, fit: bool):
        """Return (steps, Xmet_scaled) for the rows of X.

        ``fit`` controls whether the scaler / imputer are fitted or reused.
        TIMESTAMP_END is read *before* preprocess (which drops it).
        """
        steps = _timestamps_to_steps(X['TIMESTAMP_END'])

        Xf = self.preprocess(X)
        use_flags = getattr(self, 'missing_flags', False)
        if use_flags:
            isna = Xf.isna()
        if fit:
            if use_flags:
                self._miss_cols = [c for c in Xf.columns
                                   if isna[c].any() and not isna[c].all()]
            Xf = self.impute(Xf)               # fits imputer, sets _dropped_nan_cols
            self.predictors = Xf.columns.tolist()
            Xmet = self.scaler_.fit_transform(Xf.values).astype(np.float32)
        else:
            dropped = getattr(self, '_dropped_nan_cols', [])
            if dropped:
                Xf = Xf.drop(columns=[c for c in dropped if c in Xf.columns])
            if self.imputer is not None:
                Xf = pd.DataFrame(
                    self.imputer.transform(Xf), index=Xf.index, columns=Xf.columns
                )
            # Restore training column order; fill absent columns with the
            # training-space mean so they standardise to ~0.
            for i, c in enumerate(self.predictors):
                if c not in Xf.columns:
                    Xf[c] = float(self.scaler_.mean_[i])
            Xf = Xf[self.predictors]
            Xmet = self.scaler_.transform(Xf.values).astype(np.float32)

        if use_flags and self._miss_cols:
            # A driver absent from the query table counts as missing (=1).
            flags = isna.reindex(columns=self._miss_cols, fill_value=True)
            Xmet = np.concatenate(
                [Xmet, flags.values.astype(np.float32)], axis=1
            )

        return steps, Xmet

    def _window_indices(self, centers: np.ndarray, n: int) -> np.ndarray:
        """(m, seq_len) neighbour indices for each centre, edge-clipped."""
        idx = centers[:, None] + self._offsets[None, :]
        return np.clip(idx, 0, n - 1)

    def _gather_window(self, idx, steps, Xmet, fch4, obs):
        """Gather per-window arrays and build the static (met + time) block.

        Returns
        -------
        static : (m, T, F + 2*n_time_freq) float32
        fv     : (m, T) float32  normalised FCH4 at each window position
        ob     : (m, T) float32  1 where FCH4 is observed
        """
        center_steps = steps[idx[:, self._center_pos]]           # (m,)
        win_steps = steps[idx]                                    # (m, T)
        delta = win_steps - center_steps[:, None]                # (m, T)
        time_enc = _time_encoding(delta, self.n_time_freq)       # (m, T, 2F_t)
        met = Xmet[idx]                                          # (m, T, F)
        static = np.concatenate([met, time_enc], axis=-1).astype(np.float32)
        fv = fch4[idx].astype(np.float32)
        ob = obs[idx].astype(np.float32)
        return static, fv, ob

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def initialize_network(self, n_features, device):
        """Build the shared FluxBERT/FluxGPT network for normalized drivers.

        Both the original fit/predict workflow and cross-site experiments use
        this factory. Time encoding and the two target channels are appended
        by the shared window/input helpers, not by another encoder.
        """
        self._device = torch.device(device)
        self.net_ = _SeqEncoderModule(
            input_dim=n_features + 2*self.n_time_freq + 2,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            causal=self.causal,
            norm_first=getattr(self, 'norm_first', False),
            activation=getattr(self, 'activation', 'relu'),
        ).to(self._device)
        return self

    def window_arrays(self, features, fch4, observed, timestamps):
        """Adapt externally normalized, explicitly masked windows to our input.

        No scaler is fitted and no stored training anchors are consulted here.
        The caller supplies (batch, seq_len, features) and aligned arrays. This
        lets experiments enforce their split/context policy while reusing the
        original relative-time encoding and FCH4 channel layout.
        """
        features = np.asarray(features, dtype=np.float32)
        fch4 = np.asarray(fch4, dtype=np.float32)
        observed = np.asarray(observed, dtype=bool)
        timestamps = np.asarray(timestamps, dtype='datetime64[ns]')
        if features.ndim != 3 or features.shape[1] != self.seq_len:
            raise ValueError('Expected (batch, seq_len, features) windows')
        shape = features.shape[:2]
        if any(array.shape != shape for array in (fch4, observed, timestamps)):
            raise ValueError('Window values, masks and timestamps must align')
        if np.isnat(timestamps).any():
            raise ValueError('Window timestamps must be finite')
        # Fast path for regular 30-min grids: reuse cached relative-time encoding
        # (bit-for-bit identical to _gather_window).
        visible = np.where(observed, fch4, 0.).astype(np.float32)
        obs_f = observed.astype(np.float32)
        diffs = np.diff(timestamps, axis=1)
        if diffs.size == 0 or (diffs == _STEP).all():
            cache_key = (self.seq_len, self._center_pos, self.n_time_freq)
            cached = getattr(self, '_regular_time_enc_cache', None)
            if cached is None or cached[0] != cache_key:
                delta = np.arange(self.seq_len, dtype=np.int64) - self._center_pos
                cached = (cache_key, _time_encoding(delta, self.n_time_freq))
                self._regular_time_enc_cache = cached
            te = np.broadcast_to(cached[1][None, :, :], (shape[0], shape[1], cached[1].shape[-1]))
            static = np.concatenate([features, te], axis=-1).astype(np.float32)
            return static, visible, obs_f
        steps = np.rint((timestamps.reshape(-1)-_EPOCH)/_STEP).astype(np.int64)
        idx = np.arange(steps.size).reshape(shape)
        return self._gather_window(idx, steps, features.reshape(-1, features.shape[-1]),
                                   visible.reshape(-1), obs_f.reshape(-1))

    def forward_windows(self, static, fch4, provided):
        """Shared differentiable prediction core for both training workflows."""
        return self.net_(self._assemble_input(static, fch4, provided))

    def masked_loss(self, prediction, target, mask):
        """Masked objective shared by single/cross-site training.

        Default is the original masked MSE; ``loss='huber'`` is more robust to
        the heavy-tailed CH4 ebullition spikes.
        """
        if self.loss_type == 'huber':
            return nn.functional.huber_loss(
                prediction[mask], target[mask], delta=self.huber_delta)
        return nn.functional.mse_loss(prediction[mask], target[mask])

    def predict_windows(self, features, fch4, observed, timestamps):
        """Predict every position in supplied windows, in normalized units."""
        arrays = self.window_arrays(features, fch4, observed, timestamps)
        device = next(self.net_.parameters()).device
        self.net_.eval()
        with torch.inference_mode():
            static, values, flags = (torch.as_tensor(a, device=device) for a in arrays)
            return self.forward_windows(static, values, flags.bool()).float().cpu().numpy()

    def fit(self, X, y, sampling_pmf=None, device=None, checkpoint=None,
            seed=None, valid_set=None):
        """Train on X/y.

        seed      : seeds torch/numpy and the mask/shuffle streams (None keeps
                    the legacy fixed streams).
        valid_set : optional DataFrame (with FCH4). When given, early stopping
                    scores these rows exactly like inference (train rows are the
                    only anchors, every valid row is hidden) instead of the
                    internal last-10% single-centre check, and all training
                    centres are used for fitting.
        """
        import torch

        self._seed = seed
        if seed is not None:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed) % (2 ** 32))

        if sampling_pmf is None:
            sampling_pmf = _default_pmf(self.seq_len)
        else:
            sampling_pmf = np.asarray(sampling_pmf, dtype=np.float64)
            sampling_pmf = sampling_pmf / sampling_pmf.sum()

        steps, Xmet = self._prepare_features(X, fit=True)
        y_arr = np.asarray(y, dtype=np.float32)

        # Drop rows with NaN target (defensive; train.csv should be gap-free).
        valid = ~np.isnan(y_arr)
        if not valid.all():
            steps, Xmet, y_arr = steps[valid], Xmet[valid], y_arr[valid]

        # Sort the training observations by real time -> anchor sequence.
        order = np.argsort(steps, kind='stable')
        steps, Xmet, y_arr = steps[order], Xmet[order], y_arr[order]

        self._y_mean = float(y_arr.mean())
        self._y_std = float(y_arr.std()) + 1e-8
        fch4n = (y_arr - self._y_mean) / self._y_std

        # Persist the anchor sequence for inference.
        self._seq_steps = steps
        self._seq_Xmet = Xmet
        self._seq_fch4n = fch4n.astype(np.float32)

        n = len(steps)
        obs = np.ones(n, dtype=np.float32)

        # Time-ordered train/val split of the *centres* (windows may overlap the
        # boundary, but every centre's own FCH4 is masked, so there is no leak).
        use_valid = valid_set is not None and len(valid_set) > 0
        if use_valid:
            tr_centers = np.arange(n)
            val_centers = np.arange(min(n, 2))   # unused placeholder
        else:
            n_val = max(self.seq_len, int(n * 0.1))
            val_centers = np.arange(n - n_val, n)
            tr_centers = np.arange(0, n - n_val)
            if len(tr_centers) == 0:      # tiny site fallback
                tr_centers = np.arange(n)
                val_centers = np.arange(n)

        idx_tr = self._window_indices(tr_centers, n)
        idx_val = self._window_indices(val_centers, n)

        static_tr, fv_tr, ob_tr = self._gather_window(idx_tr, steps, Xmet, fch4n, obs)
        static_val, fv_val, ob_val = self._gather_window(idx_val, steps, Xmet, fch4n, obs)

        self.initialize_network(Xmet.shape[1], device or ('cuda' if torch.cuda.is_available() else 'cpu'))

        val_fn = self._make_valid_fn(valid_set) if use_valid else None
        had_pred_device = '_prediction_device' in self.__dict__
        if use_valid:
            self._prediction_device = str(self._device)
        try:
            self._train_loop(
                static_tr, fv_tr, ob_tr,
                static_val, fv_val, ob_val,
                sampling_pmf,
                checkpoint=checkpoint,
                val_fn=val_fn,
            )
        finally:
            if use_valid and not had_pred_device:
                self.__dict__.pop('_prediction_device', None)
        return self

    def _make_valid_fn(self, valid_set):
        """Validation MSE (normalised units) under inference conditions."""
        yv = np.asarray(valid_set['FCH4'], dtype=np.float64)
        ok = np.isfinite(yv)
        if not ok.any():
            raise ValueError('valid_set has no observed FCH4')

        def val_fn():
            pred = np.asarray(self.predict(valid_set), dtype=np.float64)
            diff = (pred[ok] - yv[ok]) / self._y_std
            return float(np.mean(diff * diff))

        return val_fn

    def set_anchors(self, X, y):
        """Replace the stored context with the observed rows of X/y.

        Used at gap-filling time to expose *all* observations (train + valid +
        test) as anchors without retraining. Scaler/imputer/network unchanged.
        """
        y_arr = np.asarray(y, dtype=np.float32)
        keep = np.isfinite(y_arr)
        steps, Xmet = self._prepare_features(X, fit=False)
        steps, Xmet, y_arr = steps[keep], Xmet[keep], y_arr[keep]
        order = np.argsort(steps, kind='stable')
        self._seq_steps = steps[order]
        self._seq_Xmet = Xmet[order]
        self._seq_fch4n = ((y_arr[order] - self._y_mean) / self._y_std
                           ).astype(np.float32)
        return self

    def _assemble_input(self, static, fv, provided):
        """Concatenate static block with the (masked) FCH4 channels."""
        import torch
        fch4_in = (fv * provided).unsqueeze(-1)
        flag = provided.float().unsqueeze(-1)
        return torch.cat([static, fch4_in, flag], dim=-1)

    def _train_loop(self, static_tr, fv_tr, ob_tr,
                    static_val, fv_val, ob_val, sampling_pmf,
                    checkpoint=None, stop_after_epoch=None, val_fn=None):
        import torch

        dev = self._device
        # Accept both the original arrays and lazy, site-separated windows.
        # Materialize one batch at a time, including validation, to bound memory.
        T = static_tr.shape[1]
        cpos = self._center_pos

        opt = optim.AdamW(self.net_.parameters(), lr=self.lr,
                          weight_decay=self.weight_decay)
        warmup = max(1, self.epochs // 10)
        warmup_sched = optim.lr_scheduler.LinearLR(
            opt, start_factor=0.1, end_factor=1.0, total_iters=warmup
        )
        plateau_sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)

        seed = getattr(self, '_seed', None)
        rng = np.random.default_rng(42 if seed is None else seed)
        mask_sampler = (_sample_gap_mask_fast if getattr(self, 'fast_mask', False)
                        else _sample_gap_mask)
        n_tr = len(static_tr)
        best_val = float('inf')
        best_state = None
        no_improve = 0
        first_epoch = 0
        history = []
        if checkpoint is not None:
            from pathlib import Path
            from fluxgapfill.experiments.network import load_torch, save_torch
            checkpoint = Path(checkpoint)
            if checkpoint.exists():
                saved = load_torch(checkpoint)
                self.net_.load_state_dict(saved['model'])
                opt.load_state_dict(saved['optimizer'])
                warmup_sched.load_state_dict(saved['warmup_scheduler'])
                plateau_sched.load_state_dict(saved['plateau_scheduler'])
                rng.bit_generator.state = saved['mask_rng']
                torch.set_rng_state(saved['torch_rng'])
                if dev.type == 'cuda' and saved['cuda_rng'] is not None:
                    torch.cuda.set_rng_state_all(saved['cuda_rng'])
                first_epoch = saved['epoch'] + 1
                best_val, best_state = saved['best_val'], saved['best_model']
                no_improve, history = saved['no_improve'], saved['history']
                if saved['complete']:
                    self.net_.load_state_dict(best_state)
                    return history

        cap = self.max_windows_per_epoch
        for epoch in range(first_epoch, self.epochs):
            self.net_.train()
            if hasattr(static_tr, 'epoch_indices'):
                perm = static_tr.epoch_indices(epoch, cap)
            else:
                perm = np.random.default_rng(
                    epoch if seed is None else (int(seed), epoch)
                ).permutation(n_tr)
                if cap is not None and cap < n_tr:
                    perm = perm[:cap]
            train_loss, updates = 0., 0
            for start in range(0, len(perm), self.batch_size):
                bidx = perm[start:start + self.batch_size]
                static_b = torch.from_numpy(static_tr[bidx]).to(dev)
                fv_b = torch.from_numpy(fv_tr[bidx]).to(dev)
                ob_b = torch.from_numpy(ob_tr[bidx]).to(dev)
                B = static_b.shape[0]

                # Build mask: centre always hidden, plus random consecutive runs.
                to_mask = np.zeros((B, T), dtype=bool)
                to_mask[:, cpos] = True
                for b in range(B):
                    pmf = sampling_pmf(int(bidx[b])) if callable(sampling_pmf) else sampling_pmf
                    to_mask[b] |= mask_sampler(T, pmf, self.mask_ratio, rng)
                to_mask_t = torch.from_numpy(to_mask).to(dev)

                ob_bool = ob_b.bool()
                provided = ob_bool & ~to_mask_t          # FCH4 shown to model
                loss_mask = ob_bool & to_mask_t          # positions to predict

                pred = self.forward_windows(static_b, fv_b, provided)
                if loss_mask.any():
                    loss = self.masked_loss(pred, fv_b, loss_mask)
                else:
                    continue

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
                train_loss += float(loss.detach().cpu())
                updates += 1

            # Validation: external valid set (inference conditions) when
            # supplied, otherwise mask only the centre of held-out windows.
            self.net_.eval()
            if val_fn is not None:
                val_loss = val_fn()
            else:
                with torch.no_grad():
                    val_sq = 0.0
                    val_cnt = 0
                    for vs in range(0, len(static_val), self.batch_size):
                        sl = slice(vs, vs + self.batch_size)
                        sb = torch.from_numpy(static_val[sl]).to(dev)
                        fb = torch.from_numpy(fv_val[sl]).to(dev)
                        obb = torch.from_numpy(ob_val[sl]).to(dev).bool()
                        prov = obb.clone()
                        prov[:, cpos] = False
                        pred = self.forward_windows(sb, fb, prov)[:, cpos]
                        tgt = fb[:, cpos]
                        m = obb[:, cpos]
                        if m.any():
                            diff = pred[m] - tgt[m]
                            val_sq += (diff * diff).sum().item()
                            val_cnt += int(m.sum().item())
                val_loss = val_sq / max(1, val_cnt)

            if epoch < warmup:
                warmup_sched.step()
            else:
                plateau_sched.step(val_loss)

            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.net_.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if not np.isfinite(val_loss):
                raise ValueError('Non-finite sequence validation loss')
            history.append({'epoch': epoch + 1, 'updates': updates,
                            'train_mse': train_loss / max(1, updates), 'validation_mse': val_loss})
            complete = epoch + 1 == self.epochs or no_improve >= self.patience
            if checkpoint is not None:
                save_torch(checkpoint, {
                    'model': self.net_.state_dict(), 'optimizer': opt.state_dict(),
                    'warmup_scheduler': warmup_sched.state_dict(),
                    'plateau_scheduler': plateau_sched.state_dict(),
                    'mask_rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state_all() if dev.type == 'cuda' else None,
                    'epoch': epoch, 'best_val': best_val, 'best_model': best_state,
                    'no_improve': no_improve, 'history': history, 'complete': complete})
                print(f'  {checkpoint.parent.name}: epoch {epoch + 1}/{self.epochs}, '
                      f'validation MSE={val_loss:.5g}', flush=True)
            if complete or (stop_after_epoch is not None and epoch + 1 >= stop_after_epoch):
                break

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return history

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X, query_indices=None) -> np.ndarray:
        """Fill FCH4 at the rows of X using stored training anchors as context.

        The query rows are merged with the training observations on the real
        time axis; each query's window therefore contains its true temporal
        neighbours.  Observed (training) FCH4 acts as an anchor; query FCH4 is
        never read.
        """
        import torch

        q_steps, q_Xmet = self._prepare_features(X, fit=False)
        nq = len(q_steps)
        if nq == 0:
            return np.array([], dtype=np.float32)
        selected = np.arange(nq) if query_indices is None else np.asarray(query_indices)
        if selected.ndim != 1 or (len(selected) and not np.issubdtype(selected.dtype, np.integer)):
            raise ValueError('query_indices must be a one-dimensional integer array')
        selected = selected.astype(np.int64)
        if len(np.unique(selected)) != len(selected) or np.any((selected < 0) | (selected >= nq)):
            raise ValueError('query_indices must be unique and within X')

        n_tr = len(self._seq_steps)

        all_steps = np.concatenate([self._seq_steps, q_steps])
        all_Xmet = np.vstack([self._seq_Xmet, q_Xmet])
        all_fch4 = np.concatenate([
            self._seq_fch4n, np.zeros(nq, dtype=np.float32)
        ])
        all_obs = np.concatenate([
            np.ones(n_tr, dtype=np.float32), np.zeros(nq, dtype=np.float32)
        ])
        # Query row identity (-1 for anchors) to recover original order.
        all_id = np.concatenate([
            np.full(n_tr, -1, dtype=np.int64), np.arange(nq, dtype=np.int64)
        ])

        order = np.argsort(all_steps, kind='stable')
        s_steps = all_steps[order]
        s_Xmet = all_Xmet[order]
        s_fch4 = all_fch4[order]
        s_obs = all_obs[order]
        s_id = all_id[order]

        n = len(s_steps)
        # Subset computation retains ALL query rows as hidden context, unlike
        # passing a shortened X, which would change the original windows.
        q_pos = np.where(np.isin(s_id, selected))[0]
        q_rowid = s_id[q_pos]                 # original query indices

        # Migrate model to the current device (handles CPU<->GPU host changes).
        target = torch.device(getattr(self, '_prediction_device', None)
                              or ('cuda' if torch.cuda.is_available() else 'cpu'))
        actual = next(self.net_.parameters()).device
        if actual != target:
            self.net_ = self.net_.to(target)
        self._device = target
        cpos = self._center_pos

        self.net_.eval()
        out = np.full(nq, np.nan, dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(q_pos), self.batch_size):
                centers = q_pos[start:start + self.batch_size]
                idx = self._window_indices(centers, n)
                static, fv, ob = self._gather_window(
                    idx, s_steps, s_Xmet, s_fch4, s_obs
                )
                static_t = torch.from_numpy(static).to(self._device)
                fv_t = torch.from_numpy(fv).to(self._device)
                ob_t = torch.from_numpy(ob).to(self._device)
                provided = ob_t.bool()        # anchors only; centre is unobserved
                pred = self.forward_windows(static_t, fv_t, provided)[:, cpos]
                out[q_rowid[start:start + len(centers)]] = pred.cpu().numpy()

        return out[selected] * self._y_std + self._y_mean

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def __getstate__(self):
        import copy
        state = self.__dict__.copy()
        if state.get('net_') is not None:
            state['net_'] = copy.deepcopy(state['net_']).cpu()
        state['_device'] = None
        return state

    @property
    def feature_importances(self):
        """Transformers expose no scalar per-feature importance."""
        return {}


# ---------------------------------------------------------------------------
# Concrete models
# ---------------------------------------------------------------------------

class FluxBERT(_FluxSeqBase):
    """Bidirectional sequence Transformer for gap-filling.

    Each prediction sees observed FCH4 from BOTH earlier and later time steps
    (masked at the target position), which is the ideal setting for filling an
    interior gap.
    """
    causal = False
    center_at_end = False


class FluxBiLSTM(_FluxSeqBase):
    """Bidirectional LSTM baseline sharing FluxBERT's exact window & mask layout."""
    causal = False
    center_at_end = False

    def initialize_network(self, n_features, device):
        self._device = torch.device(device)
        self.net_ = _BiLSTMEncoderModule(
            input_dim=n_features + 2 * self.n_time_freq + 2,
            d_model=self.d_model,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self._device)
        return self


class FluxGPT(_FluxSeqBase):
    """Causal sequence Transformer for gap-filling.

    Each prediction attends only to earlier time steps (the query sits at the
    end of its window), using past observed FCH4 as context — an
    autoregressive counterpart to FluxBERT.
    """
    causal = True
    center_at_end = True
    # Mask more positions than BERT: every masked token yields a next-value
    # loss from its past context, which a causal model needs for a strong
    # training signal.
    default_mask_ratio = 0.5


# ---------------------------------------------------------------------------
# FluxBERT v2 and size presets
# ---------------------------------------------------------------------------

class FluxBERTv2(FluxBERT):
    """FluxBERT with the cleaned pipeline and optional improvements.

    Differences from the legacy ``FluxBERT`` (``bert``):
      * clean_features: 'all' no longer contains TIMESTAMP_END/year, and the
        temporal trend column uses one global origin;
      * early stopping scores the fold's valid set under inference conditions;
      * per-fold seed (reproducible, more diverse ensemble members);
      * missing-driver flag channels; faster gap-mask sampling.
    Sub-classes below only change the network size / context length.
    """
    clean_features = True
    fast_mask = True
    missing_flags = True
    accepts_seed = True
    accepts_valid_set = True
    preset = {}

    def __init__(self, predictor_subset, cv=5, n_iter=20, inner_n_jobs=1,
                 **kwargs):
        merged = {**self.preset, **kwargs}
        super().__init__(predictor_subset, cv, n_iter, inner_n_jobs, **merged)


class FluxBERTv2_S(FluxBERTv2):
    preset = dict(d_model=64, nhead=4, num_layers=2, dim_feedforward=128)


class FluxBERTv2_M(FluxBERTv2):
    """Same size as the legacy default (96 / 4 heads / 3 layers)."""
    preset = {}


class FluxBERTv2_L(FluxBERTv2):
    preset = dict(d_model=192, nhead=8, num_layers=6, dim_feedforward=384,
                  lr=3e-4)


class FluxBERTv2_XL(FluxBERTv2):
    preset = dict(d_model=384, nhead=8, num_layers=8, dim_feedforward=768,
                  lr=2e-4)


class FluxBERTv2_M_ctx128(FluxBERTv2):
    """Default size, twice the context window."""
    preset = dict(seq_len=128)


class FluxBERTv2_M_ctx256(FluxBERTv2):
    preset = dict(seq_len=256)
