"""
FluxBERT: BERT-like Transformer model for flux gap-filling.

Motivation
----------
BERT pretraining is a natural fit for gap-filling:
  BERT masks tokens in a sentence and predicts them from context.
  Gap-filling masks FCH4 observations and predicts them from context.

This module implements a temporal Transformer encoder with two phases:

  1. Pretraining (self-supervised MLM analogue):
     Randomly masks positions in the meteorological feature sequence;
     the model learns to reconstruct them from bidirectional context.
     This forces it to learn diurnal cycles, cross-feature correlations,
     and seasonal structure before seeing any FCH4 labels.

  2. Fine-tuning (supervised):
     Predicts FCH4 at every position in a temporal context window,
     supervised against observed values. At inference, only the centre
     position is used, which has the most balanced past/future context.

Key advantage over point-in-time models (RF, XGBoost, Lasso, ANN):
  Bidirectional self-attention over a full-day context window (48 steps)
  lets the model exploit both earlier and later observations simultaneously,
  matching how human expert forecasters fill gaps.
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


# ---------------------------------------------------------------------------
# Window utilities
# ---------------------------------------------------------------------------

def _build_windows(X: np.ndarray, seq_len: int) -> np.ndarray:
    """
    Build centred sliding windows from a 2-D time-series array.

    Each output row i is a window of seq_len steps centred on X[i].
    Edge rows are padded by replicating the first/last observation.

    Uses numpy stride tricks to avoid a Python loop; materialises a copy.

    Parameters
    ----------
    X        : (n, n_features)  float32
    seq_len  : window length (works for both odd and even values)

    Returns
    -------
    windows  : (n, seq_len, n_features)  float32
    """
    n, n_feat = X.shape
    half  = seq_len // 2
    right = seq_len - half - 1

    Xp = np.concatenate([
        np.tile(X[:1],  (half,  1)),
        X,
        np.tile(X[-1:], (right, 1)),
    ], axis=0).astype(np.float32)  # (n + seq_len - 1, n_feat)

    # Vectorised sliding window via stride tricks
    s0, s1 = Xp.strides
    windows = np.lib.stride_tricks.as_strided(
        Xp,
        shape=(n, seq_len, n_feat),
        strides=(s0, s0, s1),
    )
    return windows.copy()  # materialise to avoid aliasing issues


def _build_y_windows(y: np.ndarray, seq_len: int) -> np.ndarray:
    """
    Build centred y windows matching _build_windows layout.

    Returns
    -------
    windows : (n, seq_len)  float32
    """
    n     = len(y)
    half  = seq_len // 2
    right = seq_len - half - 1

    yp = np.concatenate([
        np.repeat(y[:1],  half),
        y,
        np.repeat(y[-1:], right),
    ]).astype(np.float32)  # (n + seq_len - 1,)

    s0 = yp.strides[0]
    windows = np.lib.stride_tricks.as_strided(
        yp,
        shape=(n, seq_len),
        strides=(s0, s0),
    )
    return windows.copy()


# ---------------------------------------------------------------------------
# PyTorch module
# ---------------------------------------------------------------------------

class _SinusoidalPE(nn.Module):
    """Fixed sinusoidal positional encoding (no learnable parameters)."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
        return x + self.pe[:, : x.size(1)]


class _FluxBERTModule(nn.Module):
    """
    Bidirectional Transformer encoder for temporal flux sequences.

    Two forward modes
    -----------------
    pretrain_forward(x, bool_mask)
        Reconstructs input features at masked positions.
    forward(x)
        Predicts FCH4 at every temporal position.
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        seq_len: int = 48,
    ):
        super().__init__()
        self.seq_len = seq_len

        # Learnable [MASK] token – replaces masked feature vectors during pretraining.
        # Initialised with small noise so it is distinguishable from the
        # standardised data mean (which is 0).
        self.mask_token = nn.Parameter(torch.randn(1, 1, n_features) * 0.02)

        # Feature embedding: n_features → d_model
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_enc = _SinusoidalPE(d_model, max_len=seq_len + 8)

        # Transformer encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # Pretraining head: reconstruct input features
        self.pretrain_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, n_features),
        )

        # Prediction head: regress FCH4 at each position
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

    def _encode(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """(B, T, F) → (B, T, d_model)"""
        h = self.input_proj(x)
        h = self.pos_enc(h)
        return self.encoder(h)

    def pretrain_forward(
        self,
        x: 'torch.Tensor',
        bool_mask: 'torch.Tensor',
    ) -> 'torch.Tensor':
        """
        x         : (B, T, F)
        bool_mask : (B, T) – True at positions to be reconstructed
        Returns     (B, T, F) reconstructed features
        """
        m = bool_mask.unsqueeze(-1).float()           # (B, T, 1)
        x_in = x * (1.0 - m) + self.mask_token * m   # inject mask token
        h = self._encode(x_in)
        return self.pretrain_head(h)

    def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """
        x : (B, T, F)
        Returns (B, T) – FCH4 prediction at every temporal position
        """
        h = self._encode(x)
        return self.pred_head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# BaseModel subclass
# ---------------------------------------------------------------------------

class FluxBERT(BaseModel):
    """
    BERT-like Transformer gap-filling model.

    Differences from the point-in-time models (Lasso / RF / XGBoost / ANN):
      • Uses a sliding temporal window (default 48 steps = 1 day) so each
        prediction is informed by surrounding meteorological context.
      • Bidirectional attention: past AND future observations contribute equally.
      • Optional self-supervised pretraining on masked feature reconstruction
        mirrors BERT's MLM objective and improves representations, especially
        on sites with limited labelled FCH4 data.
      • No RandomizedSearchCV loop; hyperparameters are fixed but can be tuned
        by the caller.

    Parameters
    ----------
    predictor_subset : list[str]
        Feature names (passed through from train.py).
    seq_len : int
        Context window length.  48 ≈ 1 day at 30-min resolution.
    d_model : int
        Transformer hidden dimension.
    nhead : int
        Number of attention heads (must divide d_model).
    num_layers : int
        Number of Transformer encoder layers.
    dim_feedforward : int
        Inner width of the feed-forward sub-layer.
    pretrain_epochs : int
        Epochs for self-supervised masked-feature pretraining (0 to skip).
    finetune_epochs : int
        Maximum epochs for supervised FCH4 fine-tuning.
    pretrain_mask_ratio : float
        Fraction of temporal positions masked during pretraining.
    batch_size : int
        Mini-batch size for both phases.
    lr : float
        AdamW learning rate.
    do_pretrain : bool
        Whether to run the self-supervised pretraining phase.
    patience : int
        Early-stopping patience in fine-tuning epochs.
    """

    def __init__(
        self,
        predictor_subset,
        cv: int = 5,
        n_iter: int = 20,
        inner_n_jobs: int = 1,
        seq_len: int = 48,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        pretrain_epochs: int = 20,
        finetune_epochs: int = 60,
        pretrain_mask_ratio: float = 0.15,
        batch_size: int = 512,
        lr: float = 1e-3,
        do_pretrain: bool = True,
        patience: int = 10,
    ):
        super().__init__(predictor_subset, cv, n_iter, inner_n_jobs)

        if not _TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required for FluxBERT. "
                "Install with: pip install torch"
            )

        self.seq_len = seq_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.pretrain_epochs = pretrain_epochs
        self.finetune_epochs = finetune_epochs
        self.pretrain_mask_ratio = pretrain_mask_ratio
        self.batch_size = batch_size
        self.lr = lr
        self.do_pretrain = do_pretrain
        self.patience = patience

        # Keeps BaseModel.predict from trying to use a scaler it didn't fit.
        # FluxBERT manages its own scaler_ internally.
        self.scaler = None

        # Fitted attributes (all set during fit())
        self.bert_   = None
        self._device = None
        self.scaler_ = StandardScaler()
        self._y_mean = 0.0
        self._y_std  = 1.0

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, X, y):
        """
        Train FluxBERT.

        Steps
        -----
        1. Shared preprocessing (temporal features, wind encoding, imputation).
        2. Drop NaN target rows (defensive; training CSVs should be gap-free).
        3. StandardScaler + target normalisation.
        4. Split train/val BEFORE windowing to prevent context-window leakage.
        5. Build centred sliding windows for each split.
        6. (Optional) Self-supervised masked-feature pretraining on train split.
        7. Supervised FCH4 fine-tuning with batched validation + early stopping.
        """
        import torch

        X = self.preprocess(X)
        X = self.impute(X)                      # sets self.imputer, self._dropped_nan_cols
        self.predictors = X.columns.tolist()

        X_arr = self.scaler_.fit_transform(X.values).astype(np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        # Drop rows where target is NaN (defensive)
        valid_mask = ~np.isnan(y_arr)
        if not valid_mask.all():
            X_arr = X_arr[valid_mask]
            y_arr = y_arr[valid_mask]

        self._y_mean = float(y_arr.mean())
        self._y_std  = float(y_arr.std()) + 1e-8
        y_norm = (y_arr - self._y_mean) / self._y_std

        # --- Train / val split BEFORE windowing -------------------------
        # A buffer of seq_len//2 rows is removed between the two halves to
        # prevent any training window from overlapping with the val range.
        n     = len(X_arr)
        val_n = max(self.seq_len, int(n * 0.1))
        buf   = self.seq_len // 2
        tr_end = n - val_n - buf            # exclusive upper bound for training

        X_tr,  X_val  = X_arr[:tr_end],  X_arr[-val_n:]
        y_tr,  y_val  = y_norm[:tr_end],  y_norm[-val_n:]

        X_win_tr  = _build_windows(X_tr,  self.seq_len)
        y_win_tr  = _build_y_windows(y_tr, self.seq_len)
        X_win_val = _build_windows(X_val, self.seq_len)
        y_win_val = _build_y_windows(y_val, self.seq_len)

        # --- Model ---
        self._device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.bert_ = _FluxBERTModule(
            n_features=X_arr.shape[1],
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            seq_len=self.seq_len,
        ).to(self._device)

        if self.do_pretrain and self.pretrain_epochs > 0:
            self._run_pretrain(X_win_tr)            # train split only

        self._run_finetune(X_win_tr, y_win_tr, X_win_val, y_win_val)
        return self

    def _run_pretrain(self, X_win: np.ndarray):
        """
        Self-supervised masked-feature reconstruction.

        Randomly masks pretrain_mask_ratio of temporal positions; the
        Transformer must reconstruct the original features at those positions
        from the unmasked context.  Analogous to BERT's MLM objective.
        """
        import torch

        # Pin all data to device once — avoids per-batch transfer overhead on CPU
        Xt  = torch.tensor(X_win, device=self._device)
        n   = len(Xt)
        opt  = optim.AdamW(self.bert_.parameters(), lr=self.lr, weight_decay=0.01)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.pretrain_epochs)

        self.bert_.train()
        for _ in range(self.pretrain_epochs):
            perm = torch.randperm(n, device=self._device)
            for start in range(0, n, self.batch_size):
                bx   = Xt[perm[start: start + self.batch_size]]
                mask = torch.rand(bx.shape[:2], device=self._device) < self.pretrain_mask_ratio
                recon = self.bert_.pretrain_forward(bx, mask)

                m_exp = mask.unsqueeze(-1).expand_as(recon)
                loss  = nn.functional.mse_loss(recon[m_exp], bx[m_exp])

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.bert_.parameters(), 1.0)
                opt.step()
            sched.step()

    def _run_finetune(
        self,
        X_win: np.ndarray, y_win: np.ndarray,
        X_win_val: np.ndarray, y_win_val: np.ndarray,
    ):
        """
        Supervised FCH4 fine-tuning.

        Predicts FCH4 at every position in each window (not just the centre)
        to maximise supervision signal.  Best weights are restored after
        early stopping.  Validation forward pass is batched to avoid OOM.
        """
        import torch

        # Pin all data to device once for fast random access
        Xtr  = torch.tensor(X_win,     device=self._device)
        ytr  = torch.tensor(y_win,     device=self._device)
        Xval = torch.tensor(X_win_val, device=self._device)
        yval = torch.tensor(y_win_val, device=self._device)

        n_tr = len(Xtr)
        opt  = optim.AdamW(self.bert_.parameters(), lr=self.lr, weight_decay=0.01)
        sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)

        best_val   = float('inf')
        best_state = None
        no_improve = 0

        for _ in range(self.finetune_epochs):
            self.bert_.train()
            perm = torch.randperm(n_tr, device=self._device)
            for start in range(0, n_tr, self.batch_size):
                idx  = perm[start: start + self.batch_size]
                bx, by = Xtr[idx], ytr[idx]
                pred = self.bert_(bx)                       # (B, T)
                loss = nn.functional.mse_loss(pred, by)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.bert_.parameters(), 1.0)
                opt.step()

            # Batched validation to avoid OOM on large val sets
            self.bert_.eval()
            val_sq_sum = 0.0
            val_count  = 0
            with torch.no_grad():
                for vs in range(0, len(Xval), self.batch_size):
                    vx = Xval[vs: vs + self.batch_size]
                    vy = yval[vs: vs + self.batch_size]
                    diff = self.bert_(vx) - vy
                    val_sq_sum += (diff * diff).sum().item()
                    val_count  += diff.numel()
            val_loss = val_sq_sum / val_count

            sched.step(val_loss)

            if val_loss < best_val:
                best_val   = val_loss
                best_state = {k: v.clone() for k, v in self.bert_.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_state is not None:
            self.bert_.load_state_dict(best_state)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X) -> np.ndarray:
        """
        Predict FCH4 using centred context windows.

        For each test time step, a window of seq_len consecutive feature
        vectors (the step plus its temporal neighbours) is fed to the
        Transformer; the output at the centre position is returned.
        """
        import warnings
        import torch

        X = self.preprocess(X)
        dropped = getattr(self, '_dropped_nan_cols', [])
        if dropped:
            X = X.drop(columns=[c for c in dropped if c in X.columns])
        if self.imputer is not None:
            X = pd.DataFrame(
                self.imputer.transform(X), index=X.index, columns=X.columns
            )

        # Guarantee column order consistent with training.
        # Fill missing columns with the training-time mean (in original feature
        # space) so that after standardisation they become 0 rather than the
        # wrong value.
        for i, c in enumerate(self.predictors):
            if c not in X.columns:
                X[c] = float(self.scaler_.mean_[i])
        X = X[self.predictors]

        if len(X) < self.seq_len:
            warnings.warn(
                f"FluxBERT.predict received {len(X)} rows which is less than "
                f"seq_len={self.seq_len}.  Predictions will rely heavily on "
                "edge-padding and may be unreliable.",
                UserWarning,
                stacklevel=2,
            )

        X_arr = self.scaler_.transform(X.values).astype(np.float32)
        X_win = _build_windows(X_arr, self.seq_len)   # (n, T, F)
        center = self.seq_len // 2

        # Migrate model to current device (handles GPU→CPU on reload)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device != self._device:
            self.bert_ = self.bert_.to(device)
            self._device = device

        self.bert_.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X_win), self.batch_size):
                batch = torch.tensor(X_win[i: i + self.batch_size], device=self._device)
                out   = self.bert_(batch)              # (B, T)
                preds.append(out[:, center].cpu().numpy())

        return np.concatenate(preds) * self._y_std + self._y_mean

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def __getstate__(self):
        """Move model to CPU before pickling so it loads on any host."""
        state = self.__dict__.copy()
        if state.get('bert_') is not None:
            state['bert_'] = state['bert_'].cpu()
        state['_device'] = None   # will be re-detected in predict()
        return state

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    @property
    def feature_importances(self):
        """Transformer has no scalar per-feature importance; returns empty dict."""
        return {}
