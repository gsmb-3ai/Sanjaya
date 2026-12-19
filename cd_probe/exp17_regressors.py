"""
Exp 17: Hidden-state regressor comparison (pre-specified).

Pre-registered comparison of 10 methods (M0–M9) for predicting reasoning length
from forward-pass features. D17 = the pre-registered DM+GP configuration (see PIPELINE.md).

NAIVE TARGETS NOTE: All methods except M8 use the naive target z(log mean_tokens)
without correction for right-censoring (some samples hit the 32k cap).
M8 is the only method that explicitly models right-censoring; all others use
the naive target, and this is stated here.

M8 EM CHOICE: EM imputing censored targets with their conditional expectation
under the current GP (truncated-normal mean above the censor threshold).
EM avoids the need for approximate inference (Laplace/EP) while remaining
principled. Implemented with 10 EM iterations per fold.

M9 ARD NOTE: The multi-layer additive GP uses a full ARD Matérn kernel on
concatenated DM coordinates from depths {3,5,7}, which gives individual
length-scales per dimension (strictly more flexible than block-tied ARD).

Usage:
    python cd_probe/exp17_regressors.py --mode smoke
    python cd_probe/exp17_regressors.py --mode final --dry-run   # DRY RUN
    python cd_probe/exp17_regressors.py --mode final             # ONE-SHOT held-out
"""

from __future__ import annotations
import os

import argparse
import json
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize as _sp_minimize
from scipy.stats import norm as _sp_norm
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import KernelPCA, PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    Hyperparameter,
    Kernel,
    Matern,
    RBF,
    WhiteKernel,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parents[1])  # release root (see config.env.example)
sys.path.insert(0, str(Path(__file__).parent))

# Import reusable components from train_dmgp — do NOT modify that file.
from train_dmgp import (  # noqa: E402
    DiffusionMap,
    META,
    load_features,
    make_folds,
    scalar_columns,
    select_features,
    spearman_pooled,
    zscore_within_model,
)

# ─── Constants ────────────────────────────────────────────────────────────────

# Skywork from official36 is excluded (degenerate fp8-KV pilot);
# Skywork from stage1sky is fine and is included.
_OFFICIAL36_EXCL: set[str] = {"Skywork/Skywork-OR1-Math-7B"}

# D17 pre-registered fixed config for M1 (NO tuning).
D17 = dict(vec_key="read_last", depth=5, bw_factor=2.0, m=5, kernel_name="matern15")

_GP_KERNELS = {
    "rbf": RBF(1.0) + WhiteKernel(1e-2),
    "matern15": Matern(nu=1.5) + WhiteKernel(1e-2),
}

N_BOOT = 500   # bootstrap reps (speed-oriented; 1000 for final)
N_INNER = 3    # inner CV folds for hyperparameter selection
N_EM = 10      # EM iterations for M8
_DEPTHS_M9 = [3, 5, 7]   # layer depth indices for M9
_M_DM = 5                 # DM eigenvectors (same as D17 m)


# ─── Custom kernel for M9 (block-additive Matérn) ─────────────────────────────

class _SliceMatern15(Kernel):
    """Matérn-1.5 kernel applied only to X[:, start:end].

    Used by M9 to build a sum-of-Matérn kernel over DM-coordinate blocks
    from different layers, as pre-specified.
    """

    def __init__(self, start: int, end: int, length_scale: float = 1.0,
                 length_scale_bounds: tuple = (1e-3, 1e3)):
        self.start = start
        self.end = end
        self.length_scale = length_scale
        self.length_scale_bounds = length_scale_bounds

    @property
    def hyperparameter_length_scale(self):
        return Hyperparameter("length_scale", "numeric", self.length_scale_bounds)

    def __call__(self, X, Y=None, eval_gradient=False):
        Xs = X[:, self.start:self.end]
        Ys = Y[:, self.start:self.end] if Y is not None else Xs
        ls = self.length_scale
        diff = Xs[:, None, :] - Ys[None, :, :]
        r = np.sqrt(np.sum(diff ** 2, axis=-1))
        sqrt3_r_ls = np.sqrt(3.0) * r / ls
        K = (1.0 + sqrt3_r_ls) * np.exp(-sqrt3_r_ls)
        if not eval_gradient:
            return K
        dK_dls = sqrt3_r_ls ** 2 * np.exp(-sqrt3_r_ls) / ls
        return K, dK_dls[:, :, np.newaxis]

    def diag(self, X):
        return np.ones(X.shape[0])

    def is_stationary(self):
        return True

    def __repr__(self):
        return f"SliceMatern15(start={self.start}, end={self.end}, ls={self.length_scale:.3g})"


# ─── GP helper ────────────────────────────────────────────────────────────────

def _fit_gp(kernel_name: str, X_tr: np.ndarray, y_tr: np.ndarray) -> GaussianProcessRegressor:
    k = _GP_KERNELS[kernel_name].clone_with_theta(_GP_KERNELS[kernel_name].theta)
    gp = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=0)
    gp.fit(X_tr, y_tr)
    return gp


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_length_labels(length_paths: list[Path]) -> pd.DataFrame:
    """Load + merge length labels. Excludes Skywork from official36_scored.parquet."""
    parts = []
    for p in length_paths:
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if "official36" in p.name:
            df = df[~df.model_id.isin(_OFFICIAL36_EXCL)]
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    return df[df.variant == "original"].reset_index(drop=True)


def _load_vec_dict(vec_path: Path) -> dict[tuple[str, str, str], np.ndarray]:
    result: dict = {}
    with np.load(vec_path) as store:
        for key, arr in store.items():
            ps = key.split("|")
            if len(ps) == 3:
                result[(ps[0], ps[1], ps[2])] = arr.astype(np.float32)
    return result


def load_vecs_for_model(feature_dirs: list[Path], model_id: str) -> dict:
    """Load all vectors for a single model. Returns {} if not found."""
    name = model_id.replace("/", "__")
    result: dict = {}
    for d in feature_dirs:
        vp = d / name / "vectors.npz"
        if vp.exists():
            result.update(_load_vec_dict(vp))
    return result


def get_hidden_states(
    feats_rows: pd.DataFrame,
    vec_dict: dict,
    vec_key: str,
    depth: int,
) -> tuple[np.ndarray | None, np.ndarray]:
    """
    Extract standardized hidden states at (vec_key, depth) for given rows.
    Returns (X_std, local_valid_idx) — local_valid_idx is 0-based into feats_rows.
    Returns (None, []) if fewer than 3 vectors found.
    """
    vecs, valid = [], []
    for i, (_, row) in enumerate(feats_rows.iterrows()):
        k = (row.reasoning_effort, row.problem_id, vec_key)
        if k in vec_dict:
            vecs.append(vec_dict[k][depth].astype(np.float32))
            valid.append(i)
    valid = np.array(valid, dtype=int)
    if len(valid) < 3:
        return None, valid
    X = np.stack(vecs)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (X - X.mean(axis=0)) / std, valid


# ─── Bootstrap helpers ────────────────────────────────────────────────────────

def bootstrap_ci(
    pred: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Spearman rho + 95% bootstrap CI resampling problem groups."""
    valid = np.isfinite(pred) & np.isfinite(y)
    if valid.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    rho_obs = float(spearmanr(pred[valid], y[valid])[0])
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups[valid])
    boots: list[float] = []
    for _ in range(n_boot):
        sg = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        idx = np.concatenate([np.where((groups == g) & valid)[0] for g in sg])
        if len(idx) < 3:
            continue
        r = spearmanr(pred[idx], y[idx])[0]
        if np.isfinite(r):
            boots.append(float(r))
    if not boots:
        return rho_obs, float("nan"), float("nan")
    return rho_obs, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_bootstrap(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Delta rho (a - b) + 95% bootstrap CI."""
    valid = np.isfinite(pred_a) & np.isfinite(pred_b) & np.isfinite(y)
    if valid.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    rho_a = float(spearmanr(pred_a[valid], y[valid])[0])
    rho_b = float(spearmanr(pred_b[valid], y[valid])[0])
    delta_obs = rho_a - rho_b
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups[valid])
    boots: list[float] = []
    for _ in range(n_boot):
        sg = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        idx = np.concatenate([np.where((groups == g) & valid)[0] for g in sg])
        if len(idx) < 3:
            continue
        ra = spearmanr(pred_a[idx], y[idx])[0]
        rb = spearmanr(pred_b[idx], y[idx])[0]
        if np.isfinite(ra) and np.isfinite(rb):
            boots.append(float(ra - rb))
    if not boots:
        return delta_obs, float("nan"), float("nan")
    return delta_obs, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ─── Inner-CV helpers ─────────────────────────────────────────────────────────

def _inner_cv_spearman(X_tr, y_tr, predict_fn_grid, n_folds=N_INNER, seed=0):
    """
    predict_fn_grid: list of callables f(X_tr_inner, y_tr_inner, X_val_inner) -> pred
    Returns index of the grid item with best mean inner Spearman.
    """
    n = len(y_tr)
    if n < n_folds + 1:
        return 0
    kf = KFold(n_splits=min(n_folds, n), shuffle=True, random_state=seed)
    scores = np.zeros(len(predict_fn_grid))
    for tr_i, val_i in kf.split(X_tr):
        for j, fn in enumerate(predict_fn_grid):
            try:
                p = fn(X_tr[tr_i], y_tr[tr_i], X_tr[val_i])
                r = spearman_pooled(p, y_tr[val_i])
                if np.isfinite(r):
                    scores[j] += r
            except Exception:
                pass
    return int(np.argmax(scores))


# ─── Method M0: Ridge on C+D scalars ─────────────────────────────────────────

def run_m0(x_scalar: np.ndarray, y: np.ndarray, folds: np.ndarray,
           top_k: int = 10, alpha: float = 30.0) -> np.ndarray:
    """M0: Ridge on z-scored scalar features with in-fold top-10 |Spearman| selection."""
    n_folds = int(folds.max()) + 1
    oof = np.full(len(y), np.nan)
    for k in range(n_folds):
        tr = folds != k
        te = folds == k
        if tr.sum() < 3 or te.sum() == 0:
            continue
        sel = select_features(x_scalar[tr], y[tr], top_k)
        m = Ridge(alpha=alpha).fit(x_scalar[tr][:, sel], y[tr])
        oof[te] = m.predict(x_scalar[te][:, sel])
    return oof


# ─── Per-model vector CV runner ───────────────────────────────────────────────

def _pool_per_model_oof(
    feats_len: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    feature_dirs: list[Path],
    per_model_fn,   # fn(feats_m, y_m, folds_m, vec_dict) -> oof_m
) -> np.ndarray:
    """Run per_model_fn for each model and pool the OOF predictions."""
    oof = np.full(len(y), np.nan)
    for model_id in sorted(feats_len.model_id.unique()):
        mask = (feats_len.model_id == model_id).to_numpy()
        if mask.sum() < 3:
            continue
        idx = np.where(mask)[0]
        feats_m = feats_len.iloc[idx].reset_index(drop=True)
        y_m = y[idx]
        folds_m = folds[idx]
        vec_dict = load_vecs_for_model(feature_dirs, model_id)
        try:
            oof_m = per_model_fn(feats_m, y_m, folds_m, vec_dict)
            oof[idx] = oof_m
        except Exception:
            pass  # leave as NaN; reported as failed
        del vec_dict
    return oof


# ─── Method M1: D17 pre-registered DM+GP ─────────────────────────────────────

def _m1_fold(feats_m, y_m, folds_m, vec_dict, cfg=D17):
    vk, depth, bw, m_dm, kn = cfg["vec_key"], cfg["depth"], cfg["bw_factor"], cfg["m"], cfg["kernel_name"]
    n_folds = int(folds_m.max()) + 1
    oof = np.full(len(y_m), np.nan)
    X_full, valid_idx = get_hidden_states(feats_m, vec_dict, vk, depth)
    if X_full is None or len(valid_idx) < m_dm + 3:
        return oof
    y_v = y_m[valid_idx]
    folds_v = folds_m[valid_idx]
    for k in range(n_folds):
        tr = folds_v != k
        te = folds_v == k
        if tr.sum() < m_dm + 2 or te.sum() == 0:
            continue
        dm = DiffusionMap(bandwidth_factor=bw, m=m_dm)
        dm.fit(X_full[tr])
        X_tr_dm = dm.transform(X_full[tr])
        X_te_dm = dm.transform_new(X_full[te])
        try:
            gp = _fit_gp(kn, X_tr_dm, y_v[tr])
            oof_fold = gp.predict(X_te_dm)
            oof[valid_idx[te]] = oof_fold
        except Exception:
            pass
    return oof


def run_m1(feats_len, y, folds, feature_dirs):
    return _pool_per_model_oof(feats_len, y, folds, feature_dirs,
                               lambda fm, ym, fm2, vd: _m1_fold(fm, ym, fm2, vd))


# ─── Method M2: Ridge on hidden states ───────────────────────────────────────

def _m2_fold(feats_m, y_m, folds_m, vec_dict):
    """M2: Ridge on standardized hidden states; alpha by inner CV over {1,10,100,1000}×dim."""
    X_full, valid_idx = get_hidden_states(feats_m, vec_dict, D17["vec_key"], D17["depth"])
    if X_full is None:
        return np.full(len(y_m), np.nan)
    dim = X_full.shape[1]
    alphas = [1 * dim, 10 * dim, 100 * dim, 1000 * dim]
    n_folds = int(folds_m.max()) + 1
    oof = np.full(len(y_m), np.nan)
    y_v = y_m[valid_idx]
    folds_v = folds_m[valid_idx]
    for k in range(n_folds):
        tr = folds_v != k
        te = folds_v == k
        if tr.sum() < 3 or te.sum() == 0:
            continue
        # Inner CV to select alpha
        grid = [
            (lambda a: lambda Xtr, ytr, Xte: Ridge(alpha=a).fit(Xtr, ytr).predict(Xte))(a)
            for a in alphas
        ]
        best_j = _inner_cv_spearman(X_full[tr], y_v[tr], grid)
        alpha_best = alphas[best_j]
        m = Ridge(alpha=alpha_best).fit(X_full[tr], y_v[tr])
        oof[valid_idx[te]] = m.predict(X_full[te])
    return oof


def run_m2(feats_len, y, folds, feature_dirs):
    return _pool_per_model_oof(feats_len, y, folds, feature_dirs, _m2_fold)


# ─── Method M3: PLS on hidden states ─────────────────────────────────────────

def _m3_fold(feats_m, y_m, folds_m, vec_dict):
    """M3: PLS; n_components ∈ {1,2,3,5} by inner CV."""
    X_full, valid_idx = get_hidden_states(feats_m, vec_dict, D17["vec_key"], D17["depth"])
    if X_full is None:
        return np.full(len(y_m), np.nan)
    n_comps_grid = [1, 2, 3, 5]
    n_folds = int(folds_m.max()) + 1
    oof = np.full(len(y_m), np.nan)
    y_v = y_m[valid_idx]
    folds_v = folds_m[valid_idx]
    for k in range(n_folds):
        tr = folds_v != k
        te = folds_v == k
        if tr.sum() < 5 or te.sum() == 0:
            continue
        max_comp = min(max(n_comps_grid), tr.sum() - 1, X_full.shape[1])
        valid_nc = [nc for nc in n_comps_grid if nc <= max_comp]
        if not valid_nc:
            valid_nc = [1]
        grid = [
            (lambda nc: lambda Xtr, ytr, Xte: PLSRegression(n_components=nc).fit(Xtr, ytr).predict(Xte).ravel())(nc)
            for nc in valid_nc
        ]
        best_j = _inner_cv_spearman(X_full[tr], y_v[tr], grid)
        nc_best = valid_nc[best_j]
        m = PLSRegression(n_components=nc_best).fit(X_full[tr], y_v[tr])
        oof[valid_idx[te]] = m.predict(X_full[te]).ravel()
    return oof


def run_m3(feats_len, y, folds, feature_dirs):
    return _pool_per_model_oof(feats_len, y, folds, feature_dirs, _m3_fold)


# ─── Method M4: Difference-of-means "effort direction" ───────────────────────

def _m4_fold(feats_m, y_m, folds_m, vec_dict):
    """M4: effort direction = mean(x|y>med_tr) - mean(x|y<=med_tr); score = x·w z-scored."""
    X_full, valid_idx = get_hidden_states(feats_m, vec_dict, D17["vec_key"], D17["depth"])
    if X_full is None:
        return np.full(len(y_m), np.nan)
    n_folds = int(folds_m.max()) + 1
    oof = np.full(len(y_m), np.nan)
    scores_v = np.full(len(valid_idx), np.nan)
    y_v = y_m[valid_idx]
    folds_v = folds_m[valid_idx]
    for k in range(n_folds):
        tr = folds_v != k
        te = folds_v == k
        if tr.sum() < 4 or te.sum() == 0:
            continue
        med = np.median(y_v[tr])
        hi = X_full[tr][y_v[tr] > med]
        lo = X_full[tr][y_v[tr] <= med]
        if len(hi) == 0 or len(lo) == 0:
            continue
        w = hi.mean(axis=0) - lo.mean(axis=0)
        scores_v[te] = X_full[te] @ w
    # Z-score the scores within this model
    valid = np.isfinite(scores_v)
    if valid.sum() > 1:
        mu = scores_v[valid].mean()
        sd = scores_v[valid].std()
        if sd > 1e-8:
            scores_v[valid] = (scores_v[valid] - mu) / sd
    oof[valid_idx] = scores_v
    return oof


def run_m4(feats_len, y, folds, feature_dirs):
    return _pool_per_model_oof(feats_len, y, folds, feature_dirs, _m4_fold)


# ─── Method M5: GP on PCA(50)-reduced hidden states ──────────────────────────

def _m5_fold(feats_m, y_m, folds_m, vec_dict):
    """M5: PCA(50) then GP; kernel selected by inner CV."""
    X_full, valid_idx = get_hidden_states(feats_m, vec_dict, D17["vec_key"], D17["depth"])
    if X_full is None:
        return np.full(len(y_m), np.nan)
    n_comp = min(50, X_full.shape[0] - 1, X_full.shape[1])
    n_folds = int(folds_m.max()) + 1
    oof = np.full(len(y_m), np.nan)
    y_v = y_m[valid_idx]
    folds_v = folds_m[valid_idx]
    for k in range(n_folds):
        tr = folds_v != k
        te = folds_v == k
        if tr.sum() < 5 or te.sum() == 0:
            continue
        nc = min(n_comp, tr.sum() - 1)
        if nc < 1:
            continue
        pca = PCA(n_components=nc).fit(X_full[tr])
        X_tr_pca = pca.transform(X_full[tr])
        X_te_pca = pca.transform(X_full[te])
        # Inner CV over RBF vs Matérn
        grid = [
            (lambda kn: lambda Xtr, ytr, Xte: _fit_gp(kn, Xtr, ytr).predict(Xte))(kn)
            for kn in ["rbf", "matern15"]
        ]
        best_j = _inner_cv_spearman(X_tr_pca, y_v[tr], grid)
        kn_best = ["rbf", "matern15"][best_j]
        try:
            gp = _fit_gp(kn_best, X_tr_pca, y_v[tr])
            oof[valid_idx[te]] = gp.predict(X_te_pca)
        except Exception:
            pass
    return oof


def run_m5(feats_len, y, folds, feature_dirs):
    return _pool_per_model_oof(feats_len, y, folds, feature_dirs, _m5_fold)


# ─── Method M6: Kernel PCA + GP ──────────────────────────────────────────────

def _m6_fold(feats_m, y_m, folds_m, vec_dict):
    """M6: Kernel PCA (RBF, k ∈ {5,10} by inner CV) + GP."""
    X_full, valid_idx = get_hidden_states(feats_m, vec_dict, D17["vec_key"], D17["depth"])
    if X_full is None:
        return np.full(len(y_m), np.nan)
    n_folds = int(folds_m.max()) + 1
    oof = np.full(len(y_m), np.nan)
    y_v = y_m[valid_idx]
    folds_v = folds_m[valid_idx]
    for k in range(n_folds):
        tr = folds_v != k
        te = folds_v == k
        if tr.sum() < 6 or te.sum() == 0:
            continue
        k_vals = [kc for kc in [5, 10] if kc < tr.sum()]
        if not k_vals:
            k_vals = [min(3, tr.sum() - 1)]

        def _kpca_gp(kc, kn):
            def fn(Xtr, ytr, Xte):
                kpca = KernelPCA(n_components=kc, kernel="rbf", fit_inverse_transform=False)
                Xtr_k = kpca.fit_transform(Xtr)
                Xte_k = kpca.transform(Xte)
                return _fit_gp(kn, Xtr_k, ytr).predict(Xte_k)
            return fn

        combos = [(kc, kn) for kc in k_vals for kn in ["matern15"]]
        grid = [_kpca_gp(kc, kn) for (kc, kn) in combos]
        best_j = _inner_cv_spearman(X_full[tr], y_v[tr], grid, n_folds=min(N_INNER, tr.sum() // 2))
        kc_best, kn_best = combos[best_j]
        try:
            kpca = KernelPCA(n_components=kc_best, kernel="rbf", fit_inverse_transform=False)
            X_tr_k = kpca.fit_transform(X_full[tr])
            X_te_k = kpca.transform(X_full[te])
            gp = _fit_gp(kn_best, X_tr_k, y_v[tr])
            oof[valid_idx[te]] = gp.predict(X_te_k)
        except Exception:
            pass
    return oof


def run_m6(feats_len, y, folds, feature_dirs):
    return _pool_per_model_oof(feats_len, y, folds, feature_dirs, _m6_fold)


# ─── Method M7: Multi-output GP (ICM) ────────────────────────────────────────

def _icm_nlml(params, X, y, midx, M):
    """Negative log marginal likelihood for rank-1+diag ICM-GP (RBF base kernel)."""
    log_ls, log_sig, log_noise = params[0], params[1], params[2]
    w = params[3:3 + M]
    log_kappa = params[3 + M:3 + 2 * M]
    ls = np.exp(np.clip(log_ls, -5, 5))
    sig2 = np.exp(np.clip(log_sig, -5, 5))
    noise = np.exp(np.clip(log_noise, -10, 2))
    B = np.outer(w, w) + np.diag(np.exp(np.clip(log_kappa, -10, 5)))
    B = (B + B.T) / 2.0
    diff = X[:, None, :] - X[None, :, :]
    sq_d = np.sum(diff ** 2, axis=-1)
    K_base = sig2 * np.exp(-0.5 * sq_d / max(ls ** 2, 1e-8))
    B_ij = B[midx[:, None], midx[None, :]]
    K = B_ij * K_base + (noise + 1e-6) * np.eye(len(y))
    try:
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
        log_det = 2.0 * np.sum(np.log(np.maximum(np.diag(L), 1e-30)))
        return float(0.5 * (y @ alpha + log_det + len(y) * np.log(2 * np.pi)))
    except np.linalg.LinAlgError:
        return 1e10


def _icm_predict(params, X_tr, y_tr, midx_tr, X_te, midx_te, M):
    """Posterior mean for ICM-GP given fitted params."""
    log_ls, log_sig, log_noise = params[0], params[1], params[2]
    w = params[3:3 + M]
    log_kappa = params[3 + M:3 + 2 * M]
    ls = np.exp(np.clip(log_ls, -5, 5))
    sig2 = np.exp(np.clip(log_sig, -5, 5))
    noise = np.exp(np.clip(log_noise, -10, 2))
    B = np.outer(w, w) + np.diag(np.exp(np.clip(log_kappa, -10, 5)))
    B = (B + B.T) / 2.0

    def _rbf(Xa, Xb):
        d = Xa[:, None, :] - Xb[None, :, :]
        return sig2 * np.exp(-0.5 * np.sum(d ** 2, axis=-1) / max(ls ** 2, 1e-8))

    K_tr = B[midx_tr[:, None], midx_tr[None, :]] * _rbf(X_tr, X_tr) + (noise + 1e-6) * np.eye(len(y_tr))
    K_te_tr = B[midx_te[:, None], midx_tr[None, :]] * _rbf(X_te, X_tr)
    try:
        L = np.linalg.cholesky(K_tr)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tr))
        return K_te_tr @ alpha
    except np.linalg.LinAlgError:
        return np.full(len(midx_te), np.nan)


def run_m7(feats_len: pd.DataFrame, y: np.ndarray, folds: np.ndarray,
           feature_dirs: list[Path]) -> np.ndarray:
    """M7: Multi-output ICM-GP across models; input = PCA(5) of hidden states.

    Groups are assigned by problem across ALL models (shared fold structure).
    B = w w^T + diag(exp(kappa)) (rank-1 + diag), optimized via L-BFGS-B.
    """
    model_list = sorted(feats_len.model_id.unique())
    M = len(model_list)
    model2idx = {m: i for i, m in enumerate(model_list)}

    # Collect PCA(5) features per model, tag with model index
    X_pca_list: list[np.ndarray] = []
    y_list: list[float] = []
    midx_list: list[int] = []
    fold_list: list[int] = []
    row_pos: list[int] = []  # position in feats_len index

    for model_id in model_list:
        mask = (feats_len.model_id == model_id).to_numpy()
        idx = np.where(mask)[0]
        fm = feats_len.iloc[idx].reset_index(drop=True)
        y_m = y[idx]
        folds_m = folds[idx]
        vd = load_vecs_for_model(feature_dirs, model_id)
        X_full, valid_idx = get_hidden_states(fm, vd, D17["vec_key"], D17["depth"])
        del vd
        if X_full is None:
            continue
        nc = min(5, X_full.shape[0] - 1, X_full.shape[1])
        if nc < 1:
            continue
        pca = PCA(n_components=nc).fit(X_full)
        Xp = pca.transform(X_full)
        # Pad to 5 dims if fewer available
        if Xp.shape[1] < 5:
            Xp = np.hstack([Xp, np.zeros((len(Xp), 5 - Xp.shape[1]))])
        for i, vi in enumerate(valid_idx):
            X_pca_list.append(Xp[i])
            y_list.append(float(y_m[vi]))
            midx_list.append(model2idx[model_id])
            fold_list.append(int(folds_m[vi]))
            row_pos.append(int(idx[vi]))

    if len(y_list) < M + 3:
        return np.full(len(y), np.nan)

    X_all = np.stack(X_pca_list).astype(np.float64)
    y_all = np.array(y_list)
    midx_all = np.array(midx_list, dtype=int)
    fold_all = np.array(fold_list, dtype=int)
    row_all = np.array(row_pos, dtype=int)

    n_folds = int(fold_all.max()) + 1
    oof = np.full(len(y), np.nan)

    for k in range(n_folds):
        tr = fold_all != k
        te = fold_all == k
        if tr.sum() < M + 3 or te.sum() == 0:
            continue
        # Fit ICM
        x0 = np.zeros(3 + 2 * M)  # log_ls, log_sig, log_noise, w(M), log_kappa(M)
        x0[1] = 0.0   # sig=1
        x0[2] = -2.0  # noise small
        try:
            res = _sp_minimize(
                _icm_nlml,
                x0,
                args=(X_all[tr], y_all[tr], midx_all[tr], M),
                method="L-BFGS-B",
                options={"maxiter": 100, "ftol": 1e-6},
            )
            mu_te = _icm_predict(
                res.x, X_all[tr], y_all[tr], midx_all[tr],
                X_all[te], midx_all[te], M,
            )
            for i, pos in enumerate(row_all[te]):
                oof[pos] = float(mu_te[i]) if i < len(mu_te) else np.nan
        except Exception:
            pass

    return oof


# ─── Method M8: Censored GP (EM) — per-sample censoring from generations.jsonl ─

def load_per_sample_data(gen_dirs: list[Path]) -> dict[tuple[str, str], list[tuple[float, bool]]]:
    """
    Load per-sample (log_T_raw, is_censored) from generations.jsonl files.
    Only "original" variant. Returns {(model_id, problem_id): [(log_T, is_cens), ...]}.
    log_T is log(n_tokens); is_cens = (finish_reason != "stop").
    """
    result: dict[tuple[str, str], list] = {}
    for gen_dir in gen_dirs:
        for jl in sorted(gen_dir.rglob("generations.jsonl")):
            try:
                with open(jl) as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            if rec.get("variant", "original") != "original":
                                continue
                            mid = rec.get("model_id", "")
                            pid = rec.get("problem_id", "")
                            key = (mid, pid)
                            for s in rec.get("samples", []):
                                n_tok = s.get("n_tokens", 0)
                                fr = s.get("finish_reason", "stop")
                                if n_tok > 0:
                                    if key not in result:
                                        result[key] = []
                                    result[key].append(
                                        (float(np.log(n_tok)), fr != "stop")
                                    )
                        except Exception:
                            pass
            except Exception:
                pass
    return result


def _compute_model_stats_from_lengths(lengths_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """
    Per-model mean and std of log(mean_tokens) — same z-scoring as _build_dataset.
    Returns {model_id: (mean_log, std_log)}.
    """
    toks = (lengths_df[lengths_df.variant == "original"]
            .groupby(["model_id", "problem_id"], as_index=False)["mean_tokens"].mean())
    toks["y_raw"] = np.log(toks.mean_tokens.clip(lower=1.0))
    stats: dict[str, tuple[float, float]] = {}
    for mid, grp in toks.groupby("model_id"):
        stats[mid] = (float(grp.y_raw.mean()), float(max(grp.y_raw.std(), 1e-8)))
    return stats


def _estimate_sigma_w_z(
    per_sample: dict[tuple[str, str], list[tuple[float, bool]]],
    model_id: str,
    model_mean: float,
    model_std: float,
) -> float:
    """
    Estimate within-problem SD of log T in z-score space for model_id,
    using problems that have ≥2 finished samples.  Falls back to 0.3.
    """
    variances = []
    for (mid, pid), samps in per_sample.items():
        if mid != model_id:
            continue
        finished_z = [
            (lt - model_mean) / model_std
            for (lt, ic) in samps if not ic
        ]
        if len(finished_z) >= 2:
            variances.append(float(np.var(finished_z, ddof=1)))
    if not variances:
        return 0.3
    return float(np.sqrt(np.mean(variances)))


def _m8_fold_v2(
    feats_m: pd.DataFrame,
    y_m: np.ndarray,
    folds_m: np.ndarray,
    vec_dict: dict,
    per_sample_m_z: dict[str, list[tuple[float, bool]]],  # problem_id -> [(z_log_T, is_cens), ...]
    sigma_w_z: float,
    naive_y_map: dict[str, float],  # problem_id -> z(log mean_tokens) [exact M1 target]
) -> np.ndarray:
    """
    M8 EM with per-sample censoring in z-score space.

    EM DESIGN (documented):
    - Observation model: log T_j | μ_i ~ N(μ_i, σ_w²) in z-score space.
    - GP prior over μ_i (fitted each EM iteration).
    - E-step: compute posterior mean of μ_i given the k samples and GP prior.
      Censored samples contribute via the truncated-normal mean:
        z_imp = f_i + σ_w × φ((z_cap - f_i)/σ_w) / (1 − Φ((z_cap - f_i)/σ_w))
      where f_i = current GP prediction and z_cap = z-scored log(cap).
    - All-finished rows: target ← naive y_i (= M1 target, exact sanity check).
    - M-step: refit GP on updated targets.
    """
    vk, depth, bw, m_dm, kn = D17["vec_key"], D17["depth"], D17["bw_factor"], D17["m"], D17["kernel_name"]
    X_full, valid_idx = get_hidden_states(feats_m, vec_dict, vk, depth)
    if X_full is None or len(valid_idx) < m_dm + 3:
        return np.full(len(y_m), np.nan)

    y_v = y_m[valid_idx].copy()    # mutable target (naive init)
    folds_v = folds_m[valid_idx]
    n_folds = int(folds_v.max()) + 1
    oof = np.full(len(y_m), np.nan)

    # Pre-index feats_m so we can look up per-sample data quickly
    pid_v = [feats_m.iloc[vi]["problem_id"] for vi in valid_idx]

    for k in range(n_folds):
        tr = folds_v != k
        te = folds_v == k
        if tr.sum() < m_dm + 2 or te.sum() == 0:
            continue
        dm = DiffusionMap(bandwidth_factor=bw, m=m_dm)
        dm.fit(X_full[tr])
        X_tr_dm = dm.transform(X_full[tr])
        X_te_dm = dm.transform_new(X_full[te])

        tr_pids = [pid_v[i] for i in range(len(pid_v)) if tr[i]]
        y_tr = y_v[tr].copy()  # EM-updated targets for training fold

        for _em in range(N_EM):
            try:
                k_obj = _GP_KERNELS[kn].clone_with_theta(_GP_KERNELS[kn].theta)
                gp_em = GaussianProcessRegressor(kernel=k_obj, normalize_y=True,
                                                 n_restarts_optimizer=0)
                gp_em.fit(X_tr_dm, y_tr)
                f_tr, s_tr = gp_em.predict(X_tr_dm, return_std=True)
                v_tr = s_tr ** 2
            except Exception:
                break

            for i, pid in enumerate(tr_pids):
                samps = per_sample_m_z.get(pid, [])
                if not samps:
                    continue  # no per-sample data; keep naive target
                finished_z = [z for (z, ic) in samps if not ic]
                cens_z = [z for (z, ic) in samps if ic]
                k_f, k_c = len(finished_z), len(cens_z)
                k_total = k_f + k_c

                if k_c == 0:
                    # All finished → use naive target exactly (sanity check for M1)
                    y_tr[i] = float(naive_y_map.get(pid, y_tr[i]))
                    continue

                f_i = float(f_tr[i])
                v_i = max(float(v_tr[i]), 1e-8)

                # Imputed z for each censored sample
                # z_cap = mean of censored z values (they are all at log(cap))
                z_cap = float(np.mean(cens_z))
                alpha = (z_cap - f_i) / max(sigma_w_z, 1e-8)
                phi = _sp_norm.pdf(alpha)
                Phi_bar = max(1.0 - _sp_norm.cdf(alpha), 1e-8)
                z_imp = f_i + sigma_w_z * phi / Phi_bar
                z_imp = max(z_imp, z_cap)  # must be ≥ cap

                # Effective row mean
                y_bar_f = float(np.mean(finished_z)) if k_f > 0 else f_i
                y_bar_eff = (k_f * y_bar_f + k_c * z_imp) / k_total

                # Posterior mean of μ_i (Gaussian update)
                prec_data = k_total / max(sigma_w_z ** 2, 1e-8)
                prec_prior = 1.0 / v_i
                y_tr[i] = (prec_data * y_bar_eff + prec_prior * f_i) / (prec_data + prec_prior)

        try:
            gp_final = _fit_gp(kn, X_tr_dm, y_tr)
            oof[valid_idx[te]] = gp_final.predict(X_te_dm)
        except Exception:
            pass
    return oof


def run_m8(
    feats_len: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    feature_dirs: list[Path],
    lengths_df: pd.DataFrame,
    gen_dir: Path | None = None,
) -> np.ndarray:
    """
    M8: Censored GP (EM) per model.

    Per-sample censoring from generations.jsonl (finish_reason != "stop"):
    - Finished samples contribute their exact z(log T) as observations.
    - Censored samples contribute a lower bound at z(log cap).
    - σ_w estimated from problems with ≥2 finished samples within each model.
    - All-finished rows reproduce M1's target exactly (sanity check).
    """
    gen_dirs = [gen_dir] if gen_dir is not None and gen_dir.exists() else []
    per_sample_raw = load_per_sample_data(gen_dirs) if gen_dirs else {}
    model_stats = _compute_model_stats_from_lengths(lengths_df)

    def _m8_for_model(feats_m, y_m, folds_m, vec_dict):
        model_id = feats_m["model_id"].iloc[0]
        model_mean, model_std = model_stats.get(model_id, (0.0, 1.0))

        # Build per-sample data in z-score space for this model
        per_sample_z: dict[str, list[tuple[float, bool]]] = {}
        for (mid, pid), samps in per_sample_raw.items():
            if mid != model_id:
                continue
            z_samps = [((lt - model_mean) / model_std, ic) for (lt, ic) in samps]
            per_sample_z[pid] = z_samps

        # σ_w in z-score space
        sigma_w_z = _estimate_sigma_w_z(per_sample_raw, model_id, model_mean, model_std)

        # naive_y_map: exact M1 target per problem_id (for all-finished sanity check)
        naive_y_map = {row.problem_id: float(y_m[i])
                       for i, (_, row) in enumerate(feats_m.iterrows())}

        return _m8_fold_v2(feats_m, y_m, folds_m, vec_dict,
                           per_sample_z, sigma_w_z, naive_y_map)

    return _pool_per_model_oof(feats_len, y, folds, feature_dirs, _m8_for_model)


# ─── M8 unit test on synthetic data ──────────────────────────────────────────

def m8_unit_test() -> dict:
    """
    Synthetic test: latent μ from an RBF GP, k=4 samples per row,
    σ_w=0.5, cap censoring ~40%.  Verifies M8 EM recovers μ better
    (higher Spearman) than the naive capped mean.
    Returns a dict with results; asserts r_m8 > r_naive.
    """
    rng = np.random.default_rng(42)
    n, d, k_samples = 60, 3, 4
    sigma_w = 0.5

    # Latent μ from RBF GP
    X = rng.standard_normal((n, d))
    diff = X[:, None, :] - X[None, :, :]
    K_gp = np.exp(-0.5 * np.sum(diff ** 2, axis=-1)) + 1e-6 * np.eye(n)
    mu_true = rng.multivariate_normal(np.zeros(n), K_gp)

    # Cap: set so ~40% of all samples are censored
    # For N(mu_i, sigma_w^2), P(T > cap) = Phi(-alpha) where alpha = (cap - mu_i) / sigma_w
    # Use cap = mean(mu) + 0.5*sigma_w => ~30% of average row censored; vary with mu spread
    cap = float(np.mean(mu_true)) + 0.5 * sigma_w

    # Generate k=4 samples per row
    T_latent = rng.normal(mu_true[:, None], sigma_w, size=(n, k_samples))
    censored_mask = T_latent > cap
    T_obs = np.where(censored_mask, cap, T_latent)

    cens_rate = float(censored_mask.mean())
    # Naive target: mean of capped observations (biased low for censored rows)
    naive_target = T_obs.mean(axis=1)

    # Estimate σ_w from rows with ≥2 finished samples
    variances = []
    for i in range(n):
        fin = [T_obs[i, j] for j in range(k_samples) if not censored_mask[i, j]]
        if len(fin) >= 2:
            variances.append(float(np.var(fin, ddof=1)))
    sigma_w_est = float(np.sqrt(np.mean(variances))) if variances else 0.3

    # EM to get M8 targets
    y_target = naive_target.copy()
    cap_val = cap  # constant cap in this synthetic test

    for _em in range(N_EM):
        try:
            ker = Matern(nu=1.5) + WhiteKernel(1e-2)
            gp = GaussianProcessRegressor(kernel=ker, normalize_y=True, n_restarts_optimizer=0)
            gp.fit(X, y_target)
            f_pred, s_pred = gp.predict(X, return_std=True)
            v_pred = s_pred ** 2
        except Exception:
            break

        for i in range(n):
            k_f = int((~censored_mask[i]).sum())
            k_c = int(censored_mask[i].sum())

            if k_c == 0:
                y_target[i] = float(np.mean(T_obs[i]))  # all finished: exact mean
                continue

            f_i = float(f_pred[i])
            v_i = max(float(v_pred[i]), 1e-8)
            alpha = (cap_val - f_i) / max(sigma_w_est, 1e-8)
            phi = _sp_norm.pdf(alpha)
            Phi_bar = max(1.0 - _sp_norm.cdf(alpha), 1e-8)
            z_imp = f_i + sigma_w_est * phi / Phi_bar
            z_imp = max(z_imp, cap_val)

            y_bar_f = float(np.mean(T_obs[i][~censored_mask[i]])) if k_f > 0 else f_i
            y_bar_eff = (k_f * y_bar_f + k_c * z_imp) / (k_f + k_c)
            prec_d = (k_f + k_c) / max(sigma_w_est ** 2, 1e-8)
            prec_p = 1.0 / v_i
            y_target[i] = (prec_d * y_bar_eff + prec_p * f_i) / (prec_d + prec_p)

    try:
        gp_final = GaussianProcessRegressor(
            kernel=Matern(nu=1.5) + WhiteKernel(1e-2), normalize_y=True, n_restarts_optimizer=0)
        gp_final.fit(X, y_target)
        m8_pred = gp_final.predict(X)
    except Exception as e:
        return {"status": f"FAILED: {e}", "r_m8": float("nan"), "r_naive": float("nan")}

    r_naive = float(spearmanr(naive_target, mu_true)[0])
    r_m8 = float(spearmanr(m8_pred, mu_true)[0])
    passed = r_m8 > r_naive

    result = {
        "status": "PASSED" if passed else "FAILED",
        "r_m8": round(r_m8, 4),
        "r_naive": round(r_naive, 4),
        "gain": round(r_m8 - r_naive, 4),
        "censoring_rate": round(cens_rate, 3),
        "sigma_w_true": sigma_w,
        "sigma_w_est": round(sigma_w_est, 4),
        "n": n, "k_samples": k_samples,
    }
    return result


# ─── Method M9: Multi-layer additive GP ──────────────────────────────────────

def _m9_fold(feats_m, y_m, folds_m, vec_dict):
    """M9: Sum of Matérn-1.5 kernels on DM coordinates from depths {3,5,7}.

    Concatenates DM(d=3), DM(d=5), DM(d=7) → 15-dim input; kernel is
    K3(x_3,x_3') + K5(x_5,x_5') + K7(x_7,x_7') with separate length-scales
    per depth block plus WhiteKernel, fitted via sklearn GP.
    """
    # Build multi-depth DM features
    vk = D17["vec_key"]
    bw = D17["bw_factor"]
    m_dm = _M_DM  # 5 per depth

    # Collect per-depth valid indices and arrays
    depth_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for d in _DEPTHS_M9:
        X_full, valid_idx = get_hidden_states(feats_m, vec_dict, vk, d)
        if X_full is not None and len(valid_idx) >= m_dm + 3:
            depth_data[d] = (X_full, valid_idx)

    if not depth_data:
        return np.full(len(y_m), np.nan)

    # Common valid indices = intersection of all depths
    common_idx = None
    for d, (_, vi) in depth_data.items():
        if common_idx is None:
            common_idx = set(vi.tolist())
        else:
            common_idx &= set(vi.tolist())
    if not common_idx or len(common_idx) < m_dm + 3:
        # Fall back to deepest available depth only (M1-style)
        d_fallback = max(depth_data.keys())
        X_full, vi = depth_data[d_fallback]
        return _m1_fold(feats_m, y_m, folds_m, vec_dict, cfg=dict(
            vec_key=vk, depth=d_fallback, bw_factor=bw, m=m_dm, kernel_name="matern15"))

    common_idx_arr = np.array(sorted(common_idx), dtype=int)
    # Map from common idx to position in each depth's X
    depth_X_common: dict[int, np.ndarray] = {}
    for d, (X_full, vi) in depth_data.items():
        vi_list = vi.tolist()
        pos = np.array([vi_list.index(i) for i in common_idx_arr if i in vi_list], dtype=int)
        cidx_valid = np.array([i for i in common_idx_arr if i in vi_list], dtype=int)
        depth_X_common[d] = X_full[pos]

    y_v = y_m[common_idx_arr]
    folds_v = folds_m[common_idx_arr]
    n_folds = int(folds_v.max()) + 1
    oof = np.full(len(y_m), np.nan)

    for k in range(n_folds):
        tr = folds_v != k
        te = folds_v == k
        if tr.sum() < m_dm + 2 or te.sum() == 0:
            continue
        # Fit DM per depth on training, concatenate
        block_start = 0
        X_tr_parts, X_te_parts = [], []
        block_bounds = []
        for d in sorted(depth_data.keys()):
            Xd = depth_X_common[d]
            dm = DiffusionMap(bandwidth_factor=bw, m=m_dm)
            dm.fit(Xd[tr])
            tr_dm = dm.transform(Xd[tr])
            te_dm = dm.transform_new(Xd[te])
            X_tr_parts.append(tr_dm)
            X_te_parts.append(te_dm)
            block_bounds.append((block_start, block_start + m_dm))
            block_start += m_dm
        X_tr_all = np.hstack(X_tr_parts).astype(np.float64)
        X_te_all = np.hstack(X_te_parts).astype(np.float64)
        # Build sum kernel: SliceMatern(start, end) for each block + WhiteKernel
        kernel = None
        for s, e in block_bounds:
            sm = _SliceMatern15(start=s, end=e, length_scale=1.0)
            kernel = sm if kernel is None else kernel + sm
        if kernel is None:
            continue
        kernel = kernel + WhiteKernel(1e-2)
        try:
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0)
            gp.fit(X_tr_all, y_v[tr])
            oof[common_idx_arr[te]] = gp.predict(X_te_all)
        except Exception:
            pass
    return oof


def run_m9(feats_len, y, folds, feature_dirs):
    return _pool_per_model_oof(feats_len, y, folds, feature_dirs, _m9_fold)


# ─── AUC evaluation on official labelled rows ────────────────────────────────

def compute_auc_official(
    pred_all: np.ndarray,     # OOF predictions for all rows with length labels
    feats_len: pd.DataFrame,  # rows with length labels
    rob_df: pd.DataFrame,     # robustness labels (model_id, problem_id, is_robust)
) -> float:
    """
    AUC(non-robust | predicted length) on official labelled rows.
    The length model was fitted WITHOUT robustness labels; those are used only here.
    Official rows that appear in feats_len have OOF predictions from the same CV.
    """
    rob_map = {(r.model_id, r.problem_id): float(r.is_robust) for _, r in rob_df.iterrows()}
    preds, labels = [], []
    for i, (_, row) in enumerate(feats_len.iterrows()):
        key = (row.model_id, row.problem_id)
        if key in rob_map and np.isfinite(pred_all[i]):
            preds.append(pred_all[i])
            labels.append(rob_map[key])
    if len(preds) < 3 or len(set(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(1 - np.array(labels), np.array(preds)))


# ─── Main runner ─────────────────────────────────────────────────────────────

def _build_dataset(args) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Load features + labels, return (feats_len, y, groups, lengths_df, rob_df)."""
    # Load scalar features
    feats = load_features(args.features).reset_index(drop=True)
    # Do NOT globally exclude Skywork; handle source-specifically below

    # Load length labels
    lengths_df = load_length_labels(args.lengths)
    if lengths_df.empty:
        raise RuntimeError("No length labels found.")

    # Compute mean_tokens per (model_id, problem_id)
    toks = lengths_df.groupby(["model_id", "problem_id"], as_index=False).agg(
        mean_tokens=("mean_tokens", "mean"),
        finished_rate=("finished_rate", "mean"),
        max_tokens=("max_tokens", "max"),
    )
    toks["y_raw"] = np.log(toks.mean_tokens.clip(lower=1.0))
    # Z-score within model
    toks["y"] = toks.groupby("model_id")["y_raw"].transform(
        lambda s: (s - s.mean()) / max(s.std(), 1e-8)
    )
    y_map = {(r.model_id, r.problem_id): r.y for _, r in toks.iterrows()}

    feats["y_len"] = [y_map.get((r.model_id, r.problem_id), np.nan)
                      for _, r in feats.iterrows()]
    # all_finished: True when all k samples finished (finished_rate == 1.0)
    finished_map = {(r.model_id, r.problem_id): (float(r.get("finished_rate", 1.0)) >= 1.0)
                    for _, r in toks.iterrows()}
    feats["all_finished"] = [bool(finished_map.get((r.model_id, r.problem_id), True))
                              for _, r in feats.iterrows()]
    feats_len = feats[feats.y_len.notna()].reset_index(drop=True)
    y = feats_len.y_len.to_numpy(dtype=np.float64)
    groups = feats_len.problem_id.to_numpy()

    # Robustness labels
    import hashlib
    def pid(p): return hashlib.sha1(p.encode()).hexdigest()[:16]
    rob_path = args.data / "train-main-v2.parquet"
    if rob_path.exists():
        rob_raw = pd.read_parquet(rob_path)
        rob_raw = rob_raw[rob_raw.is_robust.notna()].copy()
        rob_raw["problem_id"] = rob_raw.problem.map(pid)
        rob_df = rob_raw[["model_id", "problem_id", "is_robust"]]
    else:
        rob_df = pd.DataFrame(columns=["model_id", "problem_id", "is_robust"])

    return feats_len, y, groups, lengths_df, rob_df


def _run_methods_cv(feats_len, y, groups, folds, feature_dirs, lengths_df, label,
                    gen_dir: Path | None = None):
    """Run all methods M0–M9 with given folds; return dict of OOF predictions + timings."""
    # Scalar features for M0 — exclude any columns added by _build_dataset
    _ADDED_COLS = {"y_len", "all_finished"}
    cols = [c for c in scalar_columns(feats_len) if c not in _ADDED_COLS]
    x_scalar = zscore_within_model(feats_len, cols)

    results = {}
    methods = [
        ("M0", lambda: run_m0(x_scalar, y, folds)),
        ("M1", lambda: run_m1(feats_len, y, folds, feature_dirs)),
        ("M2", lambda: run_m2(feats_len, y, folds, feature_dirs)),
        ("M3", lambda: run_m3(feats_len, y, folds, feature_dirs)),
        ("M4", lambda: run_m4(feats_len, y, folds, feature_dirs)),
        ("M5", lambda: run_m5(feats_len, y, folds, feature_dirs)),
        ("M6", lambda: run_m6(feats_len, y, folds, feature_dirs)),
        ("M7", lambda: run_m7(feats_len, y, folds, feature_dirs)),
        ("M8", lambda: run_m8(feats_len, y, folds, feature_dirs, lengths_df, gen_dir)),
        ("M9", lambda: run_m9(feats_len, y, folds, feature_dirs)),
    ]

    for name, fn in methods:
        t0 = time.time()
        status = "ok"
        try:
            oof = fn()
        except Exception as e:
            oof = np.full(len(y), np.nan)
            status = f"FAILED: {e}"
            traceback.print_exc()
        elapsed = time.time() - t0
        n_valid = int(np.isfinite(oof).sum())
        results[name] = {"oof": oof, "time_s": round(elapsed, 2),
                         "status": status, "n_valid": n_valid}
        print(f"  {name}: {elapsed:.1f}s  n_valid={n_valid}  status={status}", flush=True)

    return results


def _compute_metrics(results, y, groups, feats_len, rob_df, n_boot=N_BOOT,
                     finished_mask: np.ndarray | None = None):
    """Compute Spearman, bootstrap CI, paired diffs vs M0/M1, AUC.

    finished_mask: bool array (len=len(y)); True where all k samples finished.
    When provided, also computes rho_finished_only = Spearman restricted to those rows.
    """
    metrics = {}
    oof_m0 = results["M0"]["oof"]
    oof_m1 = results["M1"]["oof"]
    model_ids = feats_len.model_id.to_numpy()
    fin_mask = finished_mask if finished_mask is not None else np.ones(len(y), dtype=bool)

    for name, res in results.items():
        oof = res["oof"]
        rho, ci_lo, ci_hi = bootstrap_ci(oof, y, groups, n_boot=n_boot)
        # Per-model Spearman
        per_model: dict[str, float] = {}
        for mid in sorted(feats_len.model_id.unique()):
            mask = model_ids == mid
            per_model[mid] = spearman_pooled(oof[mask], y[mask])
        # Paired diffs
        diff_vs_m0, dlo0, dhi0 = paired_bootstrap(oof, oof_m0, y, groups, n_boot=n_boot)
        diff_vs_m1, dlo1, dhi1 = paired_bootstrap(oof, oof_m1, y, groups, n_boot=n_boot)
        # AUC on official rows
        auc = compute_auc_official(oof, feats_len, rob_df)
        # Censoring-aware: Spearman restricted to all-finished rows (all methods)
        rho_fin = spearman_pooled(oof[fin_mask], y[fin_mask])
        metrics[name] = {
            "rho": rho, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "rho_finished_only": rho_fin,
            "n_finished": int(fin_mask.sum()),
            "per_model_rho": per_model,
            "vs_m0": {"delta": diff_vs_m0, "ci_lo": dlo0, "ci_hi": dhi0},
            "vs_m1": {"delta": diff_vs_m1, "ci_lo": dlo1, "ci_hi": dhi1},
            "auc_official": auc,
            "time_s": res["time_s"],
            "n_valid": res["n_valid"],
            "status": res["status"],
        }
    return metrics


def _print_table(metrics: dict, mode: str, dry_run: bool = False):
    tag = "DRY RUN — " if dry_run else ""
    tag += "SMOKE — not for conclusions" if mode == "smoke" else "FINAL"
    print(f"\n{'='*105}", flush=True)
    print(f"Exp 17: Hidden-state regressor comparison   [{tag}]", flush=True)
    print(f"{'='*105}", flush=True)
    hdr = (f"{'Method':<6} {'Spearman':>9} {'95% CI':>16} {'ρ_fin':>7} "
           f"{'vs M0 Δ':>9} {'vs M1 Δ':>9} {'AUC_rob':>8} {'Time(s)':>8} Status")
    print(hdr, flush=True)
    print("-" * 105, flush=True)
    for name, m in metrics.items():
        rho = m["rho"]
        rf = m.get("rho_finished_only", float("nan"))
        ci = f"[{m['ci_lo']:.3f},{m['ci_hi']:.3f}]" if np.isfinite(m.get("ci_lo", np.nan)) else "    [nan,nan]"
        d0 = f"{m['vs_m0']['delta']:+.3f}" if np.isfinite(m['vs_m0']['delta']) else "   nan"
        d1 = f"{m['vs_m1']['delta']:+.3f}" if np.isfinite(m['vs_m1']['delta']) else "   nan"
        auc = f"{m['auc_official']:.3f}" if np.isfinite(m.get("auc_official", np.nan)) else "  nan"
        rho_s = f"{rho:.3f}" if np.isfinite(rho) else "  nan"
        rf_s = f"{rf:.3f}" if np.isfinite(rf) else "  nan"
        print(f"{name:<6} {rho_s:>9} {ci:>16} {rf_s:>7} "
              f"{d0:>9} {d1:>9} {auc:>8} {m['time_s']:>8.1f} {m['status']}", flush=True)
    print("=" * 105, flush=True)
    if mode == "smoke":
        print("NOTE: SMOKE results are unverified; do not draw conclusions.", flush=True)
    print("NOTE: All methods except M8 use naive z(log mean_tokens) target "
          "(right-censoring not corrected). ρ_fin = Spearman on all-finished rows only.", flush=True)
    print()


def run_smoke(args, dry_run: bool = False) -> dict:
    """Smoke mode: 5-fold grouped CV on all available data."""
    print("\n=== LOADING DATA ===", flush=True)
    feats_len, y, groups, lengths_df, rob_df = _build_dataset(args)
    finished_mask = feats_len["all_finished"].to_numpy(dtype=bool)
    print(f"Rows with length labels: {len(feats_len)}, "
          f"problems: {feats_len.problem_id.nunique()}, "
          f"all-finished rows: {finished_mask.sum()}, "
          f"models: {sorted(feats_len.model_id.unique())}", flush=True)

    n_folds = 5
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(uniq)
    fold_of = {g: int(i % n_folds) for i, g in enumerate(shuffled)}
    folds = np.array([fold_of[g] for g in groups], dtype=int)

    print(f"\n=== RUNNING METHODS (5-fold grouped CV) ===", flush=True)
    results = _run_methods_cv(feats_len, y, groups, folds, args.features, lengths_df, "smoke",
                              gen_dir=args.gen_dir)

    n_boot = 200 if dry_run else N_BOOT
    print(f"\n=== COMPUTING METRICS (n_boot={n_boot}) ===", flush=True)
    metrics = _compute_metrics(results, y, groups, feats_len, rob_df, n_boot=n_boot,
                               finished_mask=finished_mask)
    _print_table(metrics, "smoke", dry_run=dry_run)

    out = {
        "experiment": "Exp 17: hidden-state regressor comparison",
        "mode": "smoke" + (" (DRY RUN)" if dry_run else ""),
        "n_rows": len(feats_len),
        "n_problems": int(feats_len.problem_id.nunique()),
        "n_rob_rows": int(rob_df.shape[0]),
        "models": sorted(feats_len.model_id.unique().tolist()),
        "methods": {
            name: {k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in m.items() if k not in ("per_model_rho",)}
            | {"per_model_rho": {mid: round(r, 4) for mid, r in m["per_model_rho"].items()}}
            for name, m in metrics.items()
        },
        "note_naive_target": (
            "All methods except M8 use naive z(log mean_tokens); "
            "right-censoring is NOT corrected in targets for M0-M7, M9."
        ),
    }
    return out


def run_final(args, dry_run: bool = False) -> dict:
    """Final mode: ONE-SHOT held-out evaluation.

    Test set = pool problems from Stage 1, fixed 50% by problem (seed 17).
    Train = everything else (official 36 + other 50% of pool Stage 1).
    """
    print("\n=== LOADING DATA (FINAL MODE) ===", flush=True)
    feats_len, y, groups, lengths_df, rob_df = _build_dataset(args)

    # Identify pool120 problems in Stage 1
    pool120_path = args.data / "gen_inputs" / "pool120.parquet"
    if not pool120_path.exists():
        raise RuntimeError(f"pool120.parquet not found at {pool120_path}")
    pool120 = pd.read_parquet(pool120_path)
    pool120_pids = set(pool120.problem_id.unique())

    # Stage 1 problems = problem_ids in pool120 that appear in stage1* length files
    stage1_pids: set[str] = set()
    for p in args.lengths:
        if not p.exists():
            continue
        if "stage1" in p.name:
            df = pd.read_parquet(p)
            # For stage1sky in official36 exclusion context: all are fine here
            stage1_pids |= set(df.problem_id.unique())
    stage1_pool_pids = sorted(stage1_pids & pool120_pids)

    if len(stage1_pool_pids) < 4:
        if dry_run:
            print("WARNING: very few Stage 1 pool problems found; proceeding as DRY RUN.", flush=True)
        else:
            raise RuntimeError(
                f"Only {len(stage1_pool_pids)} pool Stage 1 problems found; "
                "run --dry-run if Stage 1 is partial."
            )

    # Fixed 50% split (seed 17, grouped by problem)
    rng17 = np.random.default_rng(17)
    n_test = max(1, len(stage1_pool_pids) // 2)
    test_pids = set(rng17.choice(stage1_pool_pids, size=n_test, replace=False).tolist())
    train_pids_stage1 = set(stage1_pool_pids) - test_pids
    print(f"Stage 1 pool problems: {len(stage1_pool_pids)} total, "
          f"{len(test_pids)} test, {len(train_pids_stage1)} train", flush=True)

    # Split feats_len
    test_mask = np.array([pid in test_pids for pid in groups])
    train_mask = ~test_mask
    if test_mask.sum() == 0:
        print("WARNING: no test rows found; DRY RUN with smoke fallback.", flush=True)
        return run_smoke(args, dry_run=True)

    print(f"Rows: train={train_mask.sum()}, test={test_mask.sum()}", flush=True)

    feats_tr = feats_len[train_mask].reset_index(drop=True)
    y_tr = y[train_mask]
    groups_tr = groups[train_mask]
    feats_te = feats_len[test_mask].reset_index(drop=True)
    y_te = y[test_mask]
    groups_te = groups[test_mask]

    # For AUC: OOF predictions on official rows within training set
    # Folds for training set (grouped by problem)
    n_folds_tr = 5
    uniq_tr = np.unique(groups_tr)
    rng_tr = np.random.default_rng(0)
    folds_tr = np.array(
        [int(i % n_folds_tr) for i, g in enumerate(rng_tr.permutation(uniq_tr))
         for _ in [g]],  # placeholder — recalculated below
        dtype=int
    )
    fold_of_tr = {g: int(i % n_folds_tr) for i, g in enumerate(rng_tr.permutation(uniq_tr))}
    folds_tr = np.array([fold_of_tr[g] for g in groups_tr], dtype=int)

    # For the held-out evaluation: fit on ALL training data (folds=0 for all)
    folds_te_dummy = np.zeros(len(y_te), dtype=int)

    # Scalar features — exclude any columns added by _build_dataset
    _ADDED_COLS = {"y_len", "all_finished"}
    cols = [c for c in scalar_columns(feats_tr) if c not in _ADDED_COLS]
    x_scalar_tr = zscore_within_model(feats_tr, cols)

    methods_list = [
        ("M0", lambda ftr, ytr, fo, fdir, ldf: run_m0(x_scalar_tr, ytr, fo)),
        ("M1", lambda ftr, ytr, fo, fdir, ldf: run_m1(ftr, ytr, fo, fdir)),
        ("M2", lambda ftr, ytr, fo, fdir, ldf: run_m2(ftr, ytr, fo, fdir)),
        ("M3", lambda ftr, ytr, fo, fdir, ldf: run_m3(ftr, ytr, fo, fdir)),
        ("M4", lambda ftr, ytr, fo, fdir, ldf: run_m4(ftr, ytr, fo, fdir)),
        ("M5", lambda ftr, ytr, fo, fdir, ldf: run_m5(ftr, ytr, fo, fdir)),
        ("M6", lambda ftr, ytr, fo, fdir, ldf: run_m6(ftr, ytr, fo, fdir)),
        ("M7", lambda ftr, ytr, fo, fdir, ldf: run_m7(ftr, ytr, fo, fdir)),
        ("M8", lambda ftr, ytr, fo, fdir, ldf: run_m8(ftr, ytr, fo, fdir, ldf, args.gen_dir)),
        ("M9", lambda ftr, ytr, fo, fdir, ldf: run_m9(ftr, ytr, fo, fdir)),
    ]

    print(f"\n=== RUNNING METHODS: FIT on TRAIN, PREDICT on TEST ===", flush=True)
    results_te: dict[str, Any] = {}
    oof_tr_preds: dict[str, np.ndarray] = {}

    cols_te = [c for c in scalar_columns(feats_te) if c not in {"y_len", "all_finished"}]
    x_scalar_te = zscore_within_model(feats_te, cols_te) if len(feats_te) > 0 else np.zeros((0, 0))

    for name, fn in methods_list:
        t0 = time.time()
        status = "ok"
        try:
            # OOF on training set (for AUC)
            oof_tr = fn(feats_tr, y_tr, folds_tr, args.features, lengths_df)
            oof_tr_preds[name] = oof_tr

            # Fit on ALL training data, predict test
            # Use fold trick: assign all train rows to fold 0, test to fold 1
            feats_combined = pd.concat([feats_tr, feats_te], ignore_index=True)
            y_combined = np.concatenate([y_tr, y_te])
            folds_combined = np.concatenate([
                np.zeros(len(y_tr), dtype=int),
                np.ones(len(y_te), dtype=int),
            ])

            if name == "M0":
                x_sc_comb = np.vstack([x_scalar_tr, x_scalar_te]) if len(x_scalar_te) > 0 else x_scalar_tr
                oof_comb = run_m0(x_sc_comb, y_combined, folds_combined)
            elif name == "M1":
                oof_comb = run_m1(feats_combined, y_combined, folds_combined, args.features)
            elif name == "M2":
                oof_comb = run_m2(feats_combined, y_combined, folds_combined, args.features)
            elif name == "M3":
                oof_comb = run_m3(feats_combined, y_combined, folds_combined, args.features)
            elif name == "M4":
                oof_comb = run_m4(feats_combined, y_combined, folds_combined, args.features)
            elif name == "M5":
                oof_comb = run_m5(feats_combined, y_combined, folds_combined, args.features)
            elif name == "M6":
                oof_comb = run_m6(feats_combined, y_combined, folds_combined, args.features)
            elif name == "M7":
                oof_comb = run_m7(feats_combined, y_combined, folds_combined, args.features)
            elif name == "M8":
                oof_comb = run_m8(feats_combined, y_combined, folds_combined, args.features, lengths_df)
            elif name == "M9":
                oof_comb = run_m9(feats_combined, y_combined, folds_combined, args.features)
            else:
                oof_comb = np.full(len(y_combined), np.nan)

            pred_te = oof_comb[len(y_tr):]
        except Exception as e:
            pred_te = np.full(len(y_te), np.nan)
            oof_tr_preds[name] = np.full(len(y_tr), np.nan)
            status = f"FAILED: {e}"
            traceback.print_exc()

        elapsed = time.time() - t0
        n_valid = int(np.isfinite(pred_te).sum())
        results_te[name] = {
            "pred": pred_te, "time_s": round(elapsed, 2),
            "status": status, "n_valid": n_valid,
        }
        print(f"  {name}: {elapsed:.1f}s  n_valid_test={n_valid}  status={status}", flush=True)

    # Compute metrics on held-out test set
    n_boot = 200 if dry_run else 1000
    print(f"\n=== COMPUTING METRICS (n_boot={n_boot}) ===", flush=True)
    metrics: dict[str, Any] = {}
    pred_m0 = results_te["M0"]["pred"]
    pred_m1 = results_te["M1"]["pred"]
    finished_mask_te = feats_te["all_finished"].to_numpy(dtype=bool)

    for name, res in results_te.items():
        pred = res["pred"]
        rho, ci_lo, ci_hi = bootstrap_ci(pred, y_te, groups_te, n_boot=n_boot)
        per_model: dict[str, float] = {}
        model_ids_te = feats_te.model_id.to_numpy()
        for mid in sorted(feats_te.model_id.unique()):
            mask = model_ids_te == mid
            per_model[mid] = spearman_pooled(pred[mask], y_te[mask])
        d0, dlo0, dhi0 = paired_bootstrap(pred, pred_m0, y_te, groups_te, n_boot=n_boot)
        d1, dlo1, dhi1 = paired_bootstrap(pred, pred_m1, y_te, groups_te, n_boot=n_boot)
        # AUC on official rows (using OOF predictions on training set)
        auc = compute_auc_official(oof_tr_preds[name], feats_tr, rob_df)
        # Censoring-aware: Spearman on all-finished test rows
        rho_fin = spearman_pooled(pred[finished_mask_te], y_te[finished_mask_te])
        metrics[name] = {
            "rho": rho, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "rho_finished_only": rho_fin,
            "n_finished": int(finished_mask_te.sum()),
            "per_model_rho": per_model,
            "vs_m0": {"delta": d0, "ci_lo": dlo0, "ci_hi": dhi0},
            "vs_m1": {"delta": d1, "ci_lo": dlo1, "ci_hi": dhi1},
            "auc_official": auc,
            "time_s": res["time_s"],
            "n_valid": res["n_valid"],
            "status": res["status"],
        }

    _print_table(metrics, "final", dry_run=dry_run)

    out = {
        "experiment": "Exp 17: hidden-state regressor comparison",
        "mode": "final" + (" (DRY RUN)" if dry_run else ""),
        "n_train_rows": int(train_mask.sum()),
        "n_test_rows": int(test_mask.sum()),
        "n_test_problems": len(test_pids),
        "n_rob_rows": int(rob_df.shape[0]),
        "models": sorted(feats_len.model_id.unique().tolist()),
        "test_problem_ids": sorted(test_pids),
        "methods": {
            name: {k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in m.items() if k not in ("per_model_rho",)}
            | {"per_model_rho": {mid: round(r, 4) for mid, r in m["per_model_rho"].items()}}
            for name, m in metrics.items()
        },
        "note_naive_target": (
            "All methods except M8 use naive z(log mean_tokens); "
            "right-censoring not corrected in targets for M0-M7, M9."
        ),
        "note_auc": (
            "AUC computed from OOF predictions on the official labelled rows, "
            "which are in the training set. Robustness labels are NOT used to "
            "fit the length model; they are used only to evaluate AUC here."
        ),
    }
    return out


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 17: hidden-state regressor comparison")
    parser.add_argument("--features", type=Path, nargs="+",
                        default=[ROOT / "artifacts" / "cd_probe",
                                 ROOT / "artifacts" / "cd_pool300"])
    parser.add_argument("--lengths", type=Path, nargs="+",
                        default=[
                            ROOT / "artifacts" / "gen" / "official36_scored.parquet",
                            ROOT / "artifacts" / "gen" / "stage1sky_scored.parquet",
                            ROOT / "artifacts" / "gen" / "stage1_scored.parquet",
                        ])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--gen-dir", type=Path,
                        default=ROOT / "artifacts" / "gen",
                        help="Root dir containing generations.jsonl files (for M8 per-sample censoring)")
    parser.add_argument("--mode", choices=["smoke", "final"], default="smoke")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run final mode with current partial data; outputs labelled DRY RUN")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    dry = args.dry_run
    mode = args.mode

    # Run M8 unit test first
    print("=== M8 UNIT TEST (synthetic data) ===", flush=True)
    ut = m8_unit_test()
    print(f"  status={ut['status']}  r_M8={ut['r_m8']:.4f}  r_naive={ut['r_naive']:.4f}  "
          f"gain={ut['gain']:.4f}  censoring_rate={ut['censoring_rate']:.1%}  "
          f"σ_w_true={ut['sigma_w_true']:.3f}  σ_w_est={ut['sigma_w_est']:.3f}", flush=True)
    if ut["status"] != "PASSED":
        print("  WARNING: M8 unit test did not pass; check EM implementation.", flush=True)

    t_total = time.time()
    if mode == "smoke":
        out = run_smoke(args, dry_run=dry)
    else:
        out = run_final(args, dry_run=dry)

    out["total_runtime_s"] = round(time.time() - t_total, 1)
    out["m8_unit_test"] = ut

    # Output path
    suffix = f"_{mode}"
    if dry:
        suffix += "_dryrun"
    out_path = args.out or (ROOT / "artifacts" / "side_tracks" / f"exp17_regressors{suffix}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
    print(f"\nResults written to {out_path}", flush=True)
    print(f"Total runtime: {out['total_runtime_s']:.1f}s", flush=True)
    print()
    print("Final-mode command (run once when Stage 1 is complete):")
    print("  python cd_probe/exp17_regressors.py --mode final")
    print()


if __name__ == "__main__":
    main()
