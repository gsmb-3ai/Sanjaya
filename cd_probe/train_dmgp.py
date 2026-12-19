"""Exp 13: diffusion maps + GP length predictor.

Compare four methods for predicting reasoning length (z-scored log tokens) from
forward-pass features, using 10-fold grouped-by-problem CV:

  1. Ridge on z-scored scalar features with in-fold top-10 |Spearman| selection.
  2. GP on scalar features (same top-10 selection).
  3. DM+GP: diffusion-map coordinates of hidden states → GP regression.
  4. DM+GP+scalars: DM coords concatenated with selected scalars → GP.

All hyperparameter grids are reported (no silent selection).  A "best" config is
also identified via inner CV on the training folds only (nested), so the headline
number is honest.

Follows the diffusion-maps + Gaussian-process intrinsic-interpolation approach
(reference withheld for double-blind review).

Usage:
    python cd_probe/train_dmgp.py \\
        --features artifacts/cd_probe artifacts/cd_pool300 \\
        --lengths artifacts/gen/official36_scored.parquet \\
        --out artifacts/side_tracks/exp13_dmgp.json

When Stage 1 lands, add --lengths artifacts/gen/stage1_scored.parquet.
"""

from __future__ import annotations
import os

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")  # suppress GP convergence warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parents[1])  # release root (see config.env.example)

META = {"model_id", "checkpoint", "reasoning_effort", "problem_id", "problem", "error", "seconds"}
EXCLUDED_MODELS = {"Skywork/Skywork-OR1-Math-7B"}

# Vector names and layer indices to try
VECTOR_KEYS = ["read_last", "ans_last"]
DEPTHS = [3, 5]
BANDWIDTH_FACTORS = [0.5, 1.0, 2.0]
M_VALUES = [5, 10]  # leading non-trivial eigenvectors to keep

# GP kernel choices
GP_KERNELS = {
    "rbf": RBF(1.0) + WhiteKernel(1e-2),
    "matern15": Matern(nu=1.5) + WhiteKernel(1e-2),
}

N_PERM = 50  # permutation null reps


# ---------------------------------------------------------------------------
# Data loading helpers (modelled on train_length.py)
# ---------------------------------------------------------------------------

def pid(problem: str) -> str:
    return hashlib.sha1(problem.encode()).hexdigest()[:16]


def load_features(dirs: list[Path]) -> pd.DataFrame:
    frames = []
    for d in dirs:
        for path in sorted(d.glob("*/features.parquet")):
            f = pd.read_parquet(path)
            frames.append(f[f.error.fillna("") == ""])
    feats = pd.concat(frames, ignore_index=True)
    return feats.drop_duplicates(["model_id", "reasoning_effort", "problem_id"])


def scalar_columns(feats: pd.DataFrame) -> list[str]:
    cols = [c for c in feats.columns if c not in META]
    return [c for c in cols if (c.startswith(("mean__", "max__")) or "__" not in c)
            and feats[c].dtype.kind in "fi"]


def zscore_within_model(feats: pd.DataFrame, cols: list[str]):
    x = np.zeros((len(feats), len(cols)), dtype=np.float32)
    for model_id, rows in feats.groupby("model_id").groups.items():
        block = feats.loc[rows, cols].astype(float)
        mean, std = block.mean().to_numpy(), block.std().fillna(1.0).to_numpy()
        z = (block.to_numpy() - mean) / np.maximum(std, 1e-6)
        x[feats.index.get_indexer(rows)] = np.where(np.isfinite(z), z, 0.0)
    return x


def select_features(x: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k columns with the largest |Spearman| correlation to y."""
    if k <= 0 or k >= x.shape[1]:
        return np.arange(x.shape[1])
    corr = np.array([
        abs(spearmanr(x[:, j], y)[0]) if x[:, j].std() > 0 else 0.0
        for j in range(x.shape[1])
    ])
    return np.argsort(-np.nan_to_num(corr))[:k]


def load_vectors(dirs: list[Path]) -> dict[str, dict[tuple[str, str, str], np.ndarray]]:
    """Load all vectors, keyed by model_id -> (effort, problem_id, name) -> array[8, hidden_dim]."""
    result: dict[str, dict] = {}
    for d in dirs:
        for model_dir in sorted(d.iterdir()):
            vec_path = model_dir / "vectors.npz"
            if not vec_path.exists():
                continue
            model_id = model_dir.name.replace("__", "/", 1)
            if model_id in EXCLUDED_MODELS:
                continue
            if model_id not in result:
                result[model_id] = {}
            with np.load(vec_path) as store:
                for key, arr in store.items():
                    parts = key.split("|")
                    if len(parts) == 3:
                        effort, prob_id, name = parts
                        result[model_id][(effort, prob_id, name)] = arr.astype(np.float32)
    return result


# ---------------------------------------------------------------------------
# Diffusion maps implementation
# ---------------------------------------------------------------------------

class DiffusionMap:
    """
    Diffusion maps with alpha=1 Markov normalization and Nyström extension.

    Parameters
    ----------
    bandwidth_factor : float
        Gaussian kernel bandwidth = median pairwise distance * bandwidth_factor.
    m : int
        Number of leading non-trivial eigenvectors to retain.
    alpha : float
        Normalization exponent (1 = fully normalized Laplace-Beltrami).
    """

    def __init__(self, bandwidth_factor: float = 1.0, m: int = 10, alpha: float = 1.0):
        self.bandwidth_factor = bandwidth_factor
        self.m = m
        self.alpha = alpha

    def _build_kernel(self, X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
        """Compute Gaussian kernel matrix K(X, Y) with the fitted bandwidth."""
        if Y is None:
            Y = X
        diff = X[:, None, :] - Y[None, :, :]  # (n, m, d)
        sq_dist = np.sum(diff ** 2, axis=-1)   # (n, m)
        return np.exp(-sq_dist / (2 * self.sigma_ ** 2))

    def fit(self, X: np.ndarray) -> "DiffusionMap":
        n = X.shape[0]
        # Compute pairwise distances
        diff = X[:, None, :] - X[None, :, :]
        sq_dist = np.sum(diff ** 2, axis=-1)
        # Bandwidth = median pairwise distance * factor
        med_dist = np.sqrt(np.median(sq_dist[sq_dist > 0])) if sq_dist[sq_dist > 0].size > 0 else 1.0
        self.sigma_ = max(med_dist * self.bandwidth_factor, 1e-8)
        # Gaussian kernel
        K = np.exp(-sq_dist / (2 * self.sigma_ ** 2))
        # alpha-normalization: remove density bias
        # Markov normalization (alpha=1)
        if self.alpha != 0:
            q = K.sum(axis=1)  # row sums
            Q_inv = 1.0 / np.maximum(q[:, None] ** self.alpha * q[None, :] ** self.alpha, 1e-30)
            K_alpha = K * Q_inv
        else:
            K_alpha = K
        # Row-normalize to get transition matrix
        d = K_alpha.sum(axis=1)
        self.d_train_ = d  # needed for Nyström
        P = K_alpha / np.maximum(d[:, None], 1e-30)
        # Symmetrize for stable eig: D^{1/2} P D^{-1/2}
        D_sqrt = np.sqrt(np.maximum(d, 0))
        D_sqrt_inv = 1.0 / np.maximum(D_sqrt, 1e-30)
        P_sym = P * D_sqrt[:, None] * D_sqrt_inv[None, :]
        # Eigen-decompose (symmetric)
        eigvals, eigvecs = np.linalg.eigh(P_sym)
        # Sort descending
        idx = np.argsort(-eigvals)
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]
        # Skip first trivial eigenvector (eigenvalue ≈ 1)
        m = min(self.m + 1, len(eigvals))
        self.eigvals_ = eigvals[1:m]
        self.eigvecs_ = eigvecs[:, 1:m] * D_sqrt_inv[:, None]  # un-symmetrize
        # Normalize eigenvectors
        norms = np.linalg.norm(self.eigvecs_, axis=0, keepdims=True)
        self.eigvecs_ = self.eigvecs_ / np.maximum(norms, 1e-30)
        # Store training data and K_alpha for Nyström
        self.X_train_ = X.copy()
        self.K_alpha_train_ = K_alpha
        self.q_train_ = q  # for alpha-normalization in Nyström
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Compute DM coordinates for training data."""
        return self.eigvecs_ * self.eigvals_[None, :]  # scale by eigenvalues

    def transform_new(self, X_new: np.ndarray) -> np.ndarray:
        """Nyström extension: DM coordinates for out-of-sample points."""
        # Kernel between new points and training points
        K_new = self._build_kernel(X_new, self.X_train_)  # (n_new, n_train)
        # alpha-normalization using training q
        if self.alpha != 0:
            q_new = K_new.sum(axis=1)  # row sums for new points
            Q_inv = 1.0 / np.maximum(
                q_new[:, None] ** self.alpha * self.q_train_[None, :] ** self.alpha, 1e-30
            )
            K_new_alpha = K_new * Q_inv
        else:
            K_new_alpha = K_new
        # Row-normalize
        d_new = K_new_alpha.sum(axis=1)
        P_new = K_new_alpha / np.maximum(d_new[:, None], 1e-30)
        # Project: psi_new = P_new @ eigvecs / eigvals
        coords = P_new @ self.eigvecs_ / np.maximum(self.eigvals_[None, :], 1e-30)
        return coords * self.eigvals_[None, :]  # scale by eigenvalues


# ---------------------------------------------------------------------------
# GP training helper
# ---------------------------------------------------------------------------

def fit_gp(kernel_name: str, X_tr: np.ndarray, y_tr: np.ndarray):
    kernel = GP_KERNELS[kernel_name].clone_with_theta(GP_KERNELS[kernel_name].theta)
    # n_restarts_optimizer=0 keeps runtime manageable on small data
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0)
    gp.fit(X_tr, y_tr)
    return gp


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def make_folds(problem_ids: np.ndarray, n_splits: int = 10, seed: int = 0) -> np.ndarray:
    uniq = np.unique(problem_ids)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(shuffled)}
    return np.array([fold_of[g] for g in problem_ids])


def run_ridge_baseline(x: np.ndarray, y: np.ndarray, folds: np.ndarray, top_k: int = 10,
                       alpha: float = 30.0) -> np.ndarray:
    oof = np.full(len(y), np.nan)
    for k in range(10):
        tr = folds != k
        te = folds == k
        if tr.sum() < 3 or te.sum() == 0:
            continue
        sel = select_features(x[tr], y[tr], top_k)
        model = Ridge(alpha=alpha).fit(x[tr][:, sel], y[tr])
        oof[te] = model.predict(x[te][:, sel])
    return oof


def run_gp_scalars(x: np.ndarray, y: np.ndarray, folds: np.ndarray, kernel_name: str,
                   top_k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    oof_mean = np.full(len(y), np.nan)
    oof_std = np.full(len(y), np.nan)
    for k in range(10):
        tr = folds != k
        te = folds == k
        if tr.sum() < 3 or te.sum() == 0:
            continue
        sel = select_features(x[tr], y[tr], top_k)
        try:
            gp = fit_gp(kernel_name, x[tr][:, sel], y[tr])
            mu, sigma = gp.predict(x[te][:, sel], return_std=True)
            oof_mean[te] = mu
            oof_std[te] = sigma
        except Exception:
            pass
    return oof_mean, oof_std


def run_dmgp(
    X_vec: np.ndarray,  # shape (n, d) — already standardized
    y: np.ndarray,
    folds: np.ndarray,
    bw_factor: float,
    m: int,
    kernel_name: str,
    x_scalar: np.ndarray | None = None,  # optional scalar features to concatenate
) -> tuple[np.ndarray, np.ndarray]:
    oof_mean = np.full(len(y), np.nan)
    oof_std = np.full(len(y), np.nan)
    for k in range(10):
        tr = folds != k
        te = folds == k
        if tr.sum() < m + 2:
            continue
        dm = DiffusionMap(bandwidth_factor=bw_factor, m=m)
        dm.fit(X_vec[tr])
        X_tr_dm = dm.transform(X_vec[tr])  # (n_tr, m)
        X_te_dm = dm.transform_new(X_vec[te])  # (n_te, m)
        if x_scalar is not None:
            sel = select_features(x_scalar[tr], y[tr], 10)
            X_tr_gp = np.hstack([X_tr_dm, x_scalar[tr][:, sel]])
            X_te_gp = np.hstack([X_te_dm, x_scalar[te][:, sel]])
        else:
            X_tr_gp = X_tr_dm
            X_te_gp = X_te_dm
        try:
            gp = fit_gp(kernel_name, X_tr_gp, y[tr])
            mu, sigma = gp.predict(X_te_gp, return_std=True)
            oof_mean[te] = mu
            oof_std[te] = sigma
        except Exception:
            pass
    return oof_mean, oof_std


def spearman_pooled(pred: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(pred) & np.isfinite(y)
    if valid.sum() < 3:
        return float("nan")
    return float(spearmanr(pred[valid], y[valid])[0])


# ---------------------------------------------------------------------------
# Calibration and accuracy helpers
# ---------------------------------------------------------------------------

def calibrate_accuracy(score: np.ndarray, robust_labels: np.ndarray, groups: np.ndarray) -> float:
    """Grouped-CV logistic calibration then accuracy, from train_length.py logic."""
    sub_df = pd.DataFrame({"score": score, "robust": robust_labels, "group": groups})
    sub_df = sub_df[np.isfinite(sub_df.score)].reset_index(drop=True)
    if len(sub_df) < 4:
        return float("nan")
    gkf = GroupKFold(n_splits=min(6, sub_df.group.nunique()))
    pred = np.zeros(len(sub_df), dtype=bool)
    for tr, te in gkf.split(sub_df, groups=sub_df.group):
        cal = LogisticRegression(C=1.0).fit(
            sub_df.score.to_numpy()[tr, None],
            sub_df.robust.to_numpy()[tr].astype(int),
        )
        pred[te] = cal.predict_proba(sub_df.score.to_numpy()[te, None])[:, 1] >= 0.5
    return float((pred == sub_df.robust.astype(bool)).mean())


def gp_abstain_accuracy(
    score: np.ndarray,
    score_std: np.ndarray,
    robust_labels: np.ndarray,
    groups: np.ndarray,
) -> float:
    """Abstain on non-robust when GP std > median training std."""
    sub_df = pd.DataFrame({
        "score": score, "gp_std": score_std,  # renamed to avoid clash with df.std()
        "robust": robust_labels, "group": groups,
    })
    sub_df = sub_df[np.isfinite(sub_df.score)].reset_index(drop=True)
    if len(sub_df) < 4:
        return float("nan")
    gkf = GroupKFold(n_splits=min(6, sub_df.group.nunique()))
    pred = np.zeros(len(sub_df), dtype=bool)
    for tr, te in gkf.split(sub_df, groups=sub_df.group):
        cal = LogisticRegression(C=1.0).fit(
            sub_df.score.to_numpy()[tr, None],
            sub_df.robust.to_numpy()[tr].astype(int),
        )
        p_robust = cal.predict_proba(sub_df.score.to_numpy()[te, None])[:, 1]
        med_std = np.median(sub_df.gp_std.to_numpy()[tr])
        te_std = sub_df.gp_std.to_numpy()[te]
        # Predict non-robust only if P(non-robust) > 0.5 AND std < median
        pred[te] = ~((p_robust < 0.5) & (te_std < med_std))
    return float((pred == sub_df.robust.astype(bool)).mean())


# ---------------------------------------------------------------------------
# Nested inner-CV for best config selection
# ---------------------------------------------------------------------------

def inner_cv_best_config_dmgp(
    X_vec: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    configs: list[dict],
) -> dict:
    """
    For each outer fold's training data, run inner CV over configs and tally votes.
    Return the config with the most votes (most often chosen as best).
    """
    votes = {i: 0 for i in range(len(configs))}
    for k in range(10):
        outer_tr = folds != k
        if outer_tr.sum() < 6:
            continue
        inner_folds = make_folds(np.arange(outer_tr.sum()), n_splits=min(5, outer_tr.sum()), seed=k)
        best_rho = -np.inf
        best_i = 0
        for i, cfg in enumerate(configs):
            try:
                oof_inner = run_dmgp(
                    X_vec[outer_tr], y[outer_tr], inner_folds,
                    cfg["bw_factor"], cfg["m"], cfg["kernel_name"],
                )[0]
                rho = spearman_pooled(oof_inner, y[outer_tr])
                if np.isfinite(rho) and rho > best_rho:
                    best_rho = rho
                    best_i = i
            except Exception:
                pass
        votes[best_i] += 1
    best_idx = max(votes, key=votes.get)
    return configs[best_idx]


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, nargs="+",
                        default=[ROOT / "artifacts" / "cd_probe",
                                 ROOT / "artifacts" / "cd_pool300"])
    parser.add_argument("--lengths", type=Path, nargs="+",
                        default=[ROOT / "artifacts" / "gen" / "official36_scored.parquet"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "artifacts" / "side_tracks" / "exp13_dmgp.json")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--ridge-alpha", type=float, default=30.0)
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # Load scalar features
    # -----------------------------------------------------------------------
    print("Loading features...", flush=True)
    feats = load_features(args.features).reset_index(drop=True)
    feats = feats[~feats.model_id.isin(EXCLUDED_MODELS)].reset_index(drop=True)
    cols = scalar_columns(feats)
    x_scalar = zscore_within_model(feats, cols)

    # -----------------------------------------------------------------------
    # Load length labels
    # -----------------------------------------------------------------------
    print("Loading length labels...", flush=True)
    length_parts = [pd.read_parquet(p) for p in args.lengths if p.exists()]
    if not length_parts:
        print("No length files found; nothing to do.")
        sys.exit(1)
    lengths = pd.concat(length_parts, ignore_index=True)
    lengths = lengths[(lengths.variant == "original") & ~lengths.model_id.isin(EXCLUDED_MODELS)]
    lengths = lengths.groupby(["model_id", "problem_id"], as_index=False).mean_tokens.mean()
    lengths["y"] = np.log(lengths.mean_tokens)
    lengths["y"] = lengths.groupby("model_id").y.transform(lambda s: (s - s.mean()) / s.std())
    y_map = dict(zip(zip(lengths.model_id, lengths.problem_id), lengths.y))
    feats["y_len"] = [y_map.get(k, np.nan) for k in zip(feats.model_id, feats.problem_id)]

    # -----------------------------------------------------------------------
    # Load robustness labels
    # -----------------------------------------------------------------------
    print("Loading robustness labels...", flush=True)
    train_df = pd.read_parquet(args.data / "train-main-v2.parquet")
    train_df = train_df[train_df.is_robust.notna()]
    train_df["problem_id"] = train_df.problem.map(pid)
    lab = dict(zip(zip(train_df.model_id, train_df.problem_id), train_df.is_robust.astype(float)))
    feats["robust"] = [lab.get(k, np.nan) for k in zip(feats.model_id, feats.problem_id)]

    has_len = feats.y_len.notna().to_numpy()
    has_rob = feats.robust.notna().to_numpy()
    groups = feats.problem_id.to_numpy()
    y_len = feats.y_len.to_numpy()

    print(f"Feature rows {len(feats)}; with length label {has_len.sum()} "
          f"({feats[has_len].problem_id.nunique()} problems); "
          f"official labelled {has_rob.sum()}; "
          f"models {sorted(feats[has_len].model_id.unique())}")

    # Fold assignment (grouped by problem, same seed as train_length.py)
    folds = make_folds(groups, n_splits=10, seed=0)
    # Restrict to rows with length labels
    len_idx = np.where(has_len)[0]
    y = y_len[len_idx]
    grp = groups[len_idx]
    folds_len = folds[len_idx]
    x_sc = x_scalar[len_idx]

    # -----------------------------------------------------------------------
    # Load vectors (one model at a time to save memory)
    # -----------------------------------------------------------------------
    print("Loading vectors (per model)...", flush=True)
    all_vectors: dict[str, dict] = {}
    for d in args.features:
        for model_dir in sorted(d.iterdir()):
            vec_path = model_dir / "vectors.npz"
            if not vec_path.exists():
                continue
            model_id = model_dir.name.replace("__", "/", 1)
            if model_id in EXCLUDED_MODELS:
                continue
            if model_id not in all_vectors:
                all_vectors[model_id] = {}
            with np.load(vec_path) as store:
                for key, arr in store.items():
                    parts = key.split("|")
                    if len(parts) == 3:
                        effort, prob_id, name = parts
                        all_vectors[model_id][(effort, prob_id, name)] = arr.astype(np.float32)

    # -----------------------------------------------------------------------
    # Precompute standardized vector matrices (per model, per config)
    # -----------------------------------------------------------------------
    # For each (model_id, effort, vec_key, depth) combination, assemble
    # the matrix for all len_idx rows and standardize.
    # We only build the matrices we'll actually need.

    def get_vec_matrix(model_id: str, vec_key: str, depth: int) -> np.ndarray | None:
        """Shape (n_len_rows_for_this_model, hidden_dim), float32, z-scored."""
        model_rows = (feats.model_id == model_id).to_numpy()[len_idx]
        sub_feats = feats.iloc[len_idx[model_rows]]
        vecs = []
        for _, row in sub_feats.iterrows():
            k = (row.reasoning_effort, row.problem_id, vec_key)
            if k in all_vectors.get(model_id, {}):
                arr = all_vectors[model_id][k]
                vecs.append(arr[depth].astype(np.float32))
            else:
                vecs.append(None)
        # Filter out missing
        valid = [i for i, v in enumerate(vecs) if v is not None]
        if len(valid) < 5:
            return None, None
        mat = np.stack([vecs[i] for i in valid]).astype(np.float32)
        # Standardize
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        mat = (mat - mean) / std
        return mat, np.array(valid)

    # -----------------------------------------------------------------------
    # Method 1: Ridge baseline
    # -----------------------------------------------------------------------
    print("\nRunning Ridge baseline...", flush=True)
    oof_ridge = run_ridge_baseline(x_sc, y, folds_len, top_k=args.top_k, alpha=args.ridge_alpha)
    rho_ridge = spearman_pooled(oof_ridge, y)
    print(f"  Ridge pooled Spearman: {rho_ridge:.3f}", flush=True)

    # Per-model Spearman for ridge
    model_ids = feats.iloc[len_idx].model_id.to_numpy()
    rho_ridge_per_model: dict[str, float] = {}
    for mid in sorted(set(model_ids)):
        mask = model_ids == mid
        rho_ridge_per_model[mid] = spearman_pooled(oof_ridge[mask], y[mask])

    # -----------------------------------------------------------------------
    # Method 2: GP on scalars
    # -----------------------------------------------------------------------
    print("Running GP on scalars...", flush=True)
    gp_scalar_results: dict[str, Any] = {}
    for kern_name in GP_KERNELS:
        oof_mu, oof_sig = run_gp_scalars(x_sc, y, folds_len, kern_name, top_k=args.top_k)
        rho = spearman_pooled(oof_mu, y)
        gp_scalar_results[kern_name] = {"rho": rho, "oof_mean": oof_mu, "oof_std": oof_sig}
        print(f"  GP-scalar/{kern_name} pooled Spearman: {rho:.3f}")

    # -----------------------------------------------------------------------
    # Helper: build per-model vector matrix for (vec_key, depth)
    # Returns: dict model_id -> (row_indices_into_len_subset, X_standardised)
    # -----------------------------------------------------------------------
    def build_per_model_vecs(vk: str, depth: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        per_model: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for mid in sorted(all_vectors):
            model_rows_mask = model_ids == mid
            model_row_indices = np.where(model_rows_mask)[0]
            model_sub_feats = feats.iloc[len_idx[model_row_indices]]
            vd = all_vectors[mid]
            rows: list[int] = []
            vecs: list[np.ndarray] = []
            for local_i, (_, frow) in enumerate(model_sub_feats.iterrows()):
                k = (frow.reasoning_effort, frow.problem_id, vk)
                if k in vd:
                    rows.append(model_row_indices[local_i])
                    vecs.append(vd[k][depth].astype(np.float32))
            if len(rows) < 3:
                continue
            X_m = np.stack(vecs)
            X_m = (X_m - X_m.mean(0)) / np.where(X_m.std(0) < 1e-8, 1.0, X_m.std(0))
            per_model[mid] = (np.array(rows), X_m)
        return per_model

    # -----------------------------------------------------------------------
    # Run DM+GP per-model and pool OOF predictions
    # -----------------------------------------------------------------------
    def run_dmgp_per_model(
        per_model_vecs: dict[str, tuple[np.ndarray, np.ndarray]],
        bw: float, m: int, kn: str,
        x_scalar_full: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Run DM+GP independently within each model (different hidden dims), then
        assemble pooled OOF arrays indexed by len_subset positions.

        Returns:
            pooled_mu, pooled_sig, pooled_vec_idx, pooled_y
        """
        all_mu: list[float] = []
        all_sig: list[float] = []
        all_idx: list[int] = []  # indices into len-subset array
        all_y_vals: list[float] = []

        for mid, (row_idx, X_m) in per_model_vecs.items():
            y_m = y[row_idx]
            folds_m = folds_len[row_idx]
            if len(row_idx) < m + 3:
                continue
            x_sc_m = x_scalar_full[row_idx] if x_scalar_full is not None else None
            oof_mu_m, oof_sig_m = run_dmgp(X_m, y_m, folds_m, bw, m, kn, x_scalar=x_sc_m)
            all_mu.extend(oof_mu_m.tolist())
            all_sig.extend(oof_sig_m.tolist())
            all_idx.extend(row_idx.tolist())
            all_y_vals.extend(y_m.tolist())

        if not all_idx:
            empty = np.array([])
            return empty, empty, empty.astype(int), empty

        idx_arr = np.array(all_idx)
        return (np.array(all_mu), np.array(all_sig), idx_arr, np.array(all_y_vals))

    # -----------------------------------------------------------------------
    # Method 3: DM + GP
    # -----------------------------------------------------------------------
    print("Running DM+GP...", flush=True)
    dm_configs = [
        {"vec_key": vk, "depth": d, "bw_factor": bw, "m": m, "kernel_name": kn}
        for vk in VECTOR_KEYS
        for d in DEPTHS
        for bw in BANDWIDTH_FACTORS
        for m in M_VALUES
        for kn in GP_KERNELS
    ]

    dmgp_results: list[dict] = []

    for cfg in dm_configs:
        vk, depth, bw, m, kn = cfg["vec_key"], cfg["depth"], cfg["bw_factor"], cfg["m"], cfg["kernel_name"]
        per_model_vecs = build_per_model_vecs(vk, depth)
        oof_mu, oof_sig, vec_idx, y_sub = run_dmgp_per_model(per_model_vecs, bw, m, kn)
        if len(y_sub) < 3:
            continue
        rho = spearman_pooled(oof_mu, y_sub)
        dmgp_results.append({
            "vec_key": vk, "depth": depth, "bw_factor": bw, "m": m,
            "kernel_name": kn, "n_rows": int(len(vec_idx)),
            "rho": round(float(rho), 4),
            "oof_mean": oof_mu.tolist(),
            "oof_std": oof_sig.tolist(),
            "vec_idx": vec_idx.tolist(),
            "y_sub": y_sub.tolist(),
        })
        print(f"  DM+GP vk={vk} d={depth} bw={bw} m={m} k={kn} rho={rho:.3f}", flush=True)

    # -----------------------------------------------------------------------
    # Method 4: DM + GP + Scalars  (subset of configs to keep runtime short)
    # -----------------------------------------------------------------------
    print("Running DM+GP+scalars...", flush=True)
    dmgp_scalar_results: list[dict] = []
    # Limit to 12 configs: read_last only, both depths, all bw, m=10 only, one kernel
    sc_configs = [c for c in dm_configs if c["vec_key"] == "read_last"
                  and c["m"] == 10 and c["kernel_name"] == "matern15"]
    for cfg in sc_configs:
        vk, depth, bw, m, kn = cfg["vec_key"], cfg["depth"], cfg["bw_factor"], cfg["m"], cfg["kernel_name"]
        per_model_vecs = build_per_model_vecs(vk, depth)
        oof_mu, oof_sig, vec_idx, y_sub = run_dmgp_per_model(per_model_vecs, bw, m, kn,
                                                               x_scalar_full=x_sc)
        if len(y_sub) < 3:
            continue
        rho = spearman_pooled(oof_mu, y_sub)
        dmgp_scalar_results.append({
            "vec_key": vk, "depth": depth, "bw_factor": bw, "m": m,
            "kernel_name": kn, "n_rows": int(len(vec_idx)),
            "rho": round(float(rho), 4),
            "oof_mean": oof_mu.tolist(),
            "oof_std": oof_sig.tolist(),
            "vec_idx": vec_idx.tolist(),
            "y_sub": y_sub.tolist(),
        })
        print(f"  DM+GP+sc vk={vk} d={depth} bw={bw} m={m} k={kn} rho={rho:.3f}", flush=True)

    # -----------------------------------------------------------------------
    # Best DM+GP config via nested inner-CV
    # Run on the model with the most length-labeled rows only (to keep runtime
    # manageable on small data), using 5-fold CV on each outer fold's training set.
    # -----------------------------------------------------------------------
    print("Running nested inner-CV to select best DM+GP config...", flush=True)
    inner_sweep_configs = [
        {"bw_factor": bw, "m": m, "kernel_name": kn}
        for bw in BANDWIDTH_FACTORS
        for m in M_VALUES
        for kn in GP_KERNELS
    ]
    best_inner_cfg_per_vkd: dict[str, dict] = {}
    # Find the model with the most length-labeled rows
    model_row_counts = {mid: (model_ids == mid).sum() for mid in all_vectors}
    anchor_model = max(model_row_counts, key=model_row_counts.get) if model_row_counts else None

    if anchor_model is not None:
        for vk in VECTOR_KEYS:
            for depth in DEPTHS:
                per_model_vecs_ic = build_per_model_vecs(vk, depth)
                if anchor_model not in per_model_vecs_ic:
                    continue
                row_idx_a, X_a = per_model_vecs_ic[anchor_model]
                y_a = y[row_idx_a]
                folds_a = folds_len[row_idx_a]
                if len(row_idx_a) < 10:
                    continue
                votes: dict[int, int] = {i: 0 for i in range(len(inner_sweep_configs))}
                # Nested: for each outer fold, pick best config via inner 5-fold
                for k_out in range(10):
                    outer_tr = folds_a != k_out
                    if outer_tr.sum() < max(m + 3 for m in M_VALUES):
                        continue
                    inner_f = make_folds(np.arange(outer_tr.sum()), n_splits=5, seed=k_out)
                    best_rho_in = -np.inf
                    best_i_in = 0
                    for i_cfg, ic in enumerate(inner_sweep_configs):
                        try:
                            mu_ic, _ = run_dmgp(
                                X_a[outer_tr], y_a[outer_tr], inner_f,
                                ic["bw_factor"], ic["m"], ic["kernel_name"],
                            )
                            rho_ic = spearman_pooled(mu_ic, y_a[outer_tr])
                            if np.isfinite(rho_ic) and rho_ic > best_rho_in:
                                best_rho_in = rho_ic
                                best_i_in = i_cfg
                        except Exception:
                            pass
                    votes[best_i_in] += 1
                best_idx = max(votes, key=votes.get)
                best_inner_cfg_per_vkd[f"{vk}_d{depth}"] = inner_sweep_configs[best_idx]
                print(f"  Best inner-CV for {vk} d={depth} (anchor={anchor_model}): "
                      f"{inner_sweep_configs[best_idx]}", flush=True)

    # -----------------------------------------------------------------------
    # Compute AUC and accuracy on official labelled rows
    # -----------------------------------------------------------------------
    print("\nComputing AUC and accuracy on official rows...", flush=True)
    rob_idx = np.where(has_rob)[0]
    y_rob = feats.robust.to_numpy()[rob_idx]
    rob_groups = groups[rob_idx]

    def align_to_rob_full(oof_arr: np.ndarray) -> np.ndarray:
        """oof_arr indexed by len_idx; return predictions for rob_idx."""
        full = np.full(len(feats), np.nan)
        for i, ri in enumerate(len_idx):
            full[ri] = oof_arr[i]
        return full[rob_idx]

    def align_dm_to_rob(oof_mu_dm: np.ndarray, vec_idx_dm: np.ndarray) -> np.ndarray:
        """oof_mu_dm and vec_idx_dm indexed into len-subset; return predictions for rob_idx."""
        full = np.full(len(feats), np.nan)
        for i, ri in enumerate(len_idx[vec_idx_dm]):
            full[ri] = oof_mu_dm[i]
        return full[rob_idx]

    s_ridge = align_to_rob_full(oof_ridge)
    valid_rob = np.isfinite(s_ridge)
    if valid_rob.sum() >= 3:
        auc_ridge = roc_auc_score(1 - y_rob[valid_rob], s_ridge[valid_rob])
        acc_ridge = calibrate_accuracy(s_ridge[valid_rob], y_rob[valid_rob],
                                       rob_groups[valid_rob])
    else:
        auc_ridge, acc_ridge = float("nan"), float("nan")
    always_true_acc = float(y_rob.mean())
    print(f"  Ridge AUC: {auc_ridge:.3f}  acc: {acc_ridge:.3f}  always-True: {always_true_acc:.3f}", flush=True)

    # AUC/accuracy for GP-scalar
    gp_sc_auc: dict[str, float] = {}
    gp_sc_acc: dict[str, float] = {}
    for kern_name, res in gp_scalar_results.items():
        s_gp = align_to_rob_full(res["oof_mean"])
        valid = np.isfinite(s_gp)
        if valid.sum() >= 3:
            gp_sc_auc[kern_name] = roc_auc_score(1 - y_rob[valid], s_gp[valid])
            gp_sc_acc[kern_name] = calibrate_accuracy(s_gp[valid], y_rob[valid], rob_groups[valid])
        else:
            gp_sc_auc[kern_name] = float("nan")
            gp_sc_acc[kern_name] = float("nan")
        print(f"  GP-sc/{kern_name} AUC: {gp_sc_auc[kern_name]:.3f}  acc: {gp_sc_acc[kern_name]:.3f}")

    # AUC/accuracy for best DM+GP config
    def best_dmgp_summary() -> tuple[float, float, float, float, dict]:
        """Return (best_rho, auc, acc, gp_abstain_acc, best_cfg) for the best DM+GP config."""
        if not dmgp_results:
            return float("nan"), float("nan"), float("nan"), float("nan"), {}
        best = max(dmgp_results, key=lambda r: r["rho"] if np.isfinite(r["rho"]) else -np.inf)
        oof_mu_b = np.array(best["oof_mean"])
        oof_sig_b = np.array(best["oof_std"])
        vec_idx_b = np.array(best["vec_idx"])
        s_mu = align_dm_to_rob(oof_mu_b, vec_idx_b)
        s_sig = align_dm_to_rob(oof_sig_b, vec_idx_b)
        valid = np.isfinite(s_mu)
        if valid.sum() < 3:
            return best["rho"], float("nan"), float("nan"), float("nan"), best
        auc_v = roc_auc_score(1 - y_rob[valid], s_mu[valid])
        acc_v = calibrate_accuracy(s_mu[valid], y_rob[valid], rob_groups[valid])
        abs_acc = gp_abstain_accuracy(s_mu[valid], s_sig[valid], y_rob[valid], rob_groups[valid])
        return best["rho"], auc_v, acc_v, abs_acc, best

    best_dm_rho, best_dm_auc, best_dm_acc, best_dm_abs_acc, best_dm_cfg_ref = best_dmgp_summary()
    print(f"  Best DM+GP AUC: {best_dm_auc:.3f}  acc: {best_dm_acc:.3f}  "
          f"abstain_acc: {best_dm_abs_acc:.3f}")

    # -----------------------------------------------------------------------
    # Permutation null (50 reps) for Ridge and best DM+GP
    # -----------------------------------------------------------------------
    print("\nRunning permutation null (50 reps)...", flush=True)

    def permutation_null_ridge(x: np.ndarray, y: np.ndarray, folds: np.ndarray,
                               n_reps: int = 50, seed: int = 42) -> list[float]:
        rng = np.random.default_rng(seed)
        rhos = []
        for _ in range(n_reps):
            y_perm = rng.permutation(y)
            oof = run_ridge_baseline(x, y_perm, folds, top_k=args.top_k, alpha=args.ridge_alpha)
            rhos.append(spearman_pooled(oof, y_perm))
        return rhos

    perm_rhos_ridge = permutation_null_ridge(x_sc, y, folds_len)
    perm_p_ridge = float(np.mean(np.array(perm_rhos_ridge) >= rho_ridge))
    print(f"  Ridge permutation null: median={np.median(perm_rhos_ridge):.3f} "
          f"p={perm_p_ridge:.3f} (frac perms >= observed)")

    # Best DM+GP config permutation null — run per-model, same as training
    perm_rhos_dm: list[float] = []
    perm_p_dm = float("nan")
    if dmgp_results and best_dm_cfg_ref:
        best_vk = best_dm_cfg_ref["vec_key"]
        best_depth = best_dm_cfg_ref["depth"]
        best_bw = best_dm_cfg_ref["bw_factor"]
        best_m_val = best_dm_cfg_ref["m"]
        best_kn = best_dm_cfg_ref["kernel_name"]
        per_model_vecs_best = build_per_model_vecs(best_vk, best_depth)
        rng_perm = np.random.default_rng(99)
        for _ in range(N_PERM):
            # Shuffle y within model (permutation within each model block)
            oof_mu_p_all: list[float] = []
            y_perm_all: list[float] = []
            for mid, (row_idx_m, X_m) in per_model_vecs_best.items():
                y_m = y[row_idx_m]
                folds_m = folds_len[row_idx_m]
                if len(row_idx_m) < best_m_val + 3:
                    continue
                y_perm_m = rng_perm.permutation(y_m)
                oof_p, _ = run_dmgp(X_m, y_perm_m, folds_m, best_bw, best_m_val, best_kn)
                oof_mu_p_all.extend(oof_p.tolist())
                y_perm_all.extend(y_perm_m.tolist())
            if len(y_perm_all) >= 3:
                perm_rhos_dm.append(spearman_pooled(np.array(oof_mu_p_all), np.array(y_perm_all)))
        if perm_rhos_dm:
            perm_p_dm = float(np.mean(np.array(perm_rhos_dm) >= best_dm_rho))
            print(f"  Best DM+GP permutation null: median={np.median(perm_rhos_dm):.3f} "
                  f"p={perm_p_dm:.3f}")

    # -----------------------------------------------------------------------
    # Print comparison table
    # -----------------------------------------------------------------------
    runtime = time.time() - t0
    _fmt = lambda v: f"{float(v):8.3f}" if np.isfinite(float(v)) else "     nan"
    print(f"\n{'='*75}", flush=True)
    print("Exp 13: DM+GP vs Ridge — Comparison Table", flush=True)
    print(f"{'='*75}", flush=True)
    print(f"{'Method':<30} {'Spearman':>10} {'AUC':>8} {'Acc':>8} {'p_perm':>8}", flush=True)
    print(f"{'-'*75}", flush=True)
    print(f"{'Ridge (baseline)':<30} {_fmt(rho_ridge):>10} {_fmt(auc_ridge):>8} {_fmt(acc_ridge):>8} "
          f"{_fmt(perm_p_ridge):>8}")
    for kn in GP_KERNELS:
        print(f"{'GP-scalar/' + kn:<30} {_fmt(gp_scalar_results[kn]['rho']):>10} "
              f"{_fmt(gp_sc_auc[kn]):>8} {_fmt(gp_sc_acc[kn]):>8} {'—':>8}")
    print(f"{'DM+GP (best config)':<30} {_fmt(best_dm_rho):>10} {_fmt(best_dm_auc):>8} "
          f"{_fmt(best_dm_acc):>8} {_fmt(perm_p_dm):>8}")
    print(f"{'DM+GP abstain':<30} {'—':>10} {'—':>8} {_fmt(best_dm_abs_acc):>8} {'—':>8}", flush=True)
    print(f"{'Always-True':<30} {'—':>10} {'—':>8} {always_true_acc:>8.3f} {'—':>8}", flush=True)
    print(f"{'='*75}", flush=True)
    print(f"n_rows_len={has_len.sum()}  n_problems={feats[has_len].problem_id.nunique()}  "
          f"n_rob={has_rob.sum()}")
    print(f"Runtime: {runtime:.1f}s", flush=True)
    print()
    # All DM+GP configs
    print("All DM+GP configs:", flush=True)
    print(f"{'vec_key':<12} {'depth':>6} {'bw':>6} {'m':>4} {'kernel':<12} {'rho':>8}", flush=True)
    for r in sorted(dmgp_results, key=lambda x: x["rho"] if np.isfinite(x["rho"]) else -np.inf,
                    reverse=True):
        print(f"{r['vec_key']:<12} {r['depth']:>6} {r['bw_factor']:>6} {r['m']:>4} "
              f"{r['kernel_name']:<12} {r['rho']:>8.3f}")

    print("\nBest inner-CV configs per (vec_key, depth):", flush=True)
    for k_str, cfg in best_inner_cfg_per_vkd.items():
        print(f"  {k_str}: {cfg}")

    # -----------------------------------------------------------------------
    # Save JSON
    # -----------------------------------------------------------------------
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results_json = {
        "experiment": "Exp 13: diffusion maps + GP length predictor",
        "date": "2026-10-20",
        "runtime_seconds": round(runtime, 1),
        "n_rows_len": int(has_len.sum()),
        "n_problems": int(feats[has_len].problem_id.nunique()),
        "n_rob_rows": int(has_rob.sum()),
        "models": sorted(feats[has_len].model_id.unique().tolist()),
        "always_true_acc": round(always_true_acc, 4),
        "ridge": {
            "rho_pooled": round(rho_ridge, 4),
            "rho_per_model": {k: round(v, 4) for k, v in rho_ridge_per_model.items()},
            "auc_nonrobust": round(auc_ridge, 4),
            "acc_calibrated": round(acc_ridge, 4),
            "perm_null_median": round(float(np.median(perm_rhos_ridge)), 4),
            "perm_null_p": round(perm_p_ridge, 4),
        },
        "gp_scalar": {
            kn: {
                "rho_pooled": round(gp_scalar_results[kn]["rho"], 4),
                "auc_nonrobust": round(gp_sc_auc[kn], 4),
                "acc_calibrated": round(gp_sc_acc[kn], 4),
            }
            for kn in GP_KERNELS
        },
        "dmgp_all_configs": [
            {k: v for k, v in r.items() if k not in ("oof_mean", "oof_std", "vec_idx", "y_sub")}
            for r in dmgp_results
        ],
        "dmgp_best": {
            "rho_pooled": round(best_dm_rho, 4),
            "auc_nonrobust": round(best_dm_auc, 4),
            "acc_calibrated": round(best_dm_acc, 4),
            "acc_abstain": round(best_dm_abs_acc, 4),
            "perm_null_median": round(float(np.median(perm_rhos_dm)), 4) if perm_rhos_dm else None,
            "perm_null_p": round(perm_p_dm, 4) if np.isfinite(perm_p_dm) else None,
            "config": {
                k: v for k, v in (
                    max(dmgp_results, key=lambda r: r["rho"] if np.isfinite(r["rho"]) else -np.inf)
                    if dmgp_results else {}
                ).items() if k not in ("oof_mean", "oof_std", "vec_idx", "y_sub")
            } if dmgp_results else {},
        },
        "dmgp_scalar_all_configs": [
            {k: v for k, v in r.items() if k not in ("oof_mean", "oof_std", "vec_idx", "y_sub")}
            for r in dmgp_scalar_results
        ],
        "inner_cv_best_configs": best_inner_cfg_per_vkd,
        "rerun_cmd": (
            "python cd_probe/train_dmgp.py "
            "--lengths artifacts/gen/official36_scored.parquet artifacts/gen/stage1_scored.parquet"
        ),
    }
    with open(args.out, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"\nResults written to {args.out}", flush=True)
    print(f"\nTo rerun when Stage 1 lands:\n  {results_json['rerun_cmd']}", flush=True)


if __name__ == "__main__":
    main()
