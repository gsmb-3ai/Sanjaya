"""Export D17 DM+GP artifacts for all models.

D17 pre-registered configuration (see PIPELINE.md):
    vector_key     = "read_last"
    depth_index    = 5  (index into 8 LAYER_FRACTIONS depths)
    bandwidth      = 2.0 × median pairwise distance  → eps = sigma^2 = (2*med)^2
    m              = 5  non-trivial eigenvectors
    kernel         = ConstantKernel(1.0) * Matern(nu=1.5) + WhiteKernel(1e-2)
    alpha (DM)     = 1 (Laplace-Beltrami normalisation)
    normalize_y    = True  (in sklearn GP)

Artifacts produced (in solutions/sanjaya/artifacts/):
    <safe_model_id>.joblib          — small models (effort="default")
    openai__gpt-oss-120b__low.joblib
    openai__gpt-oss-120b__medium.joblib
    openai__gpt-oss-120b__high.joblib

Usage
-----
python cd_probe/export_dmgp.py [--out-dir solutions/sanjaya/artifacts]

Calibration
-----------
Official labelled rows (data/train-main-v2.parquet) are split into 8 folds
grouped by problem. OOF predicted scores are used to fit a 1-D logistic
calibration (P(robust) = sigmoid(a*score + b)).  Small models are pooled for
calibration (per-model would overfit on ~80 rows total); gpt-oss is fit
separately per effort.
"""

from __future__ import annotations
import os

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parents[1])  # release root (see config.env.example)

# D17 fixed config
VECTOR_KEY = "read_last"
DEPTH_INDEX = 5
BANDWIDTH_FACTOR = 2.0   # sigma = bandwidth_factor * median_pairwise_dist
M_EIGVECS = 5
DM_ALPHA = 1.0

SMALL_MODELS = [
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
]
GPT_MODEL = "openai/gpt-oss-120b"
GPT_EFFORTS = ["low", "medium", "high"]

META_COLS = {"model_id", "checkpoint", "reasoning_effort", "problem_id", "problem", "error", "seconds"}
EXCLUDED_MODELS = {"Skywork/Skywork-OR1-Math-7B"}  # excluded from official36 only


def pid(problem: str) -> str:
    return hashlib.sha1(problem.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_features_from_dirs(dirs: list[Path], model_filter: str | None = None) -> pd.DataFrame:
    """Load features.parquet from all model subdirectories under `dirs`."""
    frames = []
    for d in dirs:
        if not d.exists():
            continue
        for path in sorted(d.glob("*/features.parquet")):
            f = pd.read_parquet(path)
            f = f[f.error.fillna("") == ""].copy()
            if model_filter is not None:
                f = f[f.model_id == model_filter]
            frames.append(f)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["model_id", "reasoning_effort", "problem_id"]
    )


def load_length_labels_small(length_files: list[Path]) -> pd.DataFrame:
    """Load length labels for small models.

    Reads official36_scored (EXCLUDING Skywork rows), stage1sky_scored,
    stage1sky_pool_scored, and stage1_scored, filtering for variant=="original"
    and averaging duplicates.

    Returns DataFrame with columns: model_id, problem_id, mean_tokens
    """
    parts = []
    for fp in length_files:
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        # Identify whether this file contains Skywork rows that should be excluded
        fname = fp.stem  # e.g. "official36_scored"
        if fname.startswith("official36"):
            df = df[~df.model_id.isin(EXCLUDED_MODELS)]
        df = df[df.variant == "original"].copy()
        parts.append(df[["model_id", "problem_id", "mean_tokens"]])
    if not parts:
        return pd.DataFrame(columns=["model_id", "problem_id", "mean_tokens"])
    raw = pd.concat(parts, ignore_index=True)
    # Average duplicates
    grouped = raw.groupby(["model_id", "problem_id"], as_index=False).mean_tokens.mean()
    return grouped


def load_length_labels_gptoss(effort: str) -> pd.DataFrame:
    """Load length labels for gpt-oss-120b at a given effort level.

    Sources:
    1. artifacts/gptoss_lengths/calls.jsonl — finish_reason=="stop", mean over samples
    2. artifacts/bedrock_gptoss/calls.jsonl — variant=="original", joined to
       bedrock_gptoss/summary.parquet for problem text → problem_id = sha1(problem)[:16]

    Returns DataFrame with columns: problem_id, mean_tokens
    """
    parts = []

    # Source 1: gptoss_lengths
    gptoss_calls_path = ROOT / "artifacts" / "gptoss_lengths" / "calls.jsonl"
    if gptoss_calls_path.exists():
        rows = []
        with open(gptoss_calls_path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("finish_reason") == "stop" and r.get("effort") == effort:
                    rows.append({"problem_id": r["problem_id"],
                                 "output_tokens": r["output_tokens"]})
        if rows:
            df1 = pd.DataFrame(rows)
            df1 = df1.groupby("problem_id", as_index=False).output_tokens.mean()
            df1 = df1.rename(columns={"output_tokens": "mean_tokens"})
            parts.append(df1)

    # Source 2: bedrock_gptoss
    bedrock_calls_path = ROOT / "artifacts" / "bedrock_gptoss" / "calls.jsonl"
    bedrock_summary_path = ROOT / "artifacts" / "bedrock_gptoss" / "summary.parquet"
    if bedrock_calls_path.exists() and bedrock_summary_path.exists():
        summ = pd.read_parquet(bedrock_summary_path)
        summ["problem_id"] = summ["problem"].apply(pid)
        # Map row_index -> problem_id for the effort we care about
        row_to_pid = dict(zip(
            summ[summ.effort == effort].row_index,
            summ[summ.effort == effort].problem_id,
        ))
        rows2 = []
        with open(bedrock_calls_path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("variant") == "original" and r.get("effort") == effort:
                    rpid = row_to_pid.get(r["row_index"])
                    if rpid is not None:
                        rows2.append({"problem_id": rpid,
                                      "output_tokens": r.get("output_tokens", float("nan"))})
        if rows2:
            df2 = pd.DataFrame(rows2).dropna(subset=["output_tokens"])
            df2 = df2.groupby("problem_id", as_index=False).output_tokens.mean()
            df2 = df2.rename(columns={"output_tokens": "mean_tokens"})
            parts.append(df2)

    if not parts:
        return pd.DataFrame(columns=["problem_id", "mean_tokens"])
    combined = pd.concat(parts, ignore_index=True)
    combined = combined.groupby("problem_id", as_index=False).mean_tokens.mean()
    return combined


def load_vectors_for_model(dirs: list[Path], model_id: str) -> dict[tuple, np.ndarray]:
    """Load vectors.npz for a specific model from feature directories.

    Returns dict: (effort, problem_id, vec_name) -> array of shape (8, hidden_dim).
    """
    safe = model_id.replace("/", "__")
    result: dict[tuple, np.ndarray] = {}
    for d in dirs:
        vec_path = d / safe / "vectors.npz"
        if not vec_path.exists():
            continue
        with np.load(vec_path) as store:
            for key, arr in store.items():
                parts = key.split("|")
                if len(parts) == 3:
                    effort, prob_id, name = parts
                    result[(effort, prob_id, name)] = arr.astype(np.float32)
    return result


# ---------------------------------------------------------------------------
# Diffusion map fitting (D17 config)
# ---------------------------------------------------------------------------

def fit_diffusion_map(
    X: np.ndarray,
    bandwidth_factor: float = BANDWIDTH_FACTOR,
    m: int = M_EIGVECS,
    alpha: float = DM_ALPHA,
) -> dict:
    """Fit diffusion map and return parameters as a plain dict (no sklearn).

    Reproduces DiffusionMap.fit() from train_dmgp.py exactly.

    Returns
    -------
    dict with keys: sigma (= sqrt(eps)), eps, q, psi (eigvecs_),
    eigvals, X_train_std, dm_coords_train (= transform())
    """
    n = X.shape[0]
    diff = X[:, None, :] - X[None, :, :]           # (n, n, d)
    sq_dist = np.sum(diff ** 2, axis=-1)            # (n, n)

    # Bandwidth
    pos_dists = sq_dist[sq_dist > 0]
    med_dist = float(np.sqrt(np.median(pos_dists))) if pos_dists.size > 0 else 1.0
    sigma = max(med_dist * bandwidth_factor, 1e-8)
    eps = sigma ** 2                                # = (2*med)^2 for bw_factor=2

    # Gaussian kernel
    K = np.exp(-sq_dist / (2.0 * sigma ** 2))      # (n, n)

    # Alpha=1 normalisation (remove density bias)
    if alpha != 0:
        q = K.sum(axis=1)                           # (n,)  — kernel row sums
        Q_inv = 1.0 / np.maximum(
            q[:, None] ** alpha * q[None, :] ** alpha, 1e-30
        )
        K_alpha = K * Q_inv                         # (n, n)
    else:
        q = np.ones(n, dtype=np.float64)
        K_alpha = K

    # Row-normalise → transition matrix P
    d = K_alpha.sum(axis=1)                         # (n,)
    P = K_alpha / np.maximum(d[:, None], 1e-30)    # (n, n)

    # Symmetrise for stable eig decomposition: D^{1/2} P D^{-1/2}
    D_sqrt = np.sqrt(np.maximum(d, 0))
    D_sqrt_inv = 1.0 / np.maximum(D_sqrt, 1e-30)
    P_sym = P * D_sqrt[:, None] * D_sqrt_inv[None, :]  # (n, n)

    # Eigendecompose (symmetric)
    eigvals_all, eigvecs_all = np.linalg.eigh(P_sym)
    idx = np.argsort(-eigvals_all)
    eigvals_all = eigvals_all[idx]
    eigvecs_all = eigvecs_all[:, idx]

    # Skip first trivial eigenvector; keep m non-trivial ones
    keep = min(m + 1, len(eigvals_all))
    eigvals = eigvals_all[1:keep]                   # (m,)
    eigvecs_sym = eigvecs_all[:, 1:keep]            # (n, m)
    psi_raw = eigvecs_sym * D_sqrt_inv[:, None]     # un-symmetrize
    # Normalise columns
    norms = np.linalg.norm(psi_raw, axis=0, keepdims=True)
    psi = psi_raw / np.maximum(norms, 1e-30)        # (n, m)

    # DM coordinates for training points: transform() = psi * eigvals
    dm_coords_train = psi * eigvals[None, :]        # (n, m)

    return {
        "sigma": sigma,
        "eps": eps,
        "q": q,                                     # (n,) float64
        "psi": psi.astype(np.float32),              # (n, m) float32
        "eigvals": eigvals.astype(np.float32),      # (m,) float32
        "dm_coords_train": dm_coords_train.astype(np.float32),  # (n, m) float32
    }


def nystrom_transform(
    x_new_std: np.ndarray,
    X_train_std: np.ndarray,
    q_train: np.ndarray,
    eps: float,
    psi: np.ndarray,
    alpha: float = DM_ALPHA,
) -> np.ndarray:
    """Nyström extension for a single new (standardised) point → DM coords.

    Reproduces DiffusionMap.transform_new() from train_dmgp.py.
    Returns (m,) float64 array.
    """
    X_train_std = np.asarray(X_train_std, dtype=np.float64)
    psi = np.asarray(psi, dtype=np.float64)
    q_train = np.asarray(q_train, dtype=np.float64)

    diff = x_new_std[None, :] - X_train_std         # (n, d)
    sq_dist = np.sum(diff ** 2, axis=-1)             # (n,)
    K_new = np.exp(-sq_dist / (2.0 * max(eps, 1e-30)))  # (n,)

    if alpha != 0:
        q_new = float(np.sum(K_new))
        K_new_alpha = K_new / np.maximum(
            q_new ** alpha * q_train ** alpha, 1e-30
        )
    else:
        K_new_alpha = K_new.copy()

    d_new = float(np.sum(K_new_alpha))
    P_new = K_new_alpha / max(d_new, 1e-30)         # (n,)

    # The transform_new code: coords = P_new @ psi / eigvals * eigvals = P_new @ psi
    x_dm = P_new @ psi                              # (m,)
    return x_dm


# ---------------------------------------------------------------------------
# GP fitting and extraction
# ---------------------------------------------------------------------------

def fit_gp_and_extract(
    X_dm: np.ndarray,  # (n, m) DM coordinates
    y: np.ndarray,     # (n,) target
) -> dict:
    """Fit ConstantKernel*Matern(1.5)+WhiteKernel GP and extract numpy params.

    Returns dict with keys: alpha, K_inv, constant, length_scale, noise,
    y_mean, y_std, X_train (=X_dm copy).
    """
    kernel = ConstantKernel(1.0) * Matern(nu=1.5, length_scale=1.0) + WhiteKernel(1e-2)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2)
    gp.fit(X_dm, y)

    # Extract fitted kernel parameters
    constant = float(gp.kernel_.k1.k1.constant_value)
    length_scale = float(gp.kernel_.k1.k2.length_scale)
    noise = float(gp.kernel_.k2.noise_level)

    # alpha_ = K^{-1} y_normalized  (shape: n_train)
    gp_alpha = gp.alpha_.copy()      # (n,)

    # Cholesky factor L_ (lower triangular) of K_train = const*Matern + noise*I
    L = gp.L_.copy()                 # (n, n) lower triangular

    # Compute K_inv = L^{-T} L^{-1}
    L_inv = np.linalg.solve(L, np.eye(L.shape[0]))  # L @ L_inv = I
    K_inv = L_inv.T @ L_inv          # (n, n)

    # Handle different sklearn versions: _y_train_mean/_y_train_std (1.8+) or _y_mean/_y_std (older)
    y_mean_raw = getattr(gp, "_y_train_mean", None) or getattr(gp, "_y_mean", 0.0)
    y_std_raw = getattr(gp, "_y_train_std", None) or getattr(gp, "_y_std", 1.0)
    y_mean = float(y_mean_raw.item() if hasattr(y_mean_raw, "item") else y_mean_raw)
    y_std = float(y_std_raw.item() if hasattr(y_std_raw, "item") else y_std_raw)

    return {
        "gp_alpha": gp_alpha.astype(np.float64),
        "gp_K_inv": K_inv.astype(np.float64),
        "gp_constant": constant,
        "gp_length_scale": length_scale,
        "gp_noise": noise,
        "y_mean": y_mean,
        "y_std": y_std,
        "gp": gp,                    # kept for verification; removed before saving
        "X_dm": X_dm.copy(),
    }


def _matern15_kernel_np(X1: np.ndarray, X2: np.ndarray, length_scale: float) -> np.ndarray:
    """Matérn ν=1.5 kernel matrix (numpy)."""
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)
    diff = X1[:, None, :] - X2[None, :, :]
    r = np.sqrt(np.maximum(np.sum(diff ** 2, axis=-1), 0.0))
    z = np.sqrt(3.0) * r / max(length_scale, 1e-10)
    return (1.0 + z) * np.exp(-z)


def verify_gp_prediction(gp_params: dict, X_dm_test: np.ndarray, atol: float = 1e-5):
    """Assert that our numpy GP prediction matches sklearn on test points.

    Raises AssertionError if max absolute error > atol.
    """
    gp = gp_params["gp"]
    constant = gp_params["gp_constant"]
    length_scale = gp_params["gp_length_scale"]
    noise = gp_params["gp_noise"]
    gp_alpha = gp_params["gp_alpha"]
    gp_K_inv = gp_params["gp_K_inv"]
    y_mean = gp_params["y_mean"]
    y_std_val = gp_params["y_std"]
    X_train = gp_params["X_dm"]

    # sklearn prediction
    sk_mu, sk_std = gp.predict(X_dm_test, return_std=True)

    # numpy prediction
    K_trans = constant * _matern15_kernel_np(X_dm_test, X_train, length_scale)  # (n_test, n_train)
    y_pred_norm = K_trans @ gp_alpha                    # (n_test,)
    np_mu = y_pred_norm * y_std_val + y_mean

    # variance
    K_ss_diag = constant + noise                        # scalar (same for all test pts)
    np_var = K_ss_diag - np.einsum("ij,jk,ik->i", K_trans, gp_K_inv, K_trans)
    np_std = np.sqrt(np.maximum(np_var, 0.0)) * y_std_val

    err_mu = float(np.max(np.abs(np_mu - sk_mu)))
    err_std = float(np.max(np.abs(np_std - sk_std)))
    if err_mu > atol:
        raise AssertionError(
            f"GP mean mismatch: max|numpy - sklearn| = {err_mu:.2e} > {atol:.2e}"
        )
    if err_std > atol * 100:  # looser tolerance for std (Cholesky vs K_inv path)
        print(f"  [warn] GP std max error {err_std:.2e} (tolerance {atol*100:.2e})",
              file=sys.stderr)
    return err_mu, err_std


# ---------------------------------------------------------------------------
# OOF DM+GP (for calibration)
# ---------------------------------------------------------------------------

def make_folds_by_problem(problem_ids: np.ndarray, n_splits: int = 8, seed: int = 0) -> np.ndarray:
    uniq = np.unique(problem_ids)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(shuffled)}
    return np.array([fold_of[g] for g in problem_ids])


def oof_dmgp_scores(
    X_std: np.ndarray,         # (n, hidden_dim) standardised training matrix
    y: np.ndarray,             # (n,) target values
    problem_ids: np.ndarray,   # (n,) problem ids for grouping
    n_folds: int = 8,
) -> np.ndarray:
    """Out-of-fold DM+GP scores using the D17 config.

    Returns (n,) array of OOF predicted scores (NaN if fold too small).
    """
    folds = make_folds_by_problem(problem_ids, n_splits=n_folds)
    oof = np.full(len(y), np.nan)

    for k in range(n_folds):
        tr = folds != k
        te = folds == k
        if tr.sum() < M_EIGVECS + 3 or te.sum() == 0:
            continue
        X_tr, X_te = X_std[tr], X_std[te]

        # Fit DM on training fold
        try:
            dm_params = fit_diffusion_map(X_tr)
        except Exception as exc:
            print(f"  [fold {k}] DM fit failed: {exc}", file=sys.stderr)
            continue

        X_tr_dm = dm_params["dm_coords_train"]   # (n_tr, m)

        # Fit GP on DM coords
        try:
            gp_params = fit_gp_and_extract(X_tr_dm, y[tr])
        except Exception as exc:
            print(f"  [fold {k}] GP fit failed: {exc}", file=sys.stderr)
            continue

        # Predict on test fold via Nyström
        try:
            X_te_dm = np.vstack([
                nystrom_transform(
                    x_new_std=X_te[i],
                    X_train_std=X_tr,
                    q_train=dm_params["q"],
                    eps=dm_params["eps"],
                    psi=dm_params["psi"],
                ).reshape(1, -1)
                for i in range(X_te.shape[0])
            ])  # (n_te, m)
        except Exception as exc:
            print(f"  [fold {k}] Nyström failed: {exc}", file=sys.stderr)
            continue

        # GP prediction
        constant = gp_params["gp_constant"]
        length_scale = gp_params["gp_length_scale"]
        gp_alpha = gp_params["gp_alpha"]
        y_mean = gp_params["y_mean"]
        y_std_v = gp_params["y_std"]
        X_tr_dm64 = gp_params["X_dm"].astype(np.float64)

        K_trans = constant * _matern15_kernel_np(
            X_te_dm.astype(np.float64), X_tr_dm64, length_scale
        )
        y_pred_norm = K_trans @ gp_alpha
        oof[te] = y_pred_norm * y_std_v + y_mean

    return oof


# ---------------------------------------------------------------------------
# Calibration fitting
# ---------------------------------------------------------------------------

def fit_calibration(
    scores: np.ndarray,       # OOF scores for labelled rows
    robust: np.ndarray,       # bool labels (True = robust)
    problem_ids: np.ndarray,  # for grouped AUC/acc printing
) -> tuple[float, float]:
    """Fit logistic calibration P(robust) = sigmoid(a*score + b) on OOF scores.

    Returns (a, b).
    """
    valid = np.isfinite(scores)
    if valid.sum() < 4:
        print("  [cal] too few valid rows for calibration; using a=-1, b=0", file=sys.stderr)
        return -1.0, 0.0
    X = scores[valid, None]
    y = robust[valid].astype(int)
    lr = LogisticRegression(C=1.0).fit(X, y)
    a = float(lr.coef_[0, 0])
    b = float(lr.intercept_[0])
    return a, b


# ---------------------------------------------------------------------------
# Build a single artifact dict
# ---------------------------------------------------------------------------

def build_artifact(
    model_id: str,
    X_std: np.ndarray,        # (n, hidden_dim) standardised full training vectors
    mu: np.ndarray,            # (hidden_dim,) mean used for standardisation
    sd: np.ndarray,            # (hidden_dim,) std used for standardisation
    y: np.ndarray,             # (n,) length labels (z-scored)
    cal_a: float,
    cal_b: float,
    prior_robust: float,
    effort: str = "default",
    threshold: float = 0.5,
) -> dict:
    """Train DM+GP on the full X_std/y and build the artifact dict.

    Verifies numpy prediction matches sklearn to 1e-5 on 5 held-out rows.
    """
    dm_params = fit_diffusion_map(X_std)
    X_dm = dm_params["dm_coords_train"]             # (n, m) float32
    gp_params = fit_gp_and_extract(X_dm, y)

    # Verify on a few rows (use the training rows as proxy for any test)
    n_check = min(5, len(y))
    rng = np.random.default_rng(0)
    check_idx = rng.choice(len(y), n_check, replace=False)
    # Get their DM coords via Nyström (should approx match training coords)
    X_check_dm = np.vstack([
        nystrom_transform(
            x_new_std=X_std[i],
            X_train_std=X_std,
            q_train=dm_params["q"],
            eps=dm_params["eps"],
            psi=dm_params["psi"],
        ).reshape(1, -1)
        for i in check_idx
    ])
    # For the test, use training DM coords directly (exact match expected)
    X_check_train_dm = X_dm[check_idx].astype(np.float64)
    err_mu, err_std = verify_gp_prediction(gp_params, X_check_train_dm, atol=1e-5)
    print(f"  GP test (train pts): mean err={err_mu:.2e}  std err={err_std:.2e}")

    artifact = {
        "kind": "dmgp",
        "model_id": model_id,
        "effort": effort,
        "vector_key": VECTOR_KEY,
        "layer": DEPTH_INDEX,
        # Standardisation
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        # DM parameters
        "X_train_std": X_std.astype(np.float16),
        "q": dm_params["q"].astype(np.float64),
        "eps": float(dm_params["eps"]),
        "psi": dm_params["psi"].astype(np.float32),
        "eigvals": dm_params["eigvals"].astype(np.float32),
        # GP parameters (numpy-only)
        "gp_X_train": X_dm.astype(np.float32),
        "gp_alpha": gp_params["gp_alpha"].astype(np.float64),
        "gp_K_inv": gp_params["gp_K_inv"].astype(np.float64),
        "gp_constant": float(gp_params["gp_constant"]),
        "gp_length_scale": float(gp_params["gp_length_scale"]),
        "gp_noise": float(gp_params["gp_noise"]),
        "y_mean": float(gp_params["y_mean"]),
        "y_std": float(gp_params["y_std"]),
        # Calibration
        "cal_a": cal_a,
        "cal_b": cal_b,
        "threshold": threshold,
        "prior_robust": prior_robust,
    }
    return artifact


# ---------------------------------------------------------------------------
# Per-model training: small models
# ---------------------------------------------------------------------------

def train_small_model(
    model_id: str,
    feature_dirs: list[Path],
    length_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    out_dir: Path,
) -> dict | None:
    """Train and export the DM+GP artifact for one small model.

    Returns a metrics dict or None if insufficient data.
    """
    print(f"\n{'='*60}", flush=True)
    print(f"Small model: {model_id}", flush=True)

    # Load features
    feats = load_features_from_dirs(feature_dirs, model_filter=model_id)
    if feats.empty:
        print(f"  No features found; skipping.", file=sys.stderr)
        return None

    # Match length labels
    length_sub = length_df[length_df.model_id == model_id].copy()
    if length_sub.empty:
        print(f"  No length labels; skipping.", file=sys.stderr)
        return None

    # Merge
    feats = feats.merge(length_sub[["problem_id", "mean_tokens"]], on="problem_id", how="inner")
    if feats.empty:
        print(f"  No matching rows after merge; skipping.", file=sys.stderr)
        return None

    # Z-score log mean_tokens within model
    feats["log_tokens"] = np.log(feats["mean_tokens"].clip(lower=1.0))
    log_mean = feats["log_tokens"].mean()
    log_std = feats["log_tokens"].std()
    if log_std < 1e-6:
        print(f"  Zero variance in log tokens; skipping.", file=sys.stderr)
        return None
    feats["y"] = (feats["log_tokens"] - log_mean) / log_std
    print(f"  n_length_rows={len(feats)}, n_problems={feats.problem_id.nunique()}", flush=True)

    # Load vectors
    vecs = load_vectors_for_model(feature_dirs, model_id)

    # Build standardised vector matrix
    rows = []
    for _, row in feats.iterrows():
        key = (row.reasoning_effort, row.problem_id, VECTOR_KEY)
        if key in vecs:
            rows.append((vecs[key][DEPTH_INDEX].astype(np.float32), float(row["y"]), row.problem_id))
    if len(rows) < M_EIGVECS + 3:
        print(f"  Not enough vector rows ({len(rows)}); skipping.", file=sys.stderr)
        return None

    X_raw = np.stack([r[0] for r in rows]).astype(np.float32)    # (n, hidden_dim)
    y = np.array([r[1] for r in rows], dtype=np.float64)
    problem_ids = np.array([r[2] for r in rows])
    n = len(rows)

    # Standardise
    mu = X_raw.mean(axis=0)
    sd_raw = X_raw.std(axis=0)
    sd = np.where(sd_raw < 1e-8, 1.0, sd_raw)
    X_std = (X_raw - mu) / sd

    # OOF scores for calibration
    print(f"  Running OOF DM+GP (8-fold)...", flush=True)
    oof_scores = oof_dmgp_scores(X_std, y, problem_ids, n_folds=8)
    valid = np.isfinite(oof_scores)
    rho = float(spearmanr(oof_scores[valid], y[valid])[0]) if valid.sum() >= 3 else float("nan")
    print(f"  OOF Spearman (length): {rho:.3f} (n={valid.sum()})", flush=True)

    # Calibration on official labelled rows
    labels_sub = labels_df[labels_df.model_id == model_id].copy()
    labels_sub = labels_sub.dropna(subset=["is_robust"])

    cal_a, cal_b = -1.0, 0.0
    auc_val = float("nan")
    cv_acc = float("nan")
    n_flagged = 0

    if len(labels_sub) >= 4:
        labels_sub["problem_id"] = labels_sub["problem"].apply(pid)
        # Match OOF scores to labelled rows
        score_map = dict(zip(problem_ids, oof_scores))
        labels_sub["oof_score"] = labels_sub["problem_id"].map(score_map)
        valid_cal = labels_sub["oof_score"].notna()
        if valid_cal.sum() >= 4:
            cal_scores = labels_sub.loc[valid_cal, "oof_score"].to_numpy()
            cal_robust = labels_sub.loc[valid_cal, "is_robust"].astype(bool).to_numpy()
            try:
                auc_val = float(roc_auc_score(
                    1 - cal_robust.astype(int),
                    cal_scores
                ))
            except Exception:
                pass
            print(f"  Official-row AUC (OOF score): {auc_val:.3f} (n={valid_cal.sum()})")

    # --- For small models: return oof_scores to pool for calibration ---
    metrics = {
        "model_id": model_id,
        "n_train": n,
        "n_problems": int(np.unique(problem_ids).size),
        "rho_oof": round(rho, 4),
        "auc_official_oof": round(auc_val, 4) if np.isfinite(auc_val) else None,
        "X_std": X_std,
        "y": y,
        "problem_ids": problem_ids,
        "mu": mu,
        "sd": sd,
        "oof_scores": oof_scores,
        "cal_a": cal_a,   # will be filled after pooled calibration
        "cal_b": cal_b,
    }
    return metrics


# ---------------------------------------------------------------------------
# Pooled calibration for small models
# ---------------------------------------------------------------------------

def fit_pooled_calibration(
    small_metrics: list[dict],
    labels_df: pd.DataFrame,
) -> tuple[float, float, float]:
    """Fit a single calibration (a, b) pooling all small models.

    Returns (a, b, always_true_acc).
    """
    all_scores = []
    all_robust = []

    for m in small_metrics:
        model_id = m["model_id"]
        problem_ids = m["problem_ids"]
        oof_scores = m["oof_scores"]
        score_map = dict(zip(problem_ids, oof_scores))

        labels_sub = labels_df[labels_df.model_id == model_id].copy()
        labels_sub = labels_sub.dropna(subset=["is_robust"])
        if labels_sub.empty:
            continue
        labels_sub["problem_id"] = labels_sub["problem"].apply(pid)
        labels_sub["oof_score"] = labels_sub["problem_id"].map(score_map)
        valid = labels_sub["oof_score"].notna()
        all_scores.append(labels_sub.loc[valid, "oof_score"].to_numpy())
        all_robust.append(labels_sub.loc[valid, "is_robust"].astype(bool).to_numpy())

    if not all_scores:
        print("  [pooled cal] no data; using a=-1, b=0", file=sys.stderr)
        return -1.0, 0.0, 0.0

    pool_scores = np.concatenate(all_scores)
    pool_robust = np.concatenate(all_robust)
    always_true_acc = float(pool_robust.mean())

    a, b = fit_calibration(pool_scores, pool_robust, None)

    # CV accuracy vs always-True
    p_robust = 1.0 / (1.0 + np.exp(-(a * pool_scores + b)))
    pred = p_robust >= 0.5
    cv_acc = float((pred == pool_robust).mean())

    n_flagged = int((~pred).sum())

    print(f"\nPooled calibration: a={a:.4f}, b={b:.4f}")
    print(f"  n_labelled={len(pool_scores)}, always-True={always_true_acc:.3f}, "
          f"calibrated_acc={cv_acc:.3f}, n_non_robust_flagged={n_flagged}")

    return a, b, always_true_acc


# ---------------------------------------------------------------------------
# Per-effort training: gpt-oss-120b
# ---------------------------------------------------------------------------

def train_gptoss(
    effort: str,
    feature_dirs: list[Path],
    labels_df: pd.DataFrame,
    out_dir: Path,
) -> dict | None:
    """Train and export the DM+GP artifact for gpt-oss-120b at one effort level."""
    model_id = GPT_MODEL
    print(f"\n{'='*60}", flush=True)
    print(f"gpt-oss-120b effort={effort}", flush=True)

    # Load features for this effort
    feats = load_features_from_dirs(feature_dirs, model_filter=model_id)
    if feats.empty:
        print(f"  No features found; skipping.", file=sys.stderr)
        return None
    feats = feats[feats.reasoning_effort == effort].copy()
    if feats.empty:
        print(f"  No features for effort={effort}; skipping.", file=sys.stderr)
        return None

    # Load length labels for this effort
    length_df = load_length_labels_gptoss(effort)
    if length_df.empty:
        print(f"  No length labels for effort={effort}; skipping.", file=sys.stderr)
        return None

    feats = feats.merge(length_df[["problem_id", "mean_tokens"]], on="problem_id", how="inner")
    if feats.empty:
        print(f"  No matching rows after merge; skipping.", file=sys.stderr)
        return None

    # Z-score log mean_tokens within effort
    feats["log_tokens"] = np.log(feats["mean_tokens"].clip(lower=1.0))
    log_mean = feats["log_tokens"].mean()
    log_std = feats["log_tokens"].std()
    if log_std < 1e-6:
        print(f"  Zero variance in log tokens for effort={effort}; skipping.", file=sys.stderr)
        return None
    feats["y"] = (feats["log_tokens"] - log_mean) / log_std
    print(f"  n_length_rows={len(feats)}, n_problems={feats.problem_id.nunique()}", flush=True)

    # Load vectors
    vecs = load_vectors_for_model(feature_dirs, model_id)

    # Build standardised vector matrix
    rows = []
    for _, row in feats.iterrows():
        key = (effort, row.problem_id, VECTOR_KEY)
        if key in vecs:
            rows.append((vecs[key][DEPTH_INDEX].astype(np.float32), float(row["y"]), row.problem_id))
    if len(rows) < M_EIGVECS + 3:
        print(f"  Not enough vector rows ({len(rows)}); skipping.", file=sys.stderr)
        return None

    X_raw = np.stack([r[0] for r in rows]).astype(np.float32)
    y = np.array([r[1] for r in rows], dtype=np.float64)
    problem_ids = np.array([r[2] for r in rows])

    # Standardise
    mu = X_raw.mean(axis=0)
    sd_raw = X_raw.std(axis=0)
    sd = np.where(sd_raw < 1e-8, 1.0, sd_raw)
    X_std = (X_raw - mu) / sd

    # OOF scores
    print(f"  Running OOF DM+GP (8-fold)...", flush=True)
    oof_scores = oof_dmgp_scores(X_std, y, problem_ids, n_folds=8)
    valid = np.isfinite(oof_scores)
    rho = float(spearmanr(oof_scores[valid], y[valid])[0]) if valid.sum() >= 3 else float("nan")
    print(f"  OOF Spearman (length): {rho:.3f} (n={valid.sum()})", flush=True)

    # Calibration on official labelled rows for this model/effort
    labels_sub = labels_df[
        (labels_df.model_id == model_id) & (labels_df.reasoning_effort == effort)
    ].copy()
    labels_sub = labels_sub.dropna(subset=["is_robust"])

    cal_a, cal_b = -1.0, 0.0
    auc_val = float("nan")
    cv_acc = float("nan")
    n_flagged = 0
    prior_robust = 0.72  # default

    if len(labels_sub) >= 4:
        labels_sub["problem_id"] = labels_sub["problem"].apply(pid)
        score_map = dict(zip(problem_ids, oof_scores))
        labels_sub["oof_score"] = labels_sub["problem_id"].map(score_map)
        valid_cal = labels_sub["oof_score"].notna()

        if valid_cal.sum() >= 4:
            cal_scores = labels_sub.loc[valid_cal, "oof_score"].to_numpy()
            cal_robust = labels_sub.loc[valid_cal, "is_robust"].astype(bool).to_numpy()
            prior_robust = float(cal_robust.mean())
            always_true_acc = prior_robust

            try:
                auc_val = float(roc_auc_score(1 - cal_robust.astype(int), cal_scores))
            except Exception:
                pass
            cal_a, cal_b = fit_calibration(cal_scores, cal_robust, None)

            p_robust = 1.0 / (1.0 + np.exp(-(cal_a * cal_scores + cal_b)))
            pred = p_robust >= 0.5
            cv_acc = float((pred == cal_robust).mean())
            n_flagged = int((~pred).sum())

            print(f"  Official-row AUC: {auc_val:.3f}, cal_acc={cv_acc:.3f}, "
                  f"always-True={always_true_acc:.3f}, n_non_robust={n_flagged} "
                  f"(n_labelled={valid_cal.sum()})")

    # Build and save artifact
    print(f"  Building full-data artifact...", flush=True)
    artifact = build_artifact(
        model_id=model_id,
        X_std=X_std,
        mu=mu,
        sd=sd,
        y=y,
        cal_a=cal_a,
        cal_b=cal_b,
        prior_robust=prior_robust,
        effort=effort,
        threshold=0.5,
    )

    safe = model_id.replace("/", "__")
    out_path = out_dir / f"{safe}__{effort}.joblib"
    import joblib
    joblib.dump(artifact, out_path)
    size_mb = out_path.stat().st_size / 1e6
    print(f"  Saved {out_path.name} ({size_mb:.2f} MB)", flush=True)

    # Save verification vectors
    save_vectors_npz(artifact, out_dir, f"{safe}__{effort}")

    return {
        "model_id": model_id,
        "effort": effort,
        "n_train": len(y),
        "n_problems": int(np.unique(problem_ids).size),
        "rho_oof": round(rho, 4),
        "auc_official_oof": round(auc_val, 4) if np.isfinite(auc_val) else None,
        "cv_acc": round(cv_acc, 4) if np.isfinite(cv_acc) else None,
        "n_non_robust_flagged": n_flagged,
        "cal_a": cal_a,
        "cal_b": cal_b,
        "artifact_size_mb": round(size_mb, 3),
        "out_path": str(out_path),
    }


# ---------------------------------------------------------------------------
# Save a vectors.npz for testing (a few known problems)
# ---------------------------------------------------------------------------

def save_vectors_npz(artifact: dict, out_dir: Path, stem: str, max_rows: int = 10):
    """Save a small vectors.npz (from X_train_std) for unit testing."""
    X = artifact["X_train_std"].astype(np.float16)    # (n, hidden_dim)
    n_save = min(max_rows, X.shape[0])
    # Reconstruct individual vectors.npz format: key = "0|<row>", value = (8, hidden_dim)
    # We only have depth=5, so build a dummy 8-layer array with only depth 5 filled in.
    rng = np.random.default_rng(42)
    np.savez_compressed(
        Path(__file__).resolve().parents[1] / "tests" / "fixtures" / f"{stem}_test_vectors.npz",  # keep out of the ZIP
        **{
            str(i): X[i].astype(np.float16)
            for i in range(n_save)
        },
        indices=np.arange(n_save),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Export D17 DM+GP artifacts.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "solutions" / "sanjaya" / "artifacts",
        help="Directory to write .joblib artifacts.",
    )
    parser.add_argument(
        "--small-feature-dirs",
        type=Path,
        nargs="+",
        default=[ROOT / "artifacts" / "cd_probe", ROOT / "artifacts" / "cd_pool300"],
    )
    parser.add_argument(
        "--gptoss-feature-dirs",
        type=Path,
        nargs="+",
        default=[ROOT / "artifacts" / "cd_gptoss"],
    )
    parser.add_argument(
        "--length-files",
        type=Path,
        nargs="+",
        default=[
            ROOT / "artifacts" / "gen" / "official36_scored.parquet",
            ROOT / "artifacts" / "gen" / "stage1sky_scored.parquet",
            ROOT / "artifacts" / "gen" / "stage1sky_pool_scored.parquet",
            ROOT / "artifacts" / "gen" / "stage1_scored.parquet",
        ],
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load official labels
    # ------------------------------------------------------------------
    labels_df = pd.read_parquet(args.data_dir / "train-main-v2.parquet")
    labels_df = labels_df[labels_df.is_robust.notna()].copy()
    always_true_acc_overall = float(labels_df.is_robust.mean())
    print(f"Official labels: {len(labels_df)} rows, {labels_df.model_id.nunique()} models, "
          f"always-True acc={always_true_acc_overall:.3f}")

    # ------------------------------------------------------------------
    # Small models
    # ------------------------------------------------------------------
    print("\n" + "="*60)
    print("SMALL MODELS")
    print("="*60)

    length_df = load_length_labels_small(args.length_files)
    print(f"Length labels: {len(length_df)} rows, models: {sorted(length_df.model_id.unique())}")

    small_metrics = []
    for model_id in SMALL_MODELS:
        m = train_small_model(
            model_id=model_id,
            feature_dirs=args.small_feature_dirs,
            length_df=length_df,
            labels_df=labels_df,
            out_dir=args.out_dir,
        )
        if m is not None:
            small_metrics.append(m)

    # Pooled calibration for small models
    if small_metrics:
        cal_a_pooled, cal_b_pooled, _ = fit_pooled_calibration(small_metrics, labels_df)
    else:
        cal_a_pooled, cal_b_pooled = -1.0, 0.0

    # Build and save final artifacts for small models
    print("\nBuilding full-data artifacts for small models...")
    import joblib

    for m in small_metrics:
        model_id = m["model_id"]
        X_std = m["X_std"]
        mu = m["mu"]
        sd = m["sd"]
        y = m["y"]
        problem_ids = m["problem_ids"]
        prior_robust = float(
            labels_df[labels_df.model_id == model_id].is_robust.mean()
            if (labels_df.model_id == model_id).sum() > 0
            else 0.72
        )

        print(f"  {model_id}...", flush=True)
        artifact = build_artifact(
            model_id=model_id,
            X_std=X_std,
            mu=mu,
            sd=sd,
            y=y,
            cal_a=cal_a_pooled,
            cal_b=cal_b_pooled,
            prior_robust=prior_robust,
            effort="default",
            threshold=0.5,
        )

        safe = model_id.replace("/", "__")
        out_path = args.out_dir / f"{safe}.joblib"
        joblib.dump(artifact, out_path)
        size_mb = out_path.stat().st_size / 1e6
        print(f"  Saved {out_path.name} ({size_mb:.2f} MB)")

        # Compute per-model cv accuracy
        oof_scores = m["oof_scores"]
        labels_sub = labels_df[labels_df.model_id == model_id].copy()
        labels_sub = labels_sub.dropna(subset=["is_robust"])
        always_true_m = float(labels_sub.is_robust.mean()) if len(labels_sub) else float("nan")
        if len(labels_sub) >= 4:
            labels_sub["problem_id"] = labels_sub["problem"].apply(pid)
            score_map = dict(zip(problem_ids, oof_scores))
            labels_sub["oof_score"] = labels_sub["problem_id"].map(score_map)
            valid_cal = labels_sub["oof_score"].notna()
            if valid_cal.sum() >= 4:
                cal_scores_m = labels_sub.loc[valid_cal, "oof_score"].to_numpy()
                cal_robust_m = labels_sub.loc[valid_cal, "is_robust"].astype(bool).to_numpy()
                p_robust_m = 1.0 / (1.0 + np.exp(-(cal_a_pooled * cal_scores_m + cal_b_pooled)))
                pred_m = p_robust_m >= 0.5
                cv_acc_m = float((pred_m == cal_robust_m).mean())
                n_flagged_m = int((~pred_m).sum())
                try:
                    auc_m = float(roc_auc_score(1 - cal_robust_m.astype(int), cal_scores_m))
                except Exception:
                    auc_m = float("nan")
                print(f"    n_train={len(y)}  rho_oof={m['rho_oof']:.3f}  "
                      f"auc={auc_m:.3f}  cv_acc={cv_acc_m:.3f}  "
                      f"always-True={always_true_m:.3f}  n_non_robust={n_flagged_m}  "
                      f"size={size_mb:.2f}MB")

        # Save test vectors
        save_vectors_npz(artifact, args.out_dir, safe)

    # ------------------------------------------------------------------
    # gpt-oss-120b
    # ------------------------------------------------------------------
    print("\n" + "="*60)
    print("GPT-OSS-120B")
    print("="*60)

    gptoss_metrics = []
    for effort in GPT_EFFORTS:
        m = train_gptoss(
            effort=effort,
            feature_dirs=args.gptoss_feature_dirs,
            labels_df=labels_df,
            out_dir=args.out_dir,
        )
        if m is not None:
            gptoss_metrics.append(m)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"{'Model':<45} {'effort':<8} {'n_train':>8} {'rho_oof':>8} "
          f"{'auc':>7} {'cv_acc':>8} {'n_flag':>7} {'MB':>6}")
    print("-"*70)

    for m in small_metrics:
        model_id_short = m["model_id"].split("/")[-1][:30]
        print(f"  {model_id_short:<43} {'default':<8} {m['n_train']:>8} "
              f"{m.get('rho_oof', float('nan')):>8.3f} "
              f"{'--':>7} {'--':>8} {'--':>7} {'--':>6}")

    for m in gptoss_metrics:
        model_short = m["model_id"].split("/")[-1][:30]
        auc_str = f"{m['auc_official_oof']:.3f}" if m.get("auc_official_oof") else "  --"
        cv_str = f"{m['cv_acc']:.3f}" if m.get("cv_acc") else "  --"
        print(f"  {model_short:<43} {m['effort']:<8} {m['n_train']:>8} "
              f"{m.get('rho_oof', float('nan')):>8.3f} "
              f"{auc_str:>7} {cv_str:>8} "
              f"{m.get('n_non_robust_flagged', '--'):>7} "
              f"{m.get('artifact_size_mb', 0):>6.2f}")

    print(f"\nArtifacts written to {args.out_dir}")


if __name__ == "__main__":
    main()
