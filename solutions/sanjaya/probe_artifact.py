"""Artifact format definition and inference helpers for Sanjaya (submission package).

Artifact dict schema — PCA/linear kind
---------------------------------------
model_id        str            HF model id this artifact was trained for.
scalar_columns  list[str]      Ordered scalar feature names from problem_features().
scalar_mean     np.ndarray     shape (len(scalar_columns),) float32 — z-score centre.
scalar_std      np.ndarray     shape (len(scalar_columns),) float32 — z-score scale.
vector_key      str            Which vector to use: "read_last", "read_mean", or "ans_last".
layer           int            Index into axis 0 of the vector array (index into depths list).
vector_mean     np.ndarray     shape (hidden_dim,) float32 — subtracted before PCA projection.
pca_components  np.ndarray     shape (k, hidden_dim) float32 — k principal components (unit rows).
pca_scale       np.ndarray     shape (k,) float32 — std of PCA scores (clip >= 1e-6).
clf             sklearn obj    Fitted estimator with predict_proba; trained on (pca | scalar) features.
threshold       float          Decision threshold on predict_proba[:,1]; True iff prob >= threshold.
prior_robust    float          Fraction of training set labelled robust; used as fallback prior.

Feature vector layout (PCA/linear)
------------------------------------
[pca_feat (k dims)] ++ [z-scored scalars (len(scalar_columns) dims)]

All values are float32.

Artifact dict schema — dmgp kind
----------------------------------
kind            str            "dmgp"
model_id        str            HF model id.
vector_key      str            "read_last", "read_mean", or "ans_last".
layer           int            Depth index (0-indexed into 8 LAYER_FRACTIONS depths).
mu              np.ndarray     shape (hidden_dim,) float32 — per-model mean for standardisation.
sd              np.ndarray     shape (hidden_dim,) float32 — per-model std (clamped >= 1e-8).
X_train_std     np.ndarray     shape (n_train, hidden_dim) float16 — standardised training vectors.
q               np.ndarray     shape (n_train,) float64 — Gaussian kernel row sums (alpha=1 norm).
eps             float          sigma^2: squared bandwidth = (2 * median_pairwise_dist)^2.
psi             np.ndarray     shape (n_train, m) float32 — normalised eigenvectors of DM.
eigvals         np.ndarray     shape (m,) float32 — non-trivial eigenvalues.
gp_X_train      np.ndarray     shape (n_train, m) float32 — DM coords of training points.
gp_alpha        np.ndarray     shape (n_train,) float64 — K^{-1} y (GP dual coefficients).
gp_K_inv        np.ndarray     shape (n_train, n_train) float64 — inverse kernel matrix.
gp_constant     float          ConstantKernel constant_value after fitting.
gp_length_scale float          Matern length_scale after fitting.
gp_noise        float          WhiteKernel noise_level after fitting.
y_mean          float          GP target mean (from normalize_y=True).
y_std           float          GP target std (from normalize_y=True).
cal_a           float          Logistic calibration slope: P(robust)=sigmoid(a*score+b).
cal_b           float          Logistic calibration intercept.
threshold       float          Decision threshold on P(robust); True iff P >= threshold.
prior_robust    float          Fraction of training set labelled robust; fallback prior.
"""
from __future__ import annotations

from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# PCA/linear artifact helpers (existing)
# ---------------------------------------------------------------------------

class LengthScoreClassifier:
    """Predicted-reasoning-effort classifier (pickled inside artifacts).

    A linear model maps the feature vector to the model's predicted
    (within-model z-scored, log) reasoning length; a 1-D logistic calibration
    turns that score into P(robust) = sigmoid(a * score + b), with a < 0 when
    longer predicted reasoning means less robust.
    """

    def __init__(self, coef: np.ndarray, intercept: float, a: float, b: float) -> None:
        self.coef = np.asarray(coef, dtype=np.float32)
        self.intercept = float(intercept)
        self.a = float(a)
        self.b = float(b)

    def score(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float32) @ self.coef + self.intercept

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-(self.a * self.score(x) + self.b)))
        return np.stack([1.0 - p, p], axis=1)


def build_features(
    artifact: dict[str, Any],
    scalars: dict[str, float],
    vectors: dict[str, np.ndarray],
) -> np.ndarray:
    """Build a 1-D float32 feature array from an artifact and problem_features outputs.

    Steps
    -----
    1. Extract vectors[artifact["vector_key"]][artifact["layer"]] → hidden-state vec.
    2. Centre by subtracting artifact["vector_mean"].
    3. Project onto PCA components; scale by 1 / artifact["pca_scale"].
    4. Collect scalars in artifact["scalar_columns"] order; z-score with stored
       mean/std; replace non-finite values with 0.
    5. Concatenate PCA features and scaled scalar features.

    Returns
    -------
    np.ndarray of shape (k + len(scalar_columns),), dtype float32.
    """
    # --- hidden-state (PCA) part ---
    vec_arr = vectors[artifact["vector_key"]]          # (n_layers, hidden_dim) float16
    vec = vec_arr[artifact["layer"]].astype(np.float32)  # (hidden_dim,)
    centered = vec - artifact["vector_mean"]
    pca_feat = artifact["pca_components"] @ centered   # (k,)
    pca_feat = pca_feat / np.maximum(artifact["pca_scale"], 1e-6)

    # --- scalar part ---
    raw = np.array(
        [scalars.get(col, float("nan")) for col in artifact["scalar_columns"]],
        dtype=np.float32,
    )
    z = (raw - artifact["scalar_mean"]) / np.maximum(artifact["scalar_std"], 1e-6)
    z = np.where(np.isfinite(z), z, 0.0).astype(np.float32)

    return np.concatenate([pca_feat, z])


def _predict_linear(
    artifact: dict[str, Any],
    scalars: dict[str, float],
    vectors: dict[str, np.ndarray],
) -> bool:
    """Predict robustness using PCA/linear artifact."""
    feat = build_features(artifact, scalars, vectors)
    prob = float(artifact["clf"].predict_proba(feat.reshape(1, -1))[0, 1])
    return bool(prob >= artifact["threshold"])


# ---------------------------------------------------------------------------
# DMGP artifact helpers (numpy-only, no sklearn at inference)
# ---------------------------------------------------------------------------

def _matern15_kernel(X1: np.ndarray, X2: np.ndarray, length_scale: float) -> np.ndarray:
    """Matérn ν=1.5 kernel matrix K[i,j] = (1 + sqrt(3)*r/l)*exp(-sqrt(3)*r/l).

    Parameters
    ----------
    X1 : (n1, d) array
    X2 : (n2, d) array
    length_scale : float

    Returns
    -------
    (n1, n2) float64 array
    """
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)
    diff = X1[:, None, :] - X2[None, :, :]    # (n1, n2, d)
    r = np.sqrt(np.maximum(np.sum(diff ** 2, axis=-1), 0.0))  # (n1, n2)
    z = np.sqrt(3.0) * r / max(length_scale, 1e-10)
    return (1.0 + z) * np.exp(-z)


def predict_dmgp(
    artifact: dict[str, Any],
    vectors: dict[str, np.ndarray],
) -> tuple[float, float, float]:
    """Predict using the DMGP artifact (numpy-only, no sklearn dependency).

    Pipeline
    --------
    1. Extract read_last hidden state at the stored layer index.
    2. Standardise: (vec - mu) / sd.
    3. Nyström extension of the diffusion map to get DM coordinates.
    4. GP predictive mean (and std) from stored numpy parameters.
    5. Logistic calibration: P(robust) = sigmoid(cal_a * score + cal_b).

    Parameters
    ----------
    artifact : dict
        Must have kind == "dmgp".
    vectors : dict
        As returned by problem_features(); values are (8, hidden_dim) float16 arrays.

    Returns
    -------
    (score, p_robust, gp_std)
        score     — GP predicted z(log reasoning length) (float).
        p_robust  — calibrated P(robust) = sigmoid(cal_a*score + cal_b) (float).
        gp_std    — GP posterior std in target units (float).
    """
    # --- 1. Extract vector ---
    vec_arr = vectors[artifact["vector_key"]]          # (n_layers, hidden_dim)
    vec = vec_arr[artifact["layer"]].astype(np.float64)  # (hidden_dim,)

    # --- 2. Standardise ---
    mu = artifact["mu"].astype(np.float64)             # (hidden_dim,)
    sd = artifact["sd"].astype(np.float64)             # (hidden_dim,)
    x_std = (vec - mu) / np.maximum(sd, 1e-8)          # (hidden_dim,)

    # --- 3. Nyström extension ---
    X_train_std = artifact["X_train_std"].astype(np.float64)   # (n, hidden_dim)
    q_train = artifact["q"].astype(np.float64)                  # (n,)
    eps = float(artifact["eps"])                                 # sigma^2
    psi = artifact["psi"].astype(np.float64)                    # (n, m)
    eigvals = artifact["eigvals"].astype(np.float64)            # (m,)

    # Gaussian kernel between new point and training points
    diff = x_std[None, :] - X_train_std                         # (n, hidden_dim)
    sq_dist = np.sum(diff ** 2, axis=-1)                        # (n,)
    K_new = np.exp(-sq_dist / (2.0 * max(eps, 1e-30)))          # (n,)

    # alpha=1 normalisation
    q_new = float(np.sum(K_new))
    K_new_alpha = K_new / np.maximum(q_new * q_train, 1e-30)   # (n,)

    # Row-normalise to get transition probabilities
    d_new = float(np.sum(K_new_alpha))
    P_new = K_new_alpha / max(d_new, 1e-30)                     # (n,)

    # DM coordinates for the new point (Nyström; shape: (m,))
    x_dm = P_new @ psi                                           # (m,)

    # --- 4. GP prediction ---
    gp_X_train = artifact["gp_X_train"].astype(np.float64)      # (n, m)
    gp_alpha = artifact["gp_alpha"].astype(np.float64)           # (n,)
    gp_K_inv = artifact["gp_K_inv"].astype(np.float64)           # (n, n)
    constant = float(artifact["gp_constant"])
    length_scale = float(artifact["gp_length_scale"])
    noise = float(artifact["gp_noise"])
    y_mean = float(artifact["y_mean"])
    y_std_val = float(artifact["y_std"])

    # Kernel vector between new point and training points (cross-covariance, no WhiteKernel)
    K_trans = constant * _matern15_kernel(
        x_dm.reshape(1, -1), gp_X_train, length_scale
    )[0]                                                         # (n,)

    # GP mean (normalised space)
    y_pred_norm = float(K_trans @ gp_alpha)
    score = y_pred_norm * y_std_val + y_mean

    # GP variance: Var(f*) = k(x*,x*) - k(x*,X) K^{-1} k(X,x*)
    # k(x*,x*) includes WhiteKernel contribution (constant*1 + noise)
    K_ss = constant + noise
    y_var = K_ss - float(K_trans @ gp_K_inv @ K_trans)
    gp_std = float(np.sqrt(max(y_var, 0.0))) * y_std_val

    # --- 5. Calibration ---
    cal_a = float(artifact["cal_a"])
    cal_b = float(artifact["cal_b"])
    p_robust = float(1.0 / (1.0 + np.exp(-(cal_a * score + cal_b))))

    return score, p_robust, gp_std


# ---------------------------------------------------------------------------
# ridge_hidden kind (final v4 length model, decision D19)
# ---------------------------------------------------------------------------
#
# kind        "ridge_hidden"
# vector_key  e.g. "read_last";  layer: index into the saved depths (5)
# mu, sd      standardisation of the hidden state (float32, hidden_dim)
# coef, intercept   ridge regression -> predicted z(log reasoning length)
# cal_a, cal_b      P(robust) = sigmoid(cal_a * score + cal_b)
# threshold         predict robust iff P(robust) >= threshold
# prior_robust      fallback prior


def predict_ridge_hidden(artifact: dict[str, Any], vectors: dict[str, np.ndarray]) -> tuple[float, float]:
    """Return (predicted effort score, P(robust)) for one problem."""
    vec = vectors[artifact["vector_key"]][artifact["layer"]].astype(np.float32)
    z = (vec - artifact["mu"]) / np.maximum(artifact["sd"], 1e-6)
    score = float(z @ artifact["coef"] + artifact["intercept"])
    p_robust = 1.0 / (1.0 + np.exp(-(artifact["cal_a"] * score + artifact["cal_b"])))
    return score, float(p_robust)


# ---------------------------------------------------------------------------
# Unified prediction dispatcher
# ---------------------------------------------------------------------------

def predict(
    artifact: dict[str, Any],
    scalars: dict[str, float],
    vectors: dict[str, np.ndarray],
) -> bool:
    """Return a robustness prediction (True = robust) for one problem.

    Dispatches on artifact["kind"]:
      - "ridge_hidden" → predict_ridge_hidden (final v4 model)
      - "dmgp"         → predict_dmgp (numpy-only diffusion maps + GP)
      - anything else  → PCA/linear path (existing behaviour)
    """
    kind = artifact.get("kind", "linear")

    if kind == "ridge_hidden":
        _score, p_robust = predict_ridge_hidden(artifact, vectors)
        return bool(p_robust >= artifact["threshold"])

    if kind == "dmgp":
        _score, p_robust, _gp_std = predict_dmgp(artifact, vectors)
        return bool(p_robust >= artifact["threshold"])

    # --- PCA/linear path (original behaviour) ---
    return _predict_linear(artifact, scalars, vectors)
