# Sanjaya pipeline (pseudocode)

Notation: model `m` (for gpt-oss-120b, one block per reasoning effort `e` in {low, medium, high});
problem `x`; `h_m(x) ∈ R^d` the hidden state of the final prompt token at entry
`round(0.75·L)` of `output.hidden_states` (index 0 = embeddings; `layer=5` of the 8 saved depths
`LAYER_FRACTIONS = (0.125, …, 1.0)` in `features.py`). Problem id = `sha1(problem)[:16]`.

## 1. Offline targets (reasoning load)

```
for each model m (and effort e):
    for each training problem x (36 official + pool problems):
        draw K samples with a 32k-token budget                 # vLLM: K = 2–4, T = 0.6, top-p 0.95
        T_m(x) = mean output tokens over samples               # capped samples count at the cap
    y_m(x) = log T_m(x)
    z_m(x) = (y_m(x) − mean_x y_m) / std_x y_m                # standardised within (m, e)
```

## 2. Features (one forward pass, no generation)

```
prompt = chat_template([{"role": "user", "content": x}], add_generation_prompt=True,
                       reasoning_effort=e if gpt-oss)
h_m(x) = hidden_states[round(0.75 L)][final prompt token]      # features.read_state(); bf16
```

## 3. Ridge estimator with problem-grouped out-of-fold prediction (`cd_probe/export_ridge.py::fit_block`)

```
X = [h_m(x)]_x  (n × d),   y = [z_m(x)]_x
folds = make_folds_by_problem(problem_ids, n_splits=8, seed=0)   # grouped by problem
A = {1, 10, 100, 1000} · d                                       # alpha grid

for k in 1..8:                                                   # out-of-fold scores
    tr, te = folds != k, folds == k
    μ, σ = mean(X[tr]), std(X[tr]) + 1e-6                        # standardisation (train fold only)
    α_k  = argmin_{α∈A} LOO-MSE(ridge_α; (X[tr]−μ)/σ, y[tr])      # RidgeCV: efficient leave-one-out
    ẑ_oof[te] = ridge_{α_k}.predict((X[te]−μ)/σ)

μ, σ = mean(X), std(X) + 1e-6                                     # final fit on all rows
α*    = argmin_{α∈A} LOO-MSE(ridge_α; (X−μ)/σ, y)
(w, w0) = ridge_{α*}.fit((X−μ)/σ, y)
store μ, σ, w, w0, α*  in the artifact
```

## 4. Logistic calibration on out-of-fold scores

```
for group G in {small = 4 small models (pooled), gptoss = 3 efforts (pooled)}:
    S = [ẑ_oof_m(x) for (m, x) in G with an official label],  Y = is_robust(m, x)
    (a, b) = LogisticRegression(C=1.0).fit(S, Y)                 # P(robust | ẑ) = σ(a ẑ + b)
    π = mean(Y)                                                  # training robust share
    report: AUC(non-robust | ẑ_oof); accuracy with (a, b) refit inside GroupKFold(6) by problem
```

## 5. Prior correction (balanced variant, `--target-prior π'`)

```
b' = b − logit(π) + logit(π')          # logit(p) = log(p / (1 − p))
```

`v1` artifacts: `b` (training prior, π = 0.721 small / 0.757 gpt-oss).
`v2` artifacts: `b'` with π' = 0.5.

## 6. Test time (`solutions/sanjaya/solution.py`, `probe_artifact.predict_ridge_hidden`)

```
are_robust(model_id, reasoning_effort, problems):
    art = load artifacts/<model_id with "/"→"__">[__<effort>].joblib   # gpt-oss "default" → medium
    if no artifact: return [prior ≥ 0.5] * len(problems)
    load model (local_files_only=True, bf16; gpt-oss in native MXFP4 on the evaluation stack)
    for x in problems:
        h  = read_state(model, tok, x, effort)["read_last"][art.layer]
        ẑ  = ((h − μ) / max(σ, 1e-6)) · w + w0
        P  = σ(a ẑ + b)
        robust = P ≥ 0.5                 # equivalently: non-robust iff ẑ > −b/a (a < 0)
    fallbacks: model-load failure / per-problem error / elapsed > 3000 s → prior
```

## D17 (pre-registered alternative, not shipped)

Diffusion maps on standardised `read_last` depth-5 states (bandwidth 2 × median pairwise
distance, m = 5 coordinates, Nyström extension for new points) followed by GP regression with a
Matérn-3/2 kernel (`cd_probe/export_dmgp.py`, `cd_probe/train_dmgp.py`). Compared against the
ridge and eight other estimators in `cd_probe/exp17_regressors.py`.
