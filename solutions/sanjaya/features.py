"""Forward-pass-only C+D features (shared by offline extraction and solution.py).

For one problem we build the rule-based variants (see ``perturb``) and run two
prompts per variant through the judged model, with no generation:

* ``read``: the chat-formatted problem, ending at the assistant turn;
* ``ans``:  the same prompt with the reasoning block closed and the reply forced
  to ``The final answer is $\\boxed{`` — the next-token distribution is the
  model's immediate ("gut") answer.

C features: last-token / mean-pooled hidden states of the original problem at a
few depths. D features: how far each variant moves those hidden states and the
gut-answer distribution relative to the original. A third, template-free pass
per variant computes the 14 official uncertainty metrics teacher-forced on the
problem text (``text_*``), plus how much each variant shifts them.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from perturb import VARIANTS, make_variants

LAYER_FRACTIONS = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
ANSWER_PREFIX = "The final answer is $\\boxed{"
TOPK = 5


def layer_indices(model: Any) -> list[int]:
    """Indices into ``output.hidden_states`` (0 = embeddings)."""
    n = int(model.config.get_text_config().num_hidden_layers)
    return sorted({max(1, round(f * n)) for f in LAYER_FRACTIONS})


def format_prompt(tokenizer: Any, problem: str, reasoning_effort: str = "default") -> str:
    kwargs: dict[str, Any] = {}
    if reasoning_effort in {"low", "medium", "high"}:
        kwargs["reasoning_effort"] = reasoning_effort  # gpt-oss harmony template
    try:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": problem}],
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
        if isinstance(text, str):
            return text
    except Exception:
        pass
    return problem


def answer_prompt(tokenizer: Any, prompt: str) -> str:
    """Close any reasoning block and force the start of a boxed answer."""
    tail = prompt[-200:]
    if tail.rstrip().endswith("<|start|>assistant"):  # gpt-oss harmony
        return prompt + "<|channel|>final<|message|>" + ANSWER_PREFIX
    if "<think>" in tail and "</think>" not in tail.split("<think>")[-1]:
        return prompt + "\n\n</think>\n\n" + ANSWER_PREFIX
    if "<think>" in tokenizer.get_vocab():
        return prompt + "<think>\n\n</think>\n\n" + ANSWER_PREFIX
    return prompt + ANSWER_PREFIX


def _forward(model: Any, tokenizer: Any, texts: list[str], layers: list[int], max_tokens: int):
    import torch

    enc = tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True,
        max_length=max_tokens, add_special_tokens=False,
    )
    device = model.get_input_embeddings().weight.device
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.inference_mode():
        try:
            out = model(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        except TypeError:
            out = model(**enc, output_hidden_states=True, use_cache=False)
    mask = enc["attention_mask"].unsqueeze(-1).float()
    last = torch.stack([out.hidden_states[i][:, -1, :].float() for i in layers], 1)
    mean = torch.stack(
        [(out.hidden_states[i].float() * mask).sum(1) / mask.sum(1) for i in layers], 1
    )
    logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
    lengths = enc["attention_mask"].sum(1)
    return last, mean, logp, lengths


def read_state(
    model: Any,
    tokenizer: Any,
    problem: str,
    reasoning_effort: str = "default",
    max_tokens: int = 2048,
) -> dict[str, np.ndarray]:
    """Final-prompt-token hidden states of the unperturbed problem: one forward pass.

    Returns the same ``read_last`` array as problem_features() (all depths, float16)
    without building perturbation variants or computing any scalar features.
    """
    last, _, _, _ = _forward(
        model, tokenizer, [format_prompt(tokenizer, problem, reasoning_effort)],
        layer_indices(model), max_tokens,
    )
    return {"read_last": last[0].cpu().numpy().astype(np.float16)}


def token_uncertainty(model: Any, tokenizer: Any, text: str, max_tokens: int) -> dict[str, float]:
    """The 14 official uncertainty-profiling metrics, teacher-forced on ``text``.

    The official baseline computes them over a *generated* trace; here the
    "selected" tokens are the problem's own tokens, so one forward pass gives
    how surprised the model is while reading the problem (a Min-K%-style
    familiarity / memorisation signal).
    """
    import torch

    ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens).input_ids
    device = model.get_input_embeddings().weight.device
    with torch.inference_mode():
        logits = model(input_ids=ids.to(device), use_cache=False).logits[0, :-1].float()
    target = ids[0, 1:].to(logits.device)
    logp_all = torch.log_softmax(logits, dim=-1)
    logp = logp_all.gather(1, target[:, None])[:, 0]
    probs_all = logp_all.exp()
    entropy = -(probs_all * logp_all).sum(-1)
    top2 = probs_all.topk(2, dim=-1).values
    p = logp.exp()
    n = len(logp)
    k = max(1, int(math.ceil(0.20 * n)))
    mean_logp = float(logp.mean())
    return {
        "mean_logprob": mean_logp,
        "mean_prob": float(p.mean()),
        "mean_nll": -mean_logp,
        "ppl": float(math.exp(min(-mean_logp, 50.0))),
        "min_logprob": float(logp.min()),
        "max_logprob": float(logp.max()),
        "std_logprob": float(logp.std()) if n > 1 else 0.0,
        "min_k_logprob": float(logp.sort().values[:k].mean()),
        "mean_entropy": float(entropy.mean()),
        "mean_top1_prob": float(top2[:, 0].mean()),
        "mean_top2_margin": float((top2[:, 0] - top2[:, 1]).mean()),
        "frac_selected_is_top1": float((logits.argmax(-1) == target).float().mean()),
        "frac_high_conf_tokens": float((p >= 0.90).float().mean()),
        "frac_low_conf_tokens": float((p <= 0.10).float().mean()),
    }


def _cos_dist(a: Any, b: Any) -> np.ndarray:
    import torch

    return (1 - torch.nn.functional.cosine_similarity(a, b, dim=-1)).cpu().numpy()


def _rel_l2(a: Any, b: Any) -> np.ndarray:
    return ((a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)).cpu().numpy()


def _entropy(logp: Any) -> float:
    return float(-(logp.exp() * logp).sum())


def _kl(p_log: Any, q_log: Any) -> float:
    return float((p_log.exp() * (p_log - q_log)).sum())


def _js(p_log: Any, q_log: Any) -> float:
    import torch

    m_log = torch.logsumexp(torch.stack([p_log, q_log]), 0) - math.log(2)
    return 0.5 * _kl(p_log, m_log) + 0.5 * _kl(q_log, m_log)


def problem_features(
    model: Any,
    tokenizer: Any,
    problem: str,
    reasoning_effort: str = "default",
    max_tokens: int = 2048,
) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, Any]]:
    """Return (scalar features, original-problem vectors, debug info)."""
    layers = layer_indices(model)
    variants = make_variants(problem)
    names = [v for v in VARIANTS if variants[v] is not None]
    read = [format_prompt(tokenizer, variants[v], reasoning_effort) for v in names]
    ans = [answer_prompt(tokenizer, p) for p in read]
    last, mean, logp, lengths = _forward(model, tokenizer, read + ans, layers, max_tokens)
    k = len(names)
    r_last, a_last, r_mean = last[:k], last[k:], mean[:k]
    r_logp, a_logp = logp[:k], logp[k:]

    feats: dict[str, float] = {
        "n_prompt_tokens": float(lengths[0]),
        "read_entropy": _entropy(r_logp[0]),
        "ans_entropy": _entropy(a_logp[0]),
        "ans_top1_prob": float(a_logp[0].max().exp()),
    }
    top2 = a_logp[0].topk(2).values.exp()
    feats["ans_top2_margin"] = float(top2[0] - top2[1])
    text_stats = {v: token_uncertainty(model, tokenizer, variants[v], max_tokens) for v in names}
    feats.update({f"text_{key}": value for key, value in text_stats["original"].items()})
    orig_top1 = int(a_logp[0].argmax())
    per_variant: dict[str, dict[str, float]] = {}
    for j, name in enumerate(names[1:], start=1):
        f: dict[str, float] = {}
        for li, layer in enumerate(layers):
            tag = f"L{li}"
            f[f"read_last_cos_{tag}"] = float(_cos_dist(r_last[0, li], r_last[j, li]))
            f[f"read_mean_cos_{tag}"] = float(_cos_dist(r_mean[0, li], r_mean[j, li]))
            f[f"ans_last_cos_{tag}"] = float(_cos_dist(a_last[0, li], a_last[j, li]))
            f[f"ans_last_rl2_{tag}"] = float(_rel_l2(a_last[0, li], a_last[j, li]))
        f["ans_js"] = _js(a_logp[0], a_logp[j])
        f["ans_kl"] = _kl(a_logp[0], a_logp[j])
        f["ans_top1_changed"] = float(int(a_logp[j].argmax()) != orig_top1)
        f["ans_entropy_delta"] = _entropy(a_logp[j]) - feats["ans_entropy"]
        f["ans_orig_top1_logp_delta"] = float(a_logp[j][orig_top1] - a_logp[0][orig_top1])
        f["read_js"] = _js(r_logp[0], r_logp[j])
        for key in ("mean_nll", "min_k_logprob", "mean_entropy", "frac_selected_is_top1"):
            f[f"text_{key}_delta"] = text_stats[name][key] - text_stats["original"][key]
        per_variant[name] = f
        feats.update({f"{name}__{key}": value for key, value in f.items()})
    for key in next(iter(per_variant.values()), {}):
        values = [f[key] for f in per_variant.values()]
        feats[f"mean__{key}"] = float(np.mean(values))
        feats[f"max__{key}"] = float(np.max(values))

    vectors = {
        "read_last": r_last[0].cpu().numpy().astype(np.float16),
        "read_mean": r_mean[0].cpu().numpy().astype(np.float16),
        "ans_last": a_last[0].cpu().numpy().astype(np.float16),
    }
    top = a_logp[0].topk(TOPK)
    debug = {
        "variants_used": names,
        "layers": layers,
        "ans_prompt_tail": ans[0][-120:],
        "ans_topk": [
            [tokenizer.decode([int(i)]), round(float(p), 4)]
            for i, p in zip(top.indices, top.values.exp())
        ],
    }
    return feats, vectors, debug
