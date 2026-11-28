"""Deterministic single-layer causal self-attention model (NumPy only).

Both the prefill process and the decode process import this module and load the
same weight file, so every token position is computed with bit-identical
weights regardless of which process executes it.  The model uses sinusoidal
positional encodings and greedy decoding (argmax over the logits).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

VOCAB = 64
D_MODEL = 32
N_HEADS = 4
HEAD_DIM = D_MODEL // N_HEADS  # 8
# Every KV cache entry stores one key vector and one value vector per token.
KV_ELEMS_PER_TOKEN = 2 * D_MODEL  # key + value, float32
KV_BYTES_PER_TOKEN = KV_ELEMS_PER_TOKEN * 4  # 256 bytes


@dataclass
class ModelConfig:
    vocab: int = VOCAB
    d_model: int = D_MODEL
    n_heads: int = N_HEADS
    head_dim: int = HEAD_DIM


def init_weights(seed: int = 20261127) -> dict[str, np.ndarray]:
    """Create fixed deterministic weights. Small init keeps logits stable."""
    rng = np.random.default_rng(seed)
    d, v = D_MODEL, VOCAB
    scale = 0.12
    weights = {
        "w_emb": rng.normal(0, scale, size=(v, d)).astype(np.float32),
        "w_q": rng.normal(0, scale, size=(d, d)).astype(np.float32),
        "w_k": rng.normal(0, scale, size=(d, d)).astype(np.float32),
        "w_v": rng.normal(0, scale, size=(d, d)).astype(np.float32),
        "w_o": rng.normal(0, scale, size=(d, d)).astype(np.float32),
        "w_f1": rng.normal(0, scale, size=(d, 4 * d)).astype(np.float32),
        "w_f2": rng.normal(0, scale, size=(4 * d, d)).astype(np.float32),
        "w_lm": rng.normal(0, scale, size=(d, v)).astype(np.float32),
    }
    return weights


def save_weights(path: str, weights: dict[str, np.ndarray]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **weights)


def load_weights(path: str) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {k: data[k].astype(np.float32) for k in data.files}


def _positions(pos: int) -> np.ndarray:
    """Sinusoidal positional encoding for a single absolute position."""
    d = D_MODEL
    pe = np.zeros(d, dtype=np.float32)
    for i in range(d):
        angle = pos / (10000.0 ** ((2 * (i // 2)) / d))
        pe[i] = np.sin(angle) if i % 2 == 0 else np.cos(angle)
    return pe


def new_cache() -> dict[str, np.ndarray]:
    """Empty KV cache. K/V rows are appended as tokens are processed."""
    return {
        "K": np.zeros((0, D_MODEL), dtype=np.float32),
        "V": np.zeros((0, D_MODEL), dtype=np.float32),
    }


def _split_heads(x: np.ndarray) -> np.ndarray:
    # x: (seq, d_model) -> (n_heads, seq, head_dim)
    seq = x.shape[0]
    return x.reshape(seq, N_HEADS, HEAD_DIM).transpose(1, 0, 2)


def step(token_id: int, position: int, weights: dict, cache: dict) -> np.ndarray:
    """Process one token at absolute `position`, updating the KV cache.

    Returns the logits vector over the vocabulary.  Causal masking is implicit:
    the new query only attends to cache rows 0..position, which are exactly the
    tokens seen so far.  Works identically for prefill (positions 0..n-1) and
    decode (positions >= n).
    """
    emb = weights["w_emb"][token_id] + _positions(position)
    emb = emb.astype(np.float32)

    k = emb @ weights["w_k"]
    v = emb @ weights["w_v"]
    q = emb @ weights["w_q"]

    cache["K"] = np.vstack([cache["K"], k[None, :]])
    cache["V"] = np.vstack([cache["V"], v[None, :]])

    seq = cache["K"].shape[0]
    qh = _split_heads(q[None, :])          # (heads, 1, head_dim)
    kh = _split_heads(cache["K"])          # (heads, seq, head_dim)
    vh = _split_heads(cache["V"])          # (heads, seq, head_dim)

    scale = 1.0 / np.sqrt(HEAD_DIM)
    scores = np.matmul(qh, kh.transpose(0, 2, 1)) * scale  # (heads,1,seq)
    # Explicit causal mask for clarity: query at `position` may attend to
    # positions 0..position. The cache never holds future tokens anyway.
    mask = np.arange(seq) <= position
    scores = np.where(mask[None, None, :], scores, -1e9)
    probs = _softmax(scores.astype(np.float64), axis=-1).astype(np.float32)
    ctx = np.matmul(probs, vh)             # (heads,1,head_dim)
    ctx = ctx.transpose(1, 0, 2).reshape(1, D_MODEL)[0]
    attn_out = ctx @ weights["w_o"]

    # Residual + small feed-forward sub-layer, deterministic activation.
    hidden = emb + attn_out
    ff = np.tanh(hidden @ weights["w_f1"])
    hidden = hidden + ff @ weights["w_f2"]

    logits = hidden @ weights["w_lm"]
    return logits.astype(np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def greedy_id(logits: np.ndarray) -> int:
    return int(np.argmax(logits))


def recompute_prefix(prompt_ids: list[int], n_prefix: int,
                     weights: dict) -> dict:
    """Decode-side recomputation: rebuild the KV cache for the first
    `n_prefix` prompt tokens locally, without any network transfer.
    """
    cache = new_cache()
    for pos in range(n_prefix):
        step(int(prompt_ids[pos]), pos, weights, cache)
    return cache


def reference_greedy(prompt_ids: list[int], gen_len: int,
                     weights: dict) -> dict:
    """Single-process greedy decoding reference: the sequence every correct
    split execution must reproduce.
    """
    cache = new_cache()
    ids = [int(x) for x in prompt_ids]
    logits = None
    for pos in range(len(ids)):
        logits = step(ids[pos], pos, weights, cache)
    generated: list[int] = []
    for _ in range(gen_len):
        nxt = greedy_id(logits)
        generated.append(nxt)
        logits = step(nxt, len(ids) + len(generated) - 1, weights, cache)
    return {
        "prompt": ids,
        "generated": generated,
        "sequence": ids + generated,
        "kv_rows": cache["K"].shape[0],
    }


def kv_body_bytes(n_tokens: int) -> int:
    """Raw KV payload size for `n_tokens` cache rows (no framing overhead)."""
    return int(n_tokens) * KV_BYTES_PER_TOKEN


def serialize_kv_slice(cache: dict, start: int, end: int) -> bytes:
    """Serialize cache rows [start, end) as raw little-endian float32 bytes,
    K block followed by V block (no headers/framing).
    """
    k = np.ascontiguousarray(cache["K"][start:end], dtype=np.float32)
    v = np.ascontiguousarray(cache["V"][start:end], dtype=np.float32)
    return k.tobytes() + v.tobytes()


def parse_kv_slice(body: bytes, n_tokens: int) -> dict[str, np.ndarray]:
    """Inverse of serialize_kv_slice for exactly `n_tokens` rows."""
    expected = kv_body_bytes(n_tokens)
    if len(body) != expected:
        raise ValueError(f"KV body {len(body)} bytes != expected {expected}")
    k = np.frombuffer(body[: n_tokens * D_MODEL * 4], dtype=np.float32)
    v = np.frombuffer(body[n_tokens * D_MODEL * 4:], dtype=np.float32)
    return {
        "K": k.reshape(n_tokens, D_MODEL).copy(),
        "V": v.reshape(n_tokens, D_MODEL).copy(),
    }
