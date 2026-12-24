"""
Inference of transformer (sentence embedding) models in NumPy.

Networks take a batch of documents with the same number of tokens, so they
need neither padding nor attention masks, and return the last hidden states of
tokens. Weights are named as in the original PyTorch models. Most time is spent
in matrix multiplication, which NumPy delegates to BLAS and which releases the
GIL, so batches can be processed in parallel threads. On Apple silicon, BLAS of
macOS (Accelerate) is called directly since it is much faster than OpenBLAS,
which NumPy uses if installed from conda-forge.
"""
from __future__ import annotations

import ctypes
import platform
import sys
from ctypes import c_float, c_int, c_void_p
from typing import Callable, Mapping

import numpy as np
from scipy.special import erf, expit

#: Attention is computed for this many tokens at once to limit memory use
ATTENTION_BLOCK = 256


def _accelerate_sgemm() -> Callable | None:
    """Matrix multiplication from Accelerate; None if not on Apple silicon"""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    try:
        sgemm = ctypes.CDLL(
            "/System/Library/Frameworks/Accelerate.framework/Accelerate"
        ).cblas_sgemm
    except (OSError, AttributeError):
        return None
    sgemm.restype = None
    sgemm.argtypes = [
        c_int, c_int, c_int, c_int, c_int, c_int, c_float,
        c_void_p, c_int, c_void_p, c_int, c_float, c_void_p, c_int
    ]
    return sgemm


_sgemm = _accelerate_sgemm()


def matmul_transposed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return a @ b.T for two-dimensional float32 arrays"""
    if _sgemm is None or not a.size or not b.size:
        return a @ b.T
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"shapes do not match: {a.shape}, {b.shape}")
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    (n, k), m = a.shape, len(b)
    out = np.empty((n, m), dtype=np.float32)
    row_major, no_trans, trans = 101, 111, 112
    _sgemm(row_major, no_trans, trans, n, m, k, 1, a.ctypes.data, k,
           b.ctypes.data, k, 0, out.ctypes.data, m)
    return out


def _activation(gate: Callable) -> Callable:
    """
    Return function x * gate(x) with tabulated gate, which is faster than
    computing it. Gates are constant (0 or 1) outside of the tabulated range.
    """
    limit, steps = 16, 4096  # steps per unit
    size = 2 * limit * steps
    table = gate(np.arange(-size // 2, size // 2 + 1) / steps).astype(np.float32)

    def activation(x: np.ndarray) -> np.ndarray:
        index = x * np.float32(steps)
        index += np.float32(size // 2 + 0.5)
        np.clip(index, 0, size, out=index)
        return x * table[index.astype(np.intp)]

    return activation


gelu = _activation(lambda x: (1 + erf(x / np.sqrt(2))) / 2)
gelu_tanh = _activation(
    lambda x: (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3))) / 2
)
silu = _activation(expit)


def _mean_square(x: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", x, x)[..., None] / x.shape[-1]


def layer_norm(x, weight, bias, eps):
    x = x - x.mean(axis=-1, keepdims=True)
    x *= weight / np.sqrt(_mean_square(x) + eps)
    x += bias
    return x


def rms_norm(x, weight, eps=1e-6):
    return x * (weight / np.sqrt(_mean_square(x) + eps))


def rotary(length: int, dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Cosines and sines for rotary position embedding"""
    angles = np.outer(np.arange(length), theta ** (-np.arange(0, dim, 2) / dim))
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def rotate(x, cos, sin):
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def attention(q, k, v, causal=False, window=None):
    """
    Scaled dot-product attention. Arguments have shape (documents, heads,
    tokens, dim); the result has shape (documents * tokens, heads * dim).

    Tokens attend to all tokens, to preceding tokens (`causal`) or to tokens
    whose distance is below `window`.
    """
    docs, heads, length, dim = q.shape
    out = np.empty((docs, length, heads, dim), dtype=np.float32)
    q = q * np.float32(dim**-0.5)
    k = k.swapaxes(-1, -2)
    for start in range(0, length, ATTENTION_BLOCK):
        end = min(start + ATTENTION_BLOCK, length)
        first, last = 0, end if causal else length
        if window is not None:
            first, last = max(0, start - window + 1), min(last, end + window - 1)
        scores = q[:, :, start:end] @ k[..., first:last]
        if causal:
            future = np.triu(np.ones((end - start, end - start), dtype=bool), 1)
            scores[..., start - first:][..., future] = -np.inf
        if window is not None:
            distances = np.arange(start, end)[:, None] - np.arange(first, last)
            scores[..., np.abs(distances) >= window] = -np.inf
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        out[:, start:end] = (scores @ v[:, :, first:last]).swapaxes(1, 2)
    return out.reshape(docs * length, heads * dim)


class Network:
    """
    Args:
        weights: float16 weights
        heads: number of attention heads
    """

    #: Name of token embeddings
    Embeddings = "embeddings.word_embeddings.weight"

    def __init__(self, weights: Mapping[str, np.ndarray], heads: int):
        self.heads = heads
        # only a few rows are used, so embeddings are kept in float16
        self.embeddings = weights[self.Embeddings]
        self.weights = {
            name: weights[name].astype(np.float32)
            for name in weights
            if name != self.Embeddings
        }

    def __call__(self, ids: np.ndarray) -> np.ndarray:
        """
        Args:
            ids: token ids, shape (documents, tokens)

        Returns:
            Hidden states, shape (documents, tokens, dim)
        """
        x = self.embeddings[ids.ravel()].astype(np.float32)
        return self._forward(x, *ids.shape).reshape(*ids.shape, -1)

    def _forward(self, x: np.ndarray, docs: int, length: int) -> np.ndarray:
        """Transform token embeddings, shape (docs * length, dim)"""
        raise NotImplementedError

    def _n_layers(self, prefix: str) -> int:
        n = prefix.count(".") + 1
        return 1 + max(
            int(name.split(".")[n])
            for name in self.weights
            if name.startswith(prefix + ".")
        )

    def _linear(self, x, name):
        x = matmul_transposed(x, self.weights[f"{name}.weight"])
        bias = self.weights.get(f"{name}.bias")
        if bias is not None:
            x += bias
        return x

    def _layer_norm(self, x, name, eps):
        weights = self.weights
        return layer_norm(x, weights[f"{name}.weight"], weights[f"{name}.bias"], eps)

    @staticmethod
    def _split_heads(x, docs, heads):
        return x.reshape(docs, -1, heads, x.shape[-1] // heads).swapaxes(1, 2)


class Bert(Network):
    """BERT and XLM-RoBERTa, optionally with (Pfeiffer) adapters"""

    def __init__(self, weights, heads, eps=1e-12, first_position=0):
        super().__init__(weights, heads)
        self.eps = eps
        self.first_position = first_position

    def _forward(self, x, docs, length):
        weights, eps = self.weights, self.eps
        first = self.first_position
        positions = weights["embeddings.position_embeddings.weight"]
        x += np.tile(positions[first : first + length], (docs, 1))
        x += weights["embeddings.token_type_embeddings.weight"][0]
        x = self._layer_norm(x, "embeddings.LayerNorm", eps)
        for i in range(self._n_layers("encoder.layer")):
            layer = f"encoder.layer.{i}"
            q, k, v = (
                self._split_heads(
                    self._linear(x, f"{layer}.attention.self.{name}"), docs, self.heads
                )
                for name in ("query", "key", "value")
            )
            x += self._linear(attention(q, k, v), f"{layer}.attention.output.dense")
            x = self._layer_norm(x, f"{layer}.attention.output.LayerNorm", eps)
            y = gelu(self._linear(x, f"{layer}.intermediate.dense"))
            x += self._linear(y, f"{layer}.output.dense")
            if f"{layer}.adapter_down.weight" in weights:
                y = self._layer_norm(x, f"{layer}.output.LayerNorm", eps)
                y = np.maximum(self._linear(y, f"{layer}.adapter_down"), 0)
                x += self._linear(y, f"{layer}.adapter_up")
            x = self._layer_norm(x, f"{layer}.output.LayerNorm", eps)
        return x


class NomicBert(Network):
    """BERT with rotary position embeddings and gated feed-forward layers"""

    def __init__(self, weights, heads, eps=1e-12, theta=1000):
        super().__init__(weights, heads)
        self.eps = eps
        self.theta = theta

    def _forward(self, x, docs, length):
        eps = self.eps
        x += self.weights["embeddings.token_type_embeddings.weight"][0]
        x = self._layer_norm(x, "emb_ln", eps)
        rot = rotary(length, x.shape[-1] // self.heads, self.theta)
        for i in range(self._n_layers("encoder.layers")):
            layer = f"encoder.layers.{i}"
            qkv = np.split(self._linear(x, f"{layer}.attn.Wqkv"), 3, axis=-1)
            q, k, v = (self._split_heads(a, docs, self.heads) for a in qkv)
            y = attention(rotate(q, *rot), rotate(k, *rot), v)
            x += self._linear(y, f"{layer}.attn.out_proj")
            x = self._layer_norm(x, f"{layer}.norm1", eps)
            y = silu(self._linear(x, f"{layer}.mlp.fc12"))
            y *= self._linear(x, f"{layer}.mlp.fc11")
            x += self._linear(y, f"{layer}.mlp.fc2")
            x = self._layer_norm(x, f"{layer}.norm2", eps)
        return x


class Qwen3(Network):
    """Decoder with grouped-query attention"""

    Embeddings = "embed_tokens.weight"
    Activation = staticmethod(silu)
    FeedForwardNorm = "post_attention_layernorm"

    def __init__(self, weights, heads, kv_heads, theta=1_000_000):
        super().__init__(weights, heads)
        self.kv_heads = kv_heads
        self.theta = theta

    def _norm(self, x, name):
        return rms_norm(x, self.weights[f"{name}.weight"])

    def _post_norm(self, x, _):
        """Normalization of the output of a block, before it is added to x"""
        return x

    def _attention_args(self, layer: int) -> tuple[float, dict]:
        """Base of rotary embedding and arguments of attention for a layer"""
        return self.theta, {"causal": True}

    def _forward(self, x, docs, length):
        repeats = self.heads // self.kv_heads
        dim = self.weights["layers.0.self_attn.q_norm.weight"].size
        rotaries = {}
        for i in range(self._n_layers("layers")):
            layer = f"layers.{i}"
            attn, mlp = f"{layer}.self_attn", f"{layer}.mlp"
            theta, args = self._attention_args(i)
            if theta not in rotaries:
                rotaries[theta] = rotary(length, dim, theta)
            rot = rotaries[theta]
            y = self._norm(x, f"{layer}.input_layernorm")
            q = self._split_heads(self._linear(y, f"{attn}.q_proj"), docs, self.heads)
            k, v = (
                self._split_heads(
                    self._linear(y, f"{attn}.{name}_proj"), docs, self.kv_heads
                )
                for name in "kv"
            )
            q = rotate(self._norm(q, f"{attn}.q_norm"), *rot)
            k = rotate(self._norm(k, f"{attn}.k_norm"), *rot)
            y = attention(q, k.repeat(repeats, 1), v.repeat(repeats, 1), **args)
            y = self._linear(y, f"{attn}.o_proj")
            x += self._post_norm(y, f"{layer}.post_attention_layernorm")
            y = self._norm(x, f"{layer}.{self.FeedForwardNorm}")
            z = self.Activation(self._linear(y, f"{mlp}.gate_proj"))
            z *= self._linear(y, f"{mlp}.up_proj")
            y = self._linear(z, f"{mlp}.down_proj")
            x += self._post_norm(y, f"{layer}.post_feedforward_layernorm")
        return self._norm(x, "norm")


class Gemma3(Qwen3):
    """
    Gemma 3 with full attention in all layers and attention scaled by the
    dimension of heads
    """

    Activation = staticmethod(gelu_tanh)
    FeedForwardNorm = "pre_feedforward_layernorm"

    def __init__(self, weights, heads, kv_heads, theta=1_000_000):
        super().__init__(weights, heads, kv_heads, theta)
        # Gemma's normalization weights are stored as differences from 1
        for name, weight in self.weights.items():
            if name.endswith("norm.weight"):
                weight += 1

    _post_norm = Qwen3._norm

    def _forward(self, x, docs, length):
        x *= np.float32(x.shape[-1] ** 0.5)
        return super()._forward(x, docs, length)


class EmbeddingGemma(Gemma3):
    """
    Gemma 3 with bidirectional attention, which is local in all but every
    sixth layer, and a linear projection of the last hidden states
    """

    #: Local attention is limited to tokens whose distance is below this
    Window = 257
    LocalTheta = 10_000
    GlobalAttentionStep = 6

    def _attention_args(self, layer):
        if (layer + 1) % self.GlobalAttentionStep == 0:
            return self.theta, {}
        return self.LocalTheta, {"window": self.Window}

    def _forward(self, x, docs, length):
        return self._linear(super()._forward(x, docs, length), "projection")
