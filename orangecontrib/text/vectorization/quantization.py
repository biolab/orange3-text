"""
Storage of weights with 4 bits.

Rows of a matrix are split into blocks of (up to) 32 values. Each block is
stored as integers from -8 to 7 and a float16 scale, as in the Q4_0 format of
llama.cpp. Scales are chosen to minimize the squared error.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

BLOCK_SIZE = 32
#: Suffix of names of arrays with scales
SCALES = ":scales"
#: Pairs of values stored in a byte
_PAIRS = np.array(
    [[(b & 15) - 8, (b >> 4) - 8] for b in range(256)], dtype=np.float32
)


class QuantizedMatrix:
    """
    Args:
        codes: pairs of 4-bit codes, shape (rows, columns / 2)
        scales: scales of blocks, shape (rows, blocks)
    """

    def __init__(self, codes: np.ndarray, scales: np.ndarray):
        self.codes = codes
        self.scales = scales
        self.shape = (codes.shape[0], 2 * codes.shape[1])

    def __len__(self) -> int:
        return len(self.codes)

    def __getitem__(self, rows) -> np.ndarray:
        """Return the chosen rows (slice or an array of indices) as float32"""
        codes, scales = self.codes[rows], self.scales[rows]
        blocks = _PAIRS[codes].reshape(*scales.shape, -1)
        blocks *= scales[..., None].astype(np.float32)
        return blocks.reshape(len(codes), self.shape[1])

    @classmethod
    def from_array(cls, x: np.ndarray, chunk: int = 10_000) -> QuantizedMatrix:
        columns = x.shape[1]
        if columns % 2:
            raise ValueError("The number of columns must be even")
        size = next(
            s for s in range(BLOCK_SIZE, 0, -2) if columns % s == 0
        )
        parts = [
            _quantize(np.asarray(x[i : i + chunk], dtype=np.float32), size)
            for i in range(0, len(x), chunk)
        ]
        return cls(*(np.concatenate(p) for p in zip(*parts)))


def _quantize(x: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    blocks = x.reshape(len(x), -1, size)
    largest = np.take_along_axis(
        blocks, np.abs(blocks).argmax(axis=-1)[..., None], axis=-1
    )
    best_error = np.full(largest.shape, np.inf, dtype=np.float32)
    best_scales = np.zeros_like(largest)
    for factor in np.linspace(0.6, 1.05, 10, dtype=np.float32):
        # the value with the largest magnitude is mapped to about -8
        scales = _nonzero(largest * factor / -8)
        codes = np.clip(np.round(blocks / scales), -8, 7)
        # the best scale for these codes
        squares = (codes**2).sum(axis=-1, keepdims=True)
        scales = (codes * blocks).sum(axis=-1, keepdims=True) / np.maximum(squares, 1)
        error = ((codes * scales - blocks) ** 2).sum(axis=-1, keepdims=True)
        better = error < best_error
        best_error = np.where(better, error, best_error)
        best_scales = np.where(better, scales, best_scales)
    best_scales = best_scales.astype(np.float16)
    scales = best_scales.astype(np.float32)
    codes = np.where(scales == 0, 0, np.round(blocks / _nonzero(scales)))
    codes = (np.clip(codes, -8, 7) + 8).astype(np.uint8).reshape(x.shape)
    return codes[:, ::2] | codes[:, 1::2] << 4, best_scales[..., 0]


def _nonzero(scales: np.ndarray) -> np.ndarray:
    return np.where(scales == 0, np.float32(1), scales)


def quantize_weights(weights: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return arrays to be stored; vectors are stored as float16"""
    arrays = {}
    for name, x in weights.items():
        if x.ndim == 2:
            matrix = QuantizedMatrix.from_array(x)
            arrays[name] = matrix.codes
            arrays[name + SCALES] = matrix.scales
        else:
            arrays[name] = x.astype(np.float16)
    return arrays


def load_weights(
    arrays: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray | QuantizedMatrix]:
    """Inverse of `quantize_weights`; matrices are left quantized"""
    names = set(arrays)
    return {
        name: QuantizedMatrix(arrays[name], arrays[name + SCALES])
        if name + SCALES in names else arrays[name]
        for name in arrays
        if not name.endswith(SCALES)
    }
