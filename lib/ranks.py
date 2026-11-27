"""Rank normalization shared by the paper agreement analyses."""

import numpy as np


def _unit_ranks(values, mask):
    """Average ties on the selected final axis and center to unit length."""
    # Missing topics sort last. Their ranks are discarded before centering.
    # The pinned SciPy ranks one row per Python call. Sort the short rows
    # together, then give each tie group the midpoint of its first/last ranks.
    selected = np.where(mask, values, np.inf)
    order = np.argsort(selected, axis=-1)
    sorted_values = np.take_along_axis(selected, order, axis=-1)
    unequal = sorted_values[..., 1:] != sorted_values[..., :-1]
    positions = np.arange(1, selected.shape[-1] + 1)
    edge = np.ones_like(sorted_values[..., :1], dtype=bool)
    starts = np.where(np.concatenate((edge, unequal), axis=-1), positions, 1)
    ends = np.where(np.concatenate((unequal, edge), axis=-1), positions, positions[-1])
    first = np.maximum.accumulate(starts, axis=-1)
    last = np.minimum.accumulate(ends[..., ::-1], axis=-1)[..., ::-1]
    ranks = np.empty_like(selected, dtype=float)
    np.put_along_axis(ranks, order, (first + last) / 2, axis=-1)
    ranks = np.where(mask, ranks - (1 + mask.sum(axis=-1, keepdims=True)) / 2, 0)
    norm = np.linalg.norm(ranks, axis=-1, keepdims=True)
    return np.divide(ranks, norm, out=np.full_like(ranks, np.nan), where=norm > 0)
