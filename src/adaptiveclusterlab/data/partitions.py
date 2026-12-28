"""Stable entity partitions shared by the controller and matched baselines."""

import hashlib

import numpy as np


def stable_split_indices(ids, seed, max_per_partition=160):
    """Return capped 60/20/20 train, validation, and test index arrays."""
    hashes = np.array([
        int.from_bytes(hashlib.sha256(f"{seed}:{value}".encode()).digest()[:8], "big") / 2**64
        for value in ids
    ])
    partitions = (
        np.flatnonzero(hashes < 0.6),
        np.flatnonzero((hashes >= 0.6) & (hashes < 0.8)),
        np.flatnonzero(hashes >= 0.8),
    )
    rng = np.random.default_rng(seed)
    selected = []
    for indices in partitions:
        if len(indices) > max_per_partition:
            indices = np.sort(rng.choice(indices, size=max_per_partition, replace=False))
        if len(indices) < 16:
            raise ValueError("Too few distinct customers in split")
        selected.append(indices)
    return tuple(selected)
