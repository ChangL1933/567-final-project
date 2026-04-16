from __future__ import annotations

import numpy as np


def random_undersample(
    x: np.ndarray,
    y: np.ndarray,
    ratio: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    minority_idx = np.where(y == 1)[0]
    majority_idx = np.where(y == 0)[0]

    if len(minority_idx) == 0 or len(majority_idx) == 0:
        return x.copy(), y.copy()

    target_majority = max(len(minority_idx), int(len(minority_idx) / max(ratio, 1e-8)))
    target_majority = min(target_majority, len(majority_idx))
    sampled_majority = rng.choice(majority_idx, size=target_majority, replace=False)
    selected = np.concatenate([minority_idx, sampled_majority])
    rng.shuffle(selected)
    return x[selected], y[selected]


def _k_nearest_neighbors(x: np.ndarray, index: int, k: int) -> np.ndarray:
    distances = np.linalg.norm(x - x[index], axis=1)
    distances[index] = np.inf
    k = min(k, len(x) - 1)
    return np.argsort(distances)[:k]


def smote(
    x: np.ndarray,
    y: np.ndarray,
    k_neighbors: int = 5,
    target_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    minority_idx = np.where(y == 1)[0]
    majority_idx = np.where(y == 0)[0]

    minority = x[minority_idx]
    majority = x[majority_idx]
    if len(minority) < 2 or len(majority) == 0:
        return x.copy(), y.copy()

    desired_minority = int(len(majority) * target_ratio)
    n_to_generate = max(0, desired_minority - len(minority))
    if n_to_generate == 0:
        return x.copy(), y.copy()

    synthetic = []
    for _ in range(n_to_generate):
        idx = int(rng.integers(0, len(minority)))
        neighbors = _k_nearest_neighbors(minority, idx, k_neighbors)
        neighbor_idx = int(rng.choice(neighbors))
        gap = rng.random()
        sample = minority[idx] + gap * (minority[neighbor_idx] - minority[idx])
        synthetic.append(sample)

    synthetic_x = np.vstack(synthetic)
    synthetic_y = np.ones(len(synthetic_x), dtype=np.int64)
    x_out = np.vstack([x, synthetic_x])
    y_out = np.concatenate([y, synthetic_y])
    order = rng.permutation(len(y_out))
    return x_out[order], y_out[order]
