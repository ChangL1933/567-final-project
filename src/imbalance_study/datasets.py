from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class PreparedData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]


def make_synthetic_dataset(
    seed: int = 42,
    n_samples: int = 6000,
    minority_ratio: float = 0.008,
    n_features: int = 20,
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    minority_count = max(8, int(n_samples * minority_ratio))
    majority_count = n_samples - minority_count

    # Keep the two classes close enough to create overlap.
    majority = rng.normal(loc=0.0, scale=1.2, size=(majority_count, n_features))
    minority = rng.normal(loc=0.55, scale=1.35, size=(minority_count, n_features))

    # Add a few informative directions mixed with noise.
    minority[:, :5] += 0.9
    majority[:, 5:10] += 0.15

    x = np.vstack([majority, minority]).astype(np.float64)
    y = np.concatenate(
        [
            np.zeros(majority_count, dtype=np.int64),
            np.ones(minority_count, dtype=np.int64),
        ]
    )

    order = rng.permutation(len(y))
    feature_names = [f"feature_{idx}" for idx in range(n_features)]
    return x[order], y[order], feature_names


def stratified_train_test_split(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx = []
    test_idx = []

    for label in (0, 1):
        label_idx = np.where(y == label)[0]
        label_idx = rng.permutation(label_idx)
        split = max(1, int(len(label_idx) * (1 - test_size)))
        train_idx.extend(label_idx[:split])
        test_idx.extend(label_idx[split:])

    train_idx = np.array(train_idx, dtype=np.int64)
    test_idx = np.array(test_idx, dtype=np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return x[train_idx], x[test_idx], y[train_idx], y[test_idx]


def standardize_from_train(
    x_train: np.ndarray, x_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (x_train - mean) / std, (x_test - mean) / std


def _prepare_dataframe(
    frame: pd.DataFrame,
    target_column: str,
    drop_columns: list[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    drop_columns = drop_columns or []
    keep = [column for column in frame.columns if column not in drop_columns]
    frame = frame[keep]

    y = frame[target_column].astype(int).to_numpy()
    x_frame = frame.drop(columns=[target_column])
    # x_frame = x_frame.select_dtypes(include=[np.number]).copy()
    x_frame = pd.get_dummies(x_frame, drop_first=True, dtype=float)
    x_frame = x_frame.fillna(x_frame.median(numeric_only=True))

    if x_frame.shape[1] == 0:
        raise ValueError("No numeric feature columns were found after preprocessing.")

    x = x_frame.to_numpy(dtype=np.float64)
    feature_names = list(x_frame.columns)
    return x, y, feature_names


def load_csv_dataset(
    csv_path: str | Path,
    target_column: str,
    drop_columns: list[str] | None = None,
    seed: int = 42,
) -> PreparedData:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    x, y, feature_names = _prepare_dataframe(frame, target_column, drop_columns)
    x_train, x_test, y_train, y_test = stratified_train_test_split(x, y, seed=seed)
    x_train, x_test = standardize_from_train(x_train, x_test)
    return PreparedData(x_train, y_train, x_test, y_test, feature_names)


def load_dataset(
    dataset_name: str,
    seed: int = 42,
    custom_data_path: str | None = None,
) -> PreparedData:
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data" / "raw"

    if dataset_name == "synthetic":
        x, y, feature_names = make_synthetic_dataset(seed=seed)
        x_train, x_test, y_train, y_test = stratified_train_test_split(x, y, seed=seed)
        x_train, x_test = standardize_from_train(x_train, x_test)
        return PreparedData(x_train, y_train, x_test, y_test, feature_names)

    if dataset_name == "creditcard":
        csv_path = custom_data_path or data_dir / "creditcard.csv"
        return load_csv_dataset(csv_path, target_column="Class", seed=seed)

    if dataset_name == "ieee":
        if custom_data_path is not None:
            csv_path = Path(custom_data_path)
        else:
            candidates = [
                data_dir / "ieee_train_transaction.csv",
                data_dir / "train_transaction.csv",
            ]
            csv_path = next((path for path in candidates if path.exists()), candidates[0])
        return load_csv_dataset(
            csv_path,
            target_column="isFraud",
            drop_columns=["TransactionID"],
            seed=seed,
        )
    
    if dataset_name == "stroke":
        if custom_data_path is not None:
            csv_path = Path(custom_data_path)
        else:
            csv_path = data_dir / "healthcare_dataset_stroke_data.csv"
            
        return load_csv_dataset(
            csv_path,
            target_column="stroke",
            drop_columns=["id"],
            seed=seed,
        )

    raise ValueError(f"Unsupported dataset: {dataset_name}")
