from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import PreparedData, load_dataset
from .metrics import summarize_binary_metrics
from .models import LogisticRegressionGD, MLPBinaryClassifier
from .resampling import random_undersample, smote


@dataclass
class ExperimentConfig:
    name: str
    model_name: str
    resampling: str | None = None
    loss_name: str = "bce"
    weighted: bool = False


def _apply_resampling(
    x: np.ndarray,
    y: np.ndarray,
    strategy: str | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if strategy is None:
        return x, y
    if strategy == "undersample":
        return random_undersample(x, y, ratio=1.0, seed=seed)
    if strategy == "smote":
        return smote(x, y, target_ratio=0.25, seed=seed)
    raise ValueError(f"Unsupported resampling strategy: {strategy}")


def _build_model(config: ExperimentConfig, seed: int):
    if config.model_name == "logreg":
        return LogisticRegressionGD(
            learning_rate=0.05,
            epochs=320,
            weighted=config.weighted,
            seed=seed,
        )
    if config.model_name == "mlp":
        return MLPBinaryClassifier(
            hidden_dim=32,
            learning_rate=0.01,
            epochs=220,
            batch_size=128,
            loss_name=config.loss_name,
            weighted=config.weighted,
            focal_gamma=2.0,
            seed=seed,
        )
    raise ValueError(f"Unsupported model: {config.model_name}")


def _default_experiment_suite() -> list[ExperimentConfig]:
    return [
        ExperimentConfig(
            name="logreg_baseline",
            model_name="logreg",
        ),
        ExperimentConfig(
            name="logreg_undersample",
            model_name="logreg",
            resampling="undersample",
        ),
        ExperimentConfig(
            name="logreg_smote",
            model_name="logreg",
            resampling="smote",
        ),
        ExperimentConfig(
            name="logreg_weighted_bce",
            model_name="logreg",
            weighted=True,
        ),
        ExperimentConfig(
            name="mlp_baseline",
            model_name="mlp",
            loss_name="bce",
        ),
        ExperimentConfig(
            name="mlp_undersample",
            model_name="mlp",
            resampling="undersample",
            loss_name="bce",
        ),
        ExperimentConfig(
            name="mlp_smote",
            model_name="mlp",
            resampling="smote",
            loss_name="bce",
        ),
        ExperimentConfig(
            name="mlp_weighted_bce",
            model_name="mlp",
            loss_name="bce",
            weighted=True,
        ),
        ExperimentConfig(
            name="mlp_focal_loss",
            model_name="mlp",
            loss_name="focal",
        ),
        ExperimentConfig(
            name="mlp_smote_weighted_bce",
            model_name="mlp",
            resampling="smote",
            loss_name="bce",
            weighted=True,
        ),
        ExperimentConfig(
            name="mlp_smote_focal_loss",
            model_name="mlp",
            resampling="smote",
            loss_name="focal",
        ),
    ]


def run_single_experiment(
    data: PreparedData,
    config: ExperimentConfig,
    seed: int,
) -> dict[str, float | str]:
    x_train, y_train = _apply_resampling(
        data.x_train, data.y_train, config.resampling, seed=seed
    )
    model = _build_model(config, seed=seed)
    model.fit(x_train, y_train)
    proba = model.predict_proba(data.x_test)
    metrics = summarize_binary_metrics(data.y_test, proba, threshold=0.5)

    result = {
        "experiment": config.name,
        "model": config.model_name,
        "resampling": config.resampling or "none",
        "loss": config.loss_name,
        "weighted": config.weighted,
        "train_samples": int(len(y_train)),
        "minority_ratio_train": float(np.mean(y_train)),
    }
    result.update(metrics)
    return result


def run_experiments(
    dataset_name: str,
    custom_data_path: str | None = None,
    output_path: str = "results/summary.csv",
    seed: int = 42,
) -> pd.DataFrame:
    data = load_dataset(dataset_name=dataset_name, seed=seed, custom_data_path=custom_data_path)
    results = []

    print(f"Loaded dataset '{dataset_name}'")
    print(
        f"Train shape: {data.x_train.shape}, Test shape: {data.x_test.shape}, "
        f"Minority ratio (train): {np.mean(data.y_train):.4f}"
    )

    for config in _default_experiment_suite():
        print(f"Running {config.name} ...")
        result = run_single_experiment(data, config, seed=seed)
        results.append(result)

    summary = pd.DataFrame(results)
    summary = summary.sort_values(by=["pr_auc", "f1"], ascending=False).reset_index(drop=True)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    return summary
