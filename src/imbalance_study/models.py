from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(np.float64)


def _positive_weight(y: np.ndarray) -> float:
    positives = np.sum(y == 1)
    negatives = np.sum(y == 0)
    if positives == 0:
        return 1.0
    return float(negatives / positives)


@dataclass
class LogisticRegressionGD:
    learning_rate: float = 0.05
    epochs: int = 300
    weighted: bool = False
    seed: int = 42

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LogisticRegressionGD":
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = x.shape
        self.weights_ = rng.normal(0.0, 0.02, size=n_features)
        self.bias_ = 0.0
        pos_weight = _positive_weight(y) if self.weighted else 1.0

        for _ in range(self.epochs):
            logits = x @ self.weights_ + self.bias_
            probs = sigmoid(logits)
            errors = probs - y
            sample_weight = np.where(y == 1, pos_weight, 1.0)
            weighted_errors = errors * sample_weight
            grad_w = (x.T @ weighted_errors) / n_samples
            grad_b = np.mean(weighted_errors)

            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b

        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = x @ self.weights_ + self.bias_
        return sigmoid(logits)


@dataclass
class MLPBinaryClassifier:
    hidden_dim: int = 32
    learning_rate: float = 0.01
    epochs: int = 180
    batch_size: int = 128
    loss_name: str = "bce"
    weighted: bool = False
    focal_gamma: float = 2.0
    seed: int = 42

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MLPBinaryClassifier":
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = x.shape
        self.w1_ = rng.normal(0.0, 0.08, size=(n_features, self.hidden_dim))
        self.b1_ = np.zeros((1, self.hidden_dim), dtype=np.float64)
        self.w2_ = rng.normal(0.0, 0.08, size=(self.hidden_dim, 1))
        self.b2_ = np.zeros((1, 1), dtype=np.float64)

        pos_weight = _positive_weight(y) if self.weighted else 1.0
        imbalance_weight = _positive_weight(y)
        alpha = float(np.clip(imbalance_weight / (imbalance_weight + 1.0), 0.25, 0.95))

        for _ in range(self.epochs):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                batch_idx = order[start : start + self.batch_size]
                xb = x[batch_idx]
                yb = y[batch_idx].reshape(-1, 1).astype(np.float64)

                z1 = xb @ self.w1_ + self.b1_
                h1 = relu(z1)
                z2 = h1 @ self.w2_ + self.b2_
                probs = sigmoid(z2)

                delta2 = self._output_delta(
                    probs=probs,
                    y_true=yb,
                    pos_weight=pos_weight,
                    alpha=alpha,
                )

                grad_w2 = (h1.T @ delta2) / len(batch_idx)
                grad_b2 = np.mean(delta2, axis=0, keepdims=True)
                delta1 = (delta2 @ self.w2_.T) * relu_grad(z1)
                grad_w1 = (xb.T @ delta1) / len(batch_idx)
                grad_b1 = np.mean(delta1, axis=0, keepdims=True)

                self.w2_ -= self.learning_rate * grad_w2
                self.b2_ -= self.learning_rate * grad_b2
                self.w1_ -= self.learning_rate * grad_w1
                self.b1_ -= self.learning_rate * grad_b1

        return self

    def _output_delta(
        self,
        probs: np.ndarray,
        y_true: np.ndarray,
        pos_weight: float,
        alpha: float,
    ) -> np.ndarray:
        eps = 1e-8
        probs = np.clip(probs, eps, 1.0 - eps)
        base_delta = probs - y_true

        if self.loss_name == "bce":
            if self.weighted:
                sample_weight = np.where(y_true == 1.0, pos_weight, 1.0)
                return base_delta * sample_weight
            return base_delta

        if self.loss_name == "focal":
            pt = np.where(y_true == 1.0, probs, 1.0 - probs)
            alpha_t = np.where(y_true == 1.0, alpha, 1.0 - alpha)
            focal_factor = alpha_t * np.power(1.0 - pt, self.focal_gamma)
            return base_delta * focal_factor

        raise ValueError(f"Unsupported loss: {self.loss_name}")

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z1 = x @ self.w1_ + self.b1_
        h1 = relu(z1)
        z2 = h1 @ self.w2_ + self.b2_
        return sigmoid(z2).reshape(-1)
