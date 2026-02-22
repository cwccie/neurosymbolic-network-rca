"""Neural anomaly detection via a numpy autoencoder.

Implements a shallow autoencoder that learns compressed representations
of normal network metric patterns. Reconstruction error above a learned
threshold flags anomalous device/link states.

Architecture::

    Input (n_features) -> Encode (hidden) -> Decode (n_features)
    Loss = MSE(input, reconstruction)
    Anomaly = reconstruction_error > threshold

The autoencoder uses a single hidden layer with sigmoid activation
and is trained via gradient descent with momentum.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation."""
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x)),
    )


def _sigmoid_derivative(activated: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid given already-activated values."""
    return activated * (1.0 - activated)


@dataclass
class AnomalyScore:
    """Result of anomaly scoring for a single observation."""

    device_name: str
    reconstruction_error: float
    threshold: float
    is_anomalous: bool
    feature_errors: dict[str, float] = field(default_factory=dict)

    @property
    def severity(self) -> float:
        """How far above threshold the error is (0.0 if normal)."""
        if not self.is_anomalous:
            return 0.0
        return (self.reconstruction_error - self.threshold) / max(self.threshold, 1e-8)


class Autoencoder:
    """Single-hidden-layer autoencoder for anomaly detection.

    Parameters
    ----------
    n_features : int
        Number of input metric features.
    hidden_size : int
        Size of the bottleneck hidden layer.
    learning_rate : float
        Step size for gradient descent.
    momentum : float
        Momentum coefficient for gradient updates.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 8,
        learning_rate: float = 0.01,
        momentum: float = 0.9,
        seed: int = 42,
    ) -> None:
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.momentum = momentum

        rng = np.random.default_rng(seed)

        # Xavier initialization
        scale_enc = np.sqrt(2.0 / (n_features + hidden_size))
        scale_dec = np.sqrt(2.0 / (hidden_size + n_features))

        self.w_encode: np.ndarray = rng.normal(0, scale_enc, (n_features, hidden_size))
        self.b_encode: np.ndarray = np.zeros(hidden_size)
        self.w_decode: np.ndarray = rng.normal(0, scale_dec, (hidden_size, n_features))
        self.b_decode: np.ndarray = np.zeros(n_features)

        # Momentum buffers
        self._vw_enc = np.zeros_like(self.w_encode)
        self._vb_enc = np.zeros_like(self.b_encode)
        self._vw_dec = np.zeros_like(self.w_decode)
        self._vb_dec = np.zeros_like(self.b_decode)

        self._trained = False
        self._threshold = 0.0
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        """Z-score normalize using training statistics."""
        if self._mean is None or self._std is None:
            return x
        return (x - self._mean) / (self._std + 1e-8)

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass returning hidden activations and reconstruction."""
        hidden_pre = x @ self.w_encode + self.b_encode
        hidden = _sigmoid(hidden_pre)
        output = hidden @ self.w_decode + self.b_decode
        return hidden, hidden_pre, output

    def fit(
        self,
        x_train: np.ndarray,
        epochs: int = 100,
        threshold_percentile: float = 95.0,
    ) -> list[float]:
        """Train the autoencoder on normal traffic data.

        Parameters
        ----------
        x_train : np.ndarray
            Training data of shape (n_samples, n_features).
        epochs : int
            Number of training epochs.
        threshold_percentile : float
            Percentile of training reconstruction errors to set as
            the anomaly threshold.

        Returns
        -------
        list[float]
            Loss per epoch.
        """
        self._mean = np.mean(x_train, axis=0)
        self._std = np.std(x_train, axis=0)
        x_norm = self._normalize(x_train)

        n_samples = x_norm.shape[0]
        losses: list[float] = []

        for _ in range(epochs):
            hidden, _hidden_pre, output = self._forward(x_norm)

            error = output - x_norm
            loss = float(np.mean(error ** 2))
            losses.append(loss)

            # Backpropagation
            d_output = (2.0 / n_samples) * error
            dw_dec = hidden.T @ d_output
            db_dec = np.sum(d_output, axis=0)

            d_hidden = d_output @ self.w_decode.T
            d_hidden_pre = d_hidden * _sigmoid_derivative(hidden)
            dw_enc = x_norm.T @ d_hidden_pre
            db_enc = np.sum(d_hidden_pre, axis=0)

            # Momentum update
            self._vw_dec = self.momentum * self._vw_dec - self.learning_rate * dw_dec
            self._vb_dec = self.momentum * self._vb_dec - self.learning_rate * db_dec
            self._vw_enc = self.momentum * self._vw_enc - self.learning_rate * dw_enc
            self._vb_enc = self.momentum * self._vb_enc - self.learning_rate * db_enc

            self.w_decode += self._vw_dec
            self.b_decode += self._vb_dec
            self.w_encode += self._vw_enc
            self.b_encode += self._vb_enc

        # Set anomaly threshold from training reconstruction errors
        _, _, train_output = self._forward(x_norm)
        train_errors = np.mean((train_output - x_norm) ** 2, axis=1)
        self._threshold = float(np.percentile(train_errors, threshold_percentile))
        self._trained = True

        return losses

    @property
    def threshold(self) -> float:
        """Current anomaly detection threshold."""
        return self._threshold

    @property
    def is_trained(self) -> bool:
        """Whether the model has been trained."""
        return self._trained

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return reconstruction of input."""
        x_norm = self._normalize(x)
        _, _, output = self._forward(x_norm)
        if self._mean is not None and self._std is not None:
            return output * (self._std + 1e-8) + self._mean
        return output

    def score(self, x: np.ndarray) -> np.ndarray:
        """Return per-sample reconstruction error."""
        x_norm = self._normalize(x)
        _, _, output = self._forward(x_norm)
        return np.mean((output - x_norm) ** 2, axis=1)

    def detect(self, x: np.ndarray) -> np.ndarray:
        """Return boolean array indicating anomalous samples."""
        errors = self.score(x)
        return errors > self._threshold

    def score_features(self, x: np.ndarray) -> np.ndarray:
        """Return per-feature reconstruction error for each sample."""
        x_norm = self._normalize(x)
        _, _, output = self._forward(x_norm)
        return (output - x_norm) ** 2


class AnomalyDetector:
    """High-level anomaly detection interface for network metrics.

    Wraps the autoencoder with feature naming, device tracking,
    and structured anomaly score output.

    Parameters
    ----------
    feature_names : list[str]
        Names of the metric features (e.g., "cpu_pct", "mem_pct").
    hidden_size : int
        Autoencoder bottleneck size.
    """

    def __init__(
        self,
        feature_names: list[str],
        hidden_size: int = 8,
        seed: int = 42,
    ) -> None:
        self.feature_names = feature_names
        self._autoencoder = Autoencoder(
            n_features=len(feature_names),
            hidden_size=hidden_size,
            seed=seed,
        )

    def train(
        self,
        data: np.ndarray,
        epochs: int = 100,
        threshold_percentile: float = 95.0,
    ) -> list[float]:
        """Train on normal metric data. Returns loss history."""
        return self._autoencoder.fit(data, epochs, threshold_percentile)

    def detect_anomalies(
        self,
        data: np.ndarray,
        device_names: list[str],
    ) -> list[AnomalyScore]:
        """Score each device observation and return anomaly results."""
        errors = self._autoencoder.score(data)
        is_anomalous = self._autoencoder.detect(data)
        feature_errors = self._autoencoder.score_features(data)

        results: list[AnomalyScore] = []
        for i, device_name in enumerate(device_names):
            feat_err = {
                self.feature_names[j]: float(feature_errors[i, j])
                for j in range(len(self.feature_names))
            }
            results.append(
                AnomalyScore(
                    device_name=device_name,
                    reconstruction_error=float(errors[i]),
                    threshold=self._autoencoder.threshold,
                    is_anomalous=bool(is_anomalous[i]),
                    feature_errors=feat_err,
                )
            )
        return results

    @property
    def is_trained(self) -> bool:
        """Whether the underlying model has been trained."""
        return self._autoencoder.is_trained
