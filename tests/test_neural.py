"""Tests for the neural anomaly detection module."""

import numpy as np

from neurosymbolic_network_rca.neural import AnomalyDetector, AnomalyScore, Autoencoder


class TestAutoencoder:
    """Autoencoder training and inference."""

    def test_fit_reduces_loss(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, (100, 4))
        ae = Autoencoder(n_features=4, hidden_size=2, seed=42)
        losses = ae.fit(data, epochs=50)
        assert losses[-1] < losses[0], "Loss should decrease during training"

    def test_threshold_set_after_training(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, (100, 4))
        ae = Autoencoder(n_features=4, seed=42)
        ae.fit(data, epochs=20)
        assert ae.threshold > 0
        assert ae.is_trained

    def test_detect_flags_outliers(self) -> None:
        rng = np.random.default_rng(42)
        normal = rng.normal(0, 1, (200, 4))
        ae = Autoencoder(n_features=4, hidden_size=2, seed=42)
        ae.fit(normal, epochs=100, threshold_percentile=90.0)

        outlier = np.array([[50.0, -50.0, 50.0, -50.0]])
        assert ae.detect(outlier)[0], "Extreme outlier should be detected"

    def test_score_features_shape(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, (50, 6))
        ae = Autoencoder(n_features=6, seed=42)
        ae.fit(data, epochs=10)
        feat_errors = ae.score_features(data[:5])
        assert feat_errors.shape == (5, 6)


class TestAnomalyDetector:
    """High-level anomaly detector interface."""

    def test_detect_anomalies_returns_scores(self) -> None:
        features = ["cpu", "mem", "latency", "loss"]
        detector = AnomalyDetector(feature_names=features, seed=42)
        rng = np.random.default_rng(42)
        normal = rng.normal(50, 10, (100, 4))
        detector.train(normal, epochs=50)

        test_data = rng.normal(50, 10, (3, 4))
        results = detector.detect_anomalies(test_data, ["dev1", "dev2", "dev3"])
        assert len(results) == 3
        assert all(isinstance(r, AnomalyScore) for r in results)

    def test_anomaly_score_severity(self) -> None:
        score = AnomalyScore(
            device_name="test",
            reconstruction_error=0.5,
            threshold=0.1,
            is_anomalous=True,
        )
        assert score.severity > 0

    def test_normal_score_zero_severity(self) -> None:
        score = AnomalyScore(
            device_name="test",
            reconstruction_error=0.05,
            threshold=0.1,
            is_anomalous=False,
        )
        assert score.severity == 0.0
