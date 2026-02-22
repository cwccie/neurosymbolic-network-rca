"""Hybrid neurosymbolic reasoner.

Orchestrates the neural anomaly detector and symbolic rule engine
into a unified root cause analysis pipeline:

1. Neural stage: detect WHAT is anomalous from raw metrics
2. Symbolic stage: explain WHY using topology context and domain rules
3. Synthesis: rank root causes by confidence and produce explanations

The reasoner also supports comparison modes to evaluate neural-only,
symbolic-only, and hybrid approaches independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .knowledge import build_network_rules
from .neural import AnomalyDetector, AnomalyScore
from .rules import Fact, FactType, RuleEngine, RuleFiring
from .topology import Topology


class AnalysisMode(Enum):
    """Which reasoning components to use."""

    NEURAL_ONLY = "neural_only"
    SYMBOLIC_ONLY = "symbolic_only"
    HYBRID = "hybrid"


@dataclass
class RootCause:
    """A diagnosed root cause with explanation."""

    entity: str
    cause_type: str
    confidence: float
    explanation: str
    supporting_anomalies: list[str] = field(default_factory=list)
    rule_chain: list[str] = field(default_factory=list)


@dataclass
class DiagnosisResult:
    """Complete diagnosis output from the reasoner."""

    mode: AnalysisMode
    anomalies: list[AnomalyScore]
    root_causes: list[RootCause]
    rule_firings: list[RuleFiring]
    explanation_chain: list[str]

    @property
    def has_anomalies(self) -> bool:
        """Whether any anomalies were detected."""
        return any(a.is_anomalous for a in self.anomalies)

    @property
    def top_root_cause(self) -> RootCause | None:
        """Highest confidence root cause, or None."""
        if not self.root_causes:
            return None
        return max(self.root_causes, key=lambda rc: rc.confidence)


class HybridReasoner:
    """Neurosymbolic root cause analysis engine.

    Combines neural anomaly detection with symbolic forward-chaining
    inference over network topology rules.

    Parameters
    ----------
    topology : Topology
        The network topology graph.
    feature_names : list[str]
        Names of metric features for the neural detector.
    hidden_size : int
        Autoencoder bottleneck size.
    seed : int
        Random seed for the neural component.
    """

    FEATURE_NAMES: list[str] = [
        "cpu_pct",
        "mem_pct",
        "interface_util_pct",
        "packet_loss_pct",
        "latency_ms",
        "error_rate",
        "jitter_ms",
        "throughput_mbps",
    ]

    def __init__(
        self,
        topology: Topology,
        feature_names: list[str] | None = None,
        hidden_size: int = 8,
        seed: int = 42,
    ) -> None:
        self.topology = topology
        self.feature_names = feature_names or self.FEATURE_NAMES

        self._detector = AnomalyDetector(
            feature_names=self.feature_names,
            hidden_size=hidden_size,
            seed=seed,
        )
        self._engine = RuleEngine()
        self._rules_loaded = False

    def train(
        self,
        normal_data: np.ndarray,
        epochs: int = 200,
        threshold_percentile: float = 95.0,
    ) -> list[float]:
        """Train the neural anomaly detector on normal metric data.

        Parameters
        ----------
        normal_data : np.ndarray
            Array of shape (n_samples, n_features) representing
            normal network operation.
        epochs : int
            Training epochs.
        threshold_percentile : float
            Percentile for anomaly threshold.

        Returns
        -------
        list[float]
            Training loss per epoch.
        """
        return self._detector.train(normal_data, epochs, threshold_percentile)

    def _load_rules(self) -> None:
        """Load network domain rules into the engine."""
        if not self._rules_loaded:
            rules = build_network_rules(self.topology)
            for rule in rules:
                self._engine.add_rule(rule)
            self._rules_loaded = True

    def _inject_anomalies_as_facts(self, anomalies: list[AnomalyScore]) -> None:
        """Convert neural anomaly scores into symbolic facts."""
        for anomaly in anomalies:
            if not anomaly.is_anomalous:
                continue
            self._engine.assert_fact(Fact(
                FactType.ANOMALY,
                anomaly.device_name,
                {
                    "reconstruction_error": anomaly.reconstruction_error,
                    "severity": anomaly.severity,
                    "top_features": sorted(
                        anomaly.feature_errors.items(),
                        key=lambda x: -x[1],
                    )[:3],
                },
                confidence=min(1.0, 0.5 + anomaly.severity * 0.5),
                source="neural_detector",
            ))

            # Infer specific fact types from feature errors
            if anomaly.feature_errors.get("packet_loss_pct", 0) > 0.5:
                self._engine.assert_fact(Fact(
                    FactType.PACKET_LOSS,
                    anomaly.device_name,
                    {"loss_pct": anomaly.feature_errors["packet_loss_pct"]},
                    confidence=0.8,
                    source="neural_detector",
                ))

            if anomaly.feature_errors.get("interface_util_pct", 0) > 0.5:
                self._engine.assert_fact(Fact(
                    FactType.HIGH_UTILIZATION,
                    anomaly.device_name,
                    {"utilization_pct": anomaly.feature_errors["interface_util_pct"]},
                    confidence=0.8,
                    source="neural_detector",
                ))

    def inject_facts(self, facts: list[Fact]) -> None:
        """Manually inject symbolic facts (e.g., from external monitors)."""
        for fact in facts:
            self._engine.assert_fact(fact)

    def diagnose(
        self,
        metric_data: np.ndarray,
        device_names: list[str],
        additional_facts: list[Fact] | None = None,
        mode: AnalysisMode = AnalysisMode.HYBRID,
    ) -> DiagnosisResult:
        """Run root cause analysis on current metric snapshot.

        Parameters
        ----------
        metric_data : np.ndarray
            Current metric readings, shape (n_devices, n_features).
        device_names : list[str]
            Device name for each row of metric_data.
        additional_facts : list[Fact] | None
            Extra symbolic facts from external sources.
        mode : AnalysisMode
            Which reasoning components to engage.

        Returns
        -------
        DiagnosisResult
            Complete diagnosis with anomalies, root causes, and explanations.
        """
        self._engine.reset()
        self._load_rules()

        # Neural stage
        anomalies: list[AnomalyScore] = []
        if mode in (AnalysisMode.NEURAL_ONLY, AnalysisMode.HYBRID):
            anomalies = self._detector.detect_anomalies(metric_data, device_names)

        # Inject neural findings as symbolic facts
        if mode == AnalysisMode.HYBRID:
            self._inject_anomalies_as_facts(anomalies)

        # Inject additional facts
        if additional_facts:
            for fact in additional_facts:
                self._engine.assert_fact(fact)

        # Symbolic stage
        firings: list[RuleFiring] = []
        if mode in (AnalysisMode.SYMBOLIC_ONLY, AnalysisMode.HYBRID):
            firings = self._engine.infer()

        # Build root causes
        root_causes: list[RootCause] = []

        if mode == AnalysisMode.NEURAL_ONLY:
            # Neural-only: anomalies are root causes (no explanation)
            for anomaly in anomalies:
                if anomaly.is_anomalous:
                    top_features = sorted(
                        anomaly.feature_errors.items(), key=lambda x: -x[1]
                    )[:3]
                    feat_str = ", ".join(f"{k}={v:.3f}" for k, v in top_features)
                    root_causes.append(RootCause(
                        entity=anomaly.device_name,
                        cause_type="anomaly_detected",
                        confidence=min(1.0, 0.5 + anomaly.severity * 0.5),
                        explanation=(
                            f"Anomaly detected on {anomaly.device_name} "
                            f"(error={anomaly.reconstruction_error:.4f}, "
                            f"threshold={anomaly.threshold:.4f}). "
                            f"Top deviating features: {feat_str}"
                        ),
                        supporting_anomalies=[anomaly.device_name],
                    ))
        else:
            # Symbolic or hybrid: use rule engine conclusions
            for rc_fact in self._engine.get_root_causes():
                supporting = []
                for anomaly in anomalies:
                    if anomaly.is_anomalous and anomaly.device_name == rc_fact.entity:
                        supporting.append(anomaly.device_name)
                    affected = rc_fact.attributes.get("affected", "")
                    if affected and anomaly.is_anomalous and anomaly.device_name == affected:
                        supporting.append(anomaly.device_name)

                root_causes.append(RootCause(
                    entity=rc_fact.entity,
                    cause_type=rc_fact.attributes.get("cause", "unknown"),
                    confidence=rc_fact.confidence,
                    explanation=rc_fact.attributes.get("explanation", ""),
                    supporting_anomalies=supporting,
                    rule_chain=[f.rule_name for f in firings],
                ))

        # Sort by confidence descending
        root_causes.sort(key=lambda rc: -rc.confidence)

        return DiagnosisResult(
            mode=mode,
            anomalies=anomalies,
            root_causes=root_causes,
            rule_firings=firings,
            explanation_chain=self._engine.get_explanation_chain(),
        )
