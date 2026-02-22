"""Comparison framework: neural-only vs symbolic-only vs hybrid.

Evaluates each analysis mode across all failure scenarios and
computes accuracy, explanation quality, and diagnostic coverage
metrics. Produces structured results for reporting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .reasoner import AnalysisMode, DiagnosisResult, HybridReasoner
from .scenarios import Scenario
from .topology import Topology


@dataclass
class ModeResult:
    """Evaluation result for a single mode on a single scenario."""

    scenario_name: str
    mode: AnalysisMode
    detected_anomaly: bool
    correct_root_cause: bool
    root_cause_entity: str
    confidence: float
    has_explanation: bool
    explanation_depth: int
    diagnosis: DiagnosisResult


@dataclass
class ComparisonSummary:
    """Aggregated comparison across all scenarios and modes."""

    results: list[ModeResult] = field(default_factory=list)

    def accuracy(self, mode: AnalysisMode) -> float:
        """Fraction of scenarios where root cause was correctly identified."""
        mode_results = [r for r in self.results if r.mode == mode]
        if not mode_results:
            return 0.0
        correct = sum(1 for r in mode_results if r.correct_root_cause)
        return correct / len(mode_results)

    def detection_rate(self, mode: AnalysisMode) -> float:
        """Fraction of scenarios where any anomaly was detected."""
        mode_results = [r for r in self.results if r.mode == mode]
        if not mode_results:
            return 0.0
        detected = sum(1 for r in mode_results if r.detected_anomaly)
        return detected / len(mode_results)

    def avg_confidence(self, mode: AnalysisMode) -> float:
        """Average confidence of top root cause across scenarios."""
        mode_results = [r for r in self.results if r.mode == mode]
        if not mode_results:
            return 0.0
        confs = [r.confidence for r in mode_results if r.confidence > 0]
        return sum(confs) / len(confs) if confs else 0.0

    def avg_explanation_depth(self, mode: AnalysisMode) -> float:
        """Average number of rule firings in explanations."""
        mode_results = [r for r in self.results if r.mode == mode]
        if not mode_results:
            return 0.0
        depths = [r.explanation_depth for r in mode_results]
        return sum(depths) / len(depths)

    def format_table(self) -> str:
        """Format comparison as a text table."""
        lines: list[str] = []
        header = f"{'Mode':<16} {'Accuracy':>10} {'Detection':>10} {'Confidence':>12} {'Expl Depth':>12}"
        lines.append(header)
        lines.append("-" * len(header))

        for mode in AnalysisMode:
            acc = self.accuracy(mode)
            det = self.detection_rate(mode)
            conf = self.avg_confidence(mode)
            depth = self.avg_explanation_depth(mode)
            lines.append(
                f"{mode.value:<16} {acc:>10.1%} {det:>10.1%} {conf:>12.3f} {depth:>12.1f}"
            )

        return "\n".join(lines)


def run_comparison(
    topology: Topology,
    scenarios: list[Scenario],
    epochs: int = 200,
    seed: int = 42,
) -> ComparisonSummary:
    """Run all three analysis modes on all scenarios.

    Parameters
    ----------
    topology : Topology
        Network topology graph.
    scenarios : list[Scenario]
        Failure scenarios to evaluate.
    epochs : int
        Training epochs for the neural component.
    seed : int
        Random seed.

    Returns
    -------
    ComparisonSummary
        Aggregated evaluation results.
    """
    summary = ComparisonSummary()

    for scenario in scenarios:
        for mode in AnalysisMode:
            reasoner = HybridReasoner(topology, seed=seed)
            reasoner.train(scenario.normal_data, epochs=epochs)

            diagnosis = reasoner.diagnose(
                scenario.failure_data,
                scenario.device_names,
                additional_facts=scenario.additional_facts,
                mode=mode,
            )

            detected = diagnosis.has_anomalies or len(diagnosis.root_causes) > 0
            top_rc = diagnosis.top_root_cause

            correct = False
            rc_entity = ""
            confidence = 0.0

            if top_rc:
                rc_entity = top_rc.entity
                confidence = top_rc.confidence
                # Check if root cause matches ground truth
                if rc_entity == scenario.ground_truth_root_cause:
                    correct = True
                elif rc_entity in scenario.ground_truth_affected:
                    correct = True

            has_explanation = bool(diagnosis.explanation_chain)
            explanation_depth = len(diagnosis.rule_firings)

            summary.results.append(ModeResult(
                scenario_name=scenario.name,
                mode=mode,
                detected_anomaly=detected,
                correct_root_cause=correct,
                root_cause_entity=rc_entity,
                confidence=confidence,
                has_explanation=has_explanation,
                explanation_depth=explanation_depth,
                diagnosis=diagnosis,
            ))

    return summary
