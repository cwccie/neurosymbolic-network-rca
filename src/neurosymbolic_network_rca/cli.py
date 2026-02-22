"""Command-line interface for neurosymbolic network RCA.

Provides three commands:
- detect: Run neural anomaly detection on a scenario
- diagnose: Full hybrid RCA pipeline with explanations
- report: Comparison report across all modes and scenarios
"""

from __future__ import annotations

import json
import sys
from typing import TextIO

import click

from .comparison import run_comparison
from .reasoner import AnalysisMode, HybridReasoner
from .scenarios import all_scenarios
from .topology import build_sample_topology


def _write(stream: TextIO, text: str) -> None:
    """Write text to a stream."""
    stream.write(text + "\n")


@click.group()
@click.version_option(package_name="neurosymbolic-network-rca")
def cli() -> None:
    """Neurosymbolic Network Root Cause Analysis.

    Hybrid neural anomaly detection + symbolic topology rules
    for automated network root cause diagnosis.
    """


@cli.command()
@click.option(
    "--scenario",
    type=click.Choice(
        ["link_failure", "device_failure", "misconfiguration", "congestion", "routing_loop"],
        case_sensitive=False,
    ),
    default="link_failure",
    help="Failure scenario to simulate.",
)
@click.option("--epochs", default=200, help="Training epochs for the autoencoder.")
@click.option("--json-output", is_flag=True, help="Output results as JSON.")
def detect(scenario: str, epochs: int, json_output: bool) -> None:
    """Run neural anomaly detection on a simulated scenario."""
    topology = build_sample_topology()
    scenarios = {s.name: s for s in all_scenarios(topology)}

    if scenario not in scenarios:
        click.echo(f"Unknown scenario: {scenario}", err=True)
        sys.exit(1)

    sc = scenarios[scenario]
    reasoner = HybridReasoner(topology)
    reasoner.train(sc.normal_data, epochs=epochs)

    result = reasoner.diagnose(
        sc.failure_data,
        sc.device_names,
        mode=AnalysisMode.NEURAL_ONLY,
    )

    if json_output:
        output = {
            "scenario": sc.name,
            "mode": "neural_only",
            "anomalies": [
                {
                    "device": a.device_name,
                    "is_anomalous": a.is_anomalous,
                    "reconstruction_error": round(a.reconstruction_error, 6),
                    "threshold": round(a.threshold, 6),
                    "severity": round(a.severity, 4),
                }
                for a in result.anomalies
            ],
        }
        click.echo(json.dumps(output, indent=2))
    else:
        _write(sys.stdout, f"Scenario: {sc.description}")
        _write(sys.stdout, f"Devices:  {sc.n_devices}")
        _write(sys.stdout, "")
        _write(sys.stdout, "Anomaly Detection Results:")
        _write(sys.stdout, "-" * 60)
        for a in result.anomalies:
            status = "ANOMALOUS" if a.is_anomalous else "normal"
            _write(
                sys.stdout,
                f"  {a.device_name:<16} [{status:>9}]  "
                f"error={a.reconstruction_error:.4f}  "
                f"threshold={a.threshold:.4f}",
            )


@cli.command()
@click.option(
    "--scenario",
    type=click.Choice(
        ["link_failure", "device_failure", "misconfiguration", "congestion", "routing_loop"],
        case_sensitive=False,
    ),
    default="link_failure",
    help="Failure scenario to simulate.",
)
@click.option("--epochs", default=200, help="Training epochs for the autoencoder.")
@click.option("--json-output", is_flag=True, help="Output results as JSON.")
def diagnose(scenario: str, epochs: int, json_output: bool) -> None:
    """Run full hybrid neurosymbolic RCA on a simulated scenario."""
    topology = build_sample_topology()
    scenarios = {s.name: s for s in all_scenarios(topology)}

    if scenario not in scenarios:
        click.echo(f"Unknown scenario: {scenario}", err=True)
        sys.exit(1)

    sc = scenarios[scenario]
    reasoner = HybridReasoner(topology)
    reasoner.train(sc.normal_data, epochs=epochs)

    result = reasoner.diagnose(
        sc.failure_data,
        sc.device_names,
        additional_facts=sc.additional_facts,
        mode=AnalysisMode.HYBRID,
    )

    if json_output:
        output = {
            "scenario": sc.name,
            "mode": "hybrid",
            "anomalies_detected": sum(1 for a in result.anomalies if a.is_anomalous),
            "root_causes": [
                {
                    "entity": rc.entity,
                    "cause_type": rc.cause_type,
                    "confidence": round(rc.confidence, 4),
                    "explanation": rc.explanation,
                }
                for rc in result.root_causes
            ],
            "explanation_chain": result.explanation_chain,
        }
        click.echo(json.dumps(output, indent=2))
    else:
        _write(sys.stdout, f"Scenario: {sc.description}")
        _write(sys.stdout, "Mode:     Hybrid (Neural + Symbolic)")
        _write(sys.stdout, "")

        n_anomalous = sum(1 for a in result.anomalies if a.is_anomalous)
        _write(sys.stdout, f"Neural Stage: {n_anomalous}/{len(result.anomalies)} devices anomalous")
        _write(sys.stdout, "")

        _write(sys.stdout, "Root Cause Analysis:")
        _write(sys.stdout, "-" * 60)
        for i, rc in enumerate(result.root_causes, 1):
            _write(sys.stdout, f"  [{i}] {rc.entity}")
            _write(sys.stdout, f"      Type:       {rc.cause_type}")
            _write(sys.stdout, f"      Confidence: {rc.confidence:.2f}")
            _write(sys.stdout, f"      Explanation: {rc.explanation}")
            _write(sys.stdout, "")

        if result.explanation_chain:
            _write(sys.stdout, "Inference Chain:")
            _write(sys.stdout, "-" * 60)
            for step in result.explanation_chain:
                _write(sys.stdout, f"  -> {step}")


@cli.command()
@click.option("--epochs", default=200, help="Training epochs for the autoencoder.")
@click.option("--json-output", is_flag=True, help="Output results as JSON.")
def report(epochs: int, json_output: bool) -> None:
    """Run comparison across all modes and scenarios."""
    topology = build_sample_topology()
    scenarios = all_scenarios(topology)

    summary = run_comparison(topology, scenarios, epochs=epochs)

    if json_output:
        output = {
            "comparison": {
                mode.value: {
                    "accuracy": round(summary.accuracy(mode), 4),
                    "detection_rate": round(summary.detection_rate(mode), 4),
                    "avg_confidence": round(summary.avg_confidence(mode), 4),
                    "avg_explanation_depth": round(summary.avg_explanation_depth(mode), 2),
                }
                for mode in AnalysisMode
            },
            "per_scenario": [
                {
                    "scenario": r.scenario_name,
                    "mode": r.mode.value,
                    "detected": r.detected_anomaly,
                    "correct": r.correct_root_cause,
                    "root_cause": r.root_cause_entity,
                    "confidence": round(r.confidence, 4),
                }
                for r in summary.results
            ],
        }
        click.echo(json.dumps(output, indent=2))
    else:
        _write(sys.stdout, "Neurosymbolic Network RCA -- Comparison Report")
        _write(sys.stdout, "=" * 62)
        _write(sys.stdout, "")
        _write(sys.stdout, summary.format_table())
        _write(sys.stdout, "")

        _write(sys.stdout, "Per-Scenario Results:")
        _write(sys.stdout, "-" * 62)
        current_scenario = ""
        for r in summary.results:
            if r.scenario_name != current_scenario:
                current_scenario = r.scenario_name
                _write(sys.stdout, "")
                _write(sys.stdout, f"  {current_scenario}:")
            status = "CORRECT" if r.correct_root_cause else "MISSED"
            _write(
                sys.stdout,
                f"    {r.mode.value:<16} [{status:>7}]  "
                f"rc={r.root_cause_entity or 'none':<28} "
                f"conf={r.confidence:.2f}",
            )
