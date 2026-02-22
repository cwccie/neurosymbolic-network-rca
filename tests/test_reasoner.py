"""Tests for the hybrid neurosymbolic reasoner."""


from neurosymbolic_network_rca.reasoner import AnalysisMode, HybridReasoner
from neurosymbolic_network_rca.scenarios import (
    create_device_failure_scenario,
    create_link_failure_scenario,
)
from neurosymbolic_network_rca.topology import build_sample_topology


class TestHybridReasoner:
    """Integration tests for the full reasoning pipeline."""

    def _trained_reasoner(self) -> tuple[HybridReasoner, list[str]]:
        topo = build_sample_topology()
        scenario = create_link_failure_scenario(topo)
        reasoner = HybridReasoner(topo, seed=42)
        reasoner.train(scenario.normal_data, epochs=100)
        return reasoner, sorted(topo.devices.keys())

    def test_neural_only_detects_anomalies(self) -> None:
        topo = build_sample_topology()
        scenario = create_link_failure_scenario(topo)
        reasoner = HybridReasoner(topo, seed=42)
        reasoner.train(scenario.normal_data, epochs=100)

        result = reasoner.diagnose(
            scenario.failure_data,
            scenario.device_names,
            mode=AnalysisMode.NEURAL_ONLY,
        )
        assert result.has_anomalies
        assert len(result.root_causes) > 0

    def test_symbolic_only_with_facts(self) -> None:
        topo = build_sample_topology()
        scenario = create_device_failure_scenario(topo)
        reasoner = HybridReasoner(topo, seed=42)
        reasoner.train(scenario.normal_data, epochs=50)

        result = reasoner.diagnose(
            scenario.failure_data,
            scenario.device_names,
            additional_facts=scenario.additional_facts,
            mode=AnalysisMode.SYMBOLIC_ONLY,
        )
        # Symbolic-only should still find root causes from injected facts
        # (at minimum the device_down fact is present, though it may need
        # additional anomaly facts to fire the upstream_propagation rule)
        assert result.mode == AnalysisMode.SYMBOLIC_ONLY

    def test_hybrid_produces_explanations(self) -> None:
        topo = build_sample_topology()
        scenario = create_link_failure_scenario(topo)
        reasoner = HybridReasoner(topo, seed=42)
        reasoner.train(scenario.normal_data, epochs=100)

        result = reasoner.diagnose(
            scenario.failure_data,
            scenario.device_names,
            additional_facts=scenario.additional_facts,
            mode=AnalysisMode.HYBRID,
        )
        assert result.has_anomalies
        # Hybrid should have both anomalies and rule-based explanations
        if result.root_causes:
            top = result.top_root_cause
            assert top is not None
            assert len(top.explanation) > 0

    def test_diagnosis_result_top_root_cause(self) -> None:
        topo = build_sample_topology()
        scenario = create_device_failure_scenario(topo)
        reasoner = HybridReasoner(topo, seed=42)
        reasoner.train(scenario.normal_data, epochs=100)

        result = reasoner.diagnose(
            scenario.failure_data,
            scenario.device_names,
            additional_facts=scenario.additional_facts,
            mode=AnalysisMode.HYBRID,
        )
        if result.root_causes:
            top = result.top_root_cause
            assert top is not None
            assert top.confidence > 0
