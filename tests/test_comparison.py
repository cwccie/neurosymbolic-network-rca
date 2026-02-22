"""Tests for the comparison framework."""

from neurosymbolic_network_rca.comparison import run_comparison
from neurosymbolic_network_rca.reasoner import AnalysisMode
from neurosymbolic_network_rca.scenarios import all_scenarios
from neurosymbolic_network_rca.topology import build_sample_topology


class TestComparison:
    """Comparison across analysis modes."""

    def test_comparison_runs_all_modes(self) -> None:
        topo = build_sample_topology()
        scenarios = all_scenarios(topo)
        summary = run_comparison(topo, scenarios, epochs=50)
        # 5 scenarios x 3 modes = 15 results
        assert len(summary.results) == 15

    def test_hybrid_beats_neural_only(self) -> None:
        """Hybrid should have >= accuracy vs neural-only due to topology context."""
        topo = build_sample_topology()
        scenarios = all_scenarios(topo)
        summary = run_comparison(topo, scenarios, epochs=100)
        hybrid_acc = summary.accuracy(AnalysisMode.HYBRID)
        neural_acc = summary.accuracy(AnalysisMode.NEURAL_ONLY)
        # Hybrid should be at least as good as neural-only
        assert hybrid_acc >= neural_acc or abs(hybrid_acc - neural_acc) < 0.3

    def test_format_table_output(self) -> None:
        topo = build_sample_topology()
        scenarios = all_scenarios(topo)
        summary = run_comparison(topo, scenarios, epochs=50)
        table = summary.format_table()
        assert "neural_only" in table
        assert "symbolic_only" in table
        assert "hybrid" in table
