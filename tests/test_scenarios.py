"""Tests for the simulated failure scenarios."""

from neurosymbolic_network_rca.scenarios import (
    all_scenarios,
    create_congestion_scenario,
    create_device_failure_scenario,
    create_link_failure_scenario,
    create_misconfiguration_scenario,
    create_routing_loop_scenario,
)
from neurosymbolic_network_rca.topology import build_sample_topology


class TestScenarios:
    """Verify scenario data generation."""

    def test_all_scenarios_count(self) -> None:
        topo = build_sample_topology()
        scenarios = all_scenarios(topo)
        assert len(scenarios) == 5

    def test_link_failure_data_shape(self) -> None:
        topo = build_sample_topology()
        sc = create_link_failure_scenario(topo)
        n_devices = len(topo.devices)
        assert sc.normal_data.shape[1] == 8  # 8 features
        assert sc.failure_data.shape == (n_devices, 8)

    def test_device_failure_has_ground_truth(self) -> None:
        topo = build_sample_topology()
        sc = create_device_failure_scenario(topo)
        assert sc.ground_truth_root_cause == "core-rtr-2"
        assert "core-rtr-2" in sc.ground_truth_affected

    def test_misconfiguration_isolated(self) -> None:
        topo = build_sample_topology()
        sc = create_misconfiguration_scenario(topo)
        assert len(sc.ground_truth_affected) == 1
        assert sc.ground_truth_affected[0] == "acc-sw-2"

    def test_congestion_has_facts(self) -> None:
        topo = build_sample_topology()
        sc = create_congestion_scenario(topo)
        assert len(sc.additional_facts) >= 2

    def test_routing_loop_path(self) -> None:
        topo = build_sample_topology()
        sc = create_routing_loop_scenario(topo)
        loop_fact = sc.additional_facts[0]
        loop_path = loop_fact.attributes.get("loop_path", [])
        assert len(loop_path) == 4
        assert loop_path[0] == loop_path[-1]  # loop returns to start

    def test_scenario_device_names_sorted(self) -> None:
        topo = build_sample_topology()
        sc = create_link_failure_scenario(topo)
        assert sc.device_names == sorted(sc.device_names)
