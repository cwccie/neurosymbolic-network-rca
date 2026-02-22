"""Tests for the network knowledge base rules."""

from neurosymbolic_network_rca.knowledge import build_network_rules
from neurosymbolic_network_rca.rules import Fact, FactType, RuleEngine
from neurosymbolic_network_rca.topology import build_sample_topology


class TestNetworkRules:
    """Domain-specific rule behavior."""

    def _make_engine(self) -> RuleEngine:
        topo = build_sample_topology()
        engine = RuleEngine()
        for rule in build_network_rules(topo):
            engine.add_rule(rule)
        return engine

    def test_upstream_propagation(self) -> None:
        engine = self._make_engine()
        engine.assert_fact(Fact(FactType.DEVICE_DOWN, "core-rtr-1"))
        engine.assert_fact(Fact(FactType.ANOMALY, "dist-sw-1"))
        engine.infer()
        rcs = engine.get_root_causes()
        causes = [rc.attributes.get("cause") for rc in rcs]
        assert "upstream_device_failure" in causes

    def test_link_failure_rule(self) -> None:
        engine = self._make_engine()
        engine.assert_fact(Fact(
            FactType.LINK_DOWN,
            "core-rtr-1<->dist-sw-1",
            {"source": "core-rtr-1", "target": "dist-sw-1"},
        ))
        engine.assert_fact(Fact(FactType.ANOMALY, "core-rtr-1"))
        engine.assert_fact(Fact(FactType.ANOMALY, "dist-sw-1"))
        engine.infer()
        rcs = engine.get_root_causes()
        causes = [rc.attributes.get("cause") for rc in rcs]
        assert "link_failure" in causes

    def test_bgp_convergence_rule(self) -> None:
        engine = self._make_engine()
        engine.assert_fact(Fact(
            FactType.PROTOCOL_FLAP, "core-rtr-1", {"protocol": "bgp"}
        ))
        engine.assert_fact(Fact(FactType.ANOMALY, "core-rtr-2"))
        engine.infer()
        rcs = engine.get_root_causes()
        causes = [rc.attributes.get("cause") for rc in rcs]
        assert "bgp_convergence" in causes

    def test_congestion_rule(self) -> None:
        engine = self._make_engine()
        engine.assert_fact(Fact(
            FactType.HIGH_UTILIZATION, "dist-sw-1", {"utilization_pct": 95}
        ))
        engine.assert_fact(Fact(
            FactType.PACKET_LOSS, "dist-sw-1", {"loss_pct": 3.5}
        ))
        engine.infer()
        rcs = engine.get_root_causes()
        causes = [rc.attributes.get("cause") for rc in rcs]
        assert "congestion" in causes

    def test_routing_loop_rule(self) -> None:
        engine = self._make_engine()
        engine.assert_fact(Fact(
            FactType.ROUTING_LOOP,
            "core-rtr-1",
            {"loop_path": ["core-rtr-1", "dist-sw-1", "dist-sw-2", "core-rtr-1"]},
        ))
        engine.assert_fact(Fact(FactType.ANOMALY, "core-rtr-1"))
        engine.infer()
        rcs = engine.get_root_causes()
        causes = [rc.attributes.get("cause") for rc in rcs]
        assert "routing_loop" in causes

    def test_rule_count(self) -> None:
        topo = build_sample_topology()
        rules = build_network_rules(topo)
        assert len(rules) == 9
