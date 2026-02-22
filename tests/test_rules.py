"""Tests for the symbolic rule engine."""

from neurosymbolic_network_rca.rules import (
    Fact,
    FactType,
    Rule,
    RuleEngine,
    WorkingMemory,
)


class TestWorkingMemory:
    """Fact storage and retrieval."""

    def test_assert_new_fact(self) -> None:
        mem = WorkingMemory()
        fact = Fact(FactType.ANOMALY, "rtr-1", {"severity": 0.8})
        assert mem.assert_fact(fact) is True
        assert len(mem.facts) == 1

    def test_deduplicate_facts(self) -> None:
        mem = WorkingMemory()
        fact1 = Fact(FactType.ANOMALY, "rtr-1", {"severity": 0.8})
        fact2 = Fact(FactType.ANOMALY, "rtr-1", {"severity": 0.8})
        mem.assert_fact(fact1)
        assert mem.assert_fact(fact2) is False
        assert len(mem.facts) == 1

    def test_get_facts_by_type(self) -> None:
        mem = WorkingMemory()
        mem.assert_fact(Fact(FactType.ANOMALY, "rtr-1"))
        mem.assert_fact(Fact(FactType.DEVICE_DOWN, "sw-1"))
        mem.assert_fact(Fact(FactType.ANOMALY, "rtr-2"))
        anomalies = mem.get_facts(FactType.ANOMALY)
        assert len(anomalies) == 2

    def test_has_fact(self) -> None:
        mem = WorkingMemory()
        mem.assert_fact(Fact(FactType.DEVICE_DOWN, "rtr-1"))
        assert mem.has_fact(FactType.DEVICE_DOWN, "rtr-1")
        assert not mem.has_fact(FactType.DEVICE_DOWN, "rtr-2")


class TestRuleEngine:
    """Forward-chaining inference."""

    def test_simple_rule_fires(self) -> None:
        engine = RuleEngine()

        def condition(mem: WorkingMemory) -> list[list[Fact]]:
            downs = mem.get_facts(FactType.DEVICE_DOWN)
            return [[d] for d in downs]

        def action(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
            device = matched[0].entity
            return [Fact(
                FactType.ROOT_CAUSE,
                device,
                {"cause": "device_failure"},
                source="test_rule",
            )]

        engine.add_rule(Rule("test_rule", "Test rule", condition, action))
        engine.assert_fact(Fact(FactType.DEVICE_DOWN, "rtr-1"))

        firings = engine.infer()
        assert len(firings) == 1
        assert firings[0].rule_name == "test_rule"

        root_causes = engine.get_root_causes()
        assert len(root_causes) == 1
        assert root_causes[0].entity == "rtr-1"

    def test_chain_forward(self) -> None:
        """Test that rules chain: A -> B -> C."""
        engine = RuleEngine()

        def rule1_cond(mem: WorkingMemory) -> list[list[Fact]]:
            return [[f] for f in mem.get_facts(FactType.ANOMALY)]

        def rule1_act(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
            return [Fact(FactType.CORRELATION, matched[0].entity, {"step": 1})]

        def rule2_cond(mem: WorkingMemory) -> list[list[Fact]]:
            return [[f] for f in mem.get_facts(FactType.CORRELATION)]

        def rule2_act(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
            return [Fact(FactType.ROOT_CAUSE, matched[0].entity, {"step": 2})]

        engine.add_rule(Rule("step1", "First step", rule1_cond, rule1_act))
        engine.add_rule(Rule("step2", "Second step", rule2_cond, rule2_act))
        engine.assert_fact(Fact(FactType.ANOMALY, "test-device"))

        firings = engine.infer()
        assert len(firings) == 2
        assert engine.get_root_causes()[0].entity == "test-device"

    def test_fixpoint_terminates(self) -> None:
        """Engine should stop when no new facts are produced."""
        engine = RuleEngine()

        def always_match(mem: WorkingMemory) -> list[list[Fact]]:
            return [[f] for f in mem.get_facts(FactType.ANOMALY)]

        def produce_same(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
            return [Fact(FactType.ROOT_CAUSE, "fixed", {"always": "same"})]

        engine.add_rule(Rule("loop_safe", "Dedup test", always_match, produce_same))
        engine.assert_fact(Fact(FactType.ANOMALY, "trigger"))

        firings = engine.infer(max_cycles=100)
        # Should fire once then stop (deduplication)
        assert len(firings) == 1
