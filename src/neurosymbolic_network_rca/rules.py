"""Symbolic rule engine for network root cause analysis.

Implements a forward-chaining inference engine that applies
topology-aware rules to detected anomalies. Rules encode
domain knowledge about failure patterns, protocol behavior,
and network architecture dependencies.

Each rule is a condition-action pair:
- Condition: predicate over the current fact set
- Action: new facts or root cause conclusions to assert
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FactType(Enum):
    """Categories of facts in the working memory."""

    ANOMALY = "anomaly"
    DEVICE_DOWN = "device_down"
    LINK_DOWN = "link_down"
    HIGH_UTILIZATION = "high_utilization"
    PACKET_LOSS = "packet_loss"
    PROTOCOL_FLAP = "protocol_flap"
    ROUTING_LOOP = "routing_loop"
    MISCONFIGURATION = "misconfiguration"
    CONGESTION = "congestion"
    ROOT_CAUSE = "root_cause"
    CORRELATION = "correlation"


@dataclass
class Fact:
    """A single fact in the working memory."""

    fact_type: FactType
    entity: str
    attributes: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    source: str = ""

    @property
    def key(self) -> str:
        """Unique key for deduplication."""
        return f"{self.fact_type.value}:{self.entity}:{sorted(self.attributes.items())}"


@dataclass
class RuleFiring:
    """Record of a rule that fired during inference."""

    rule_name: str
    matched_facts: list[str]
    produced_facts: list[str]
    explanation: str


ConditionFn = Callable[["WorkingMemory"], list[list[Fact]]]
ActionFn = Callable[["WorkingMemory", list[Fact]], list[Fact]]


@dataclass
class Rule:
    """A forward-chaining rule with condition and action."""

    name: str
    description: str
    condition: ConditionFn
    action: ActionFn
    priority: int = 0


class WorkingMemory:
    """Fact store for the rule engine.

    Maintains an indexed collection of facts with deduplication
    and type-based retrieval.
    """

    def __init__(self) -> None:
        self._facts: dict[str, Fact] = {}
        self._type_index: dict[FactType, list[Fact]] = {}

    @property
    def facts(self) -> list[Fact]:
        """All facts in working memory."""
        return list(self._facts.values())

    def assert_fact(self, fact: Fact) -> bool:
        """Add a fact to working memory. Returns True if new."""
        key = fact.key
        if key in self._facts:
            return False
        self._facts[key] = fact
        self._type_index.setdefault(fact.fact_type, []).append(fact)
        return True

    def get_facts(self, fact_type: FactType) -> list[Fact]:
        """Return all facts of a given type."""
        return list(self._type_index.get(fact_type, []))

    def has_fact(self, fact_type: FactType, entity: str) -> bool:
        """Check if a specific fact exists."""
        for fact in self._type_index.get(fact_type, []):
            if fact.entity == entity:
                return True
        return False

    def get_entity_facts(self, entity: str) -> list[Fact]:
        """Return all facts about a specific entity."""
        return [f for f in self._facts.values() if f.entity == entity]

    def clear(self) -> None:
        """Remove all facts."""
        self._facts.clear()
        self._type_index.clear()


class RuleEngine:
    """Forward-chaining rule engine for network RCA.

    Rules are evaluated in priority order. Each cycle, all rules
    are tested against working memory. New facts produced by rule
    firings are added, and inference continues until no new facts
    are generated (fixpoint).
    """

    def __init__(self) -> None:
        self._rules: list[Rule] = []
        self._memory = WorkingMemory()
        self._firings: list[RuleFiring] = []

    @property
    def memory(self) -> WorkingMemory:
        """Access the working memory."""
        return self._memory

    @property
    def firings(self) -> list[RuleFiring]:
        """All rule firings from the last inference run."""
        return list(self._firings)

    def add_rule(self, rule: Rule) -> None:
        """Register a rule with the engine."""
        self._rules.append(rule)
        self._rules.sort(key=lambda r: -r.priority)

    def assert_fact(self, fact: Fact) -> None:
        """Assert a fact into working memory."""
        self._memory.assert_fact(fact)

    def infer(self, max_cycles: int = 50) -> list[RuleFiring]:
        """Run forward chaining until fixpoint or cycle limit.

        Returns
        -------
        list[RuleFiring]
            All rule firings that occurred during inference.
        """
        self._firings = []

        for _ in range(max_cycles):
            new_facts_this_cycle = False

            for rule in self._rules:
                match_sets = rule.condition(self._memory)

                for matched_facts in match_sets:
                    produced = rule.action(self._memory, matched_facts)
                    new_in_this_firing = []

                    for fact in produced:
                        if self._memory.assert_fact(fact):
                            new_facts_this_cycle = True
                            new_in_this_firing.append(fact.key)

                    if new_in_this_firing:
                        self._firings.append(
                            RuleFiring(
                                rule_name=rule.name,
                                matched_facts=[f.key for f in matched_facts],
                                produced_facts=new_in_this_firing,
                                explanation=rule.description,
                            )
                        )

            if not new_facts_this_cycle:
                break

        return self._firings

    def get_root_causes(self) -> list[Fact]:
        """Return all root cause conclusions."""
        return self._memory.get_facts(FactType.ROOT_CAUSE)

    def get_explanation_chain(self) -> list[str]:
        """Build a human-readable explanation from rule firings."""
        explanations: list[str] = []
        for firing in self._firings:
            explanations.append(
                f"[{firing.rule_name}] {firing.explanation}"
            )
        return explanations

    def reset(self) -> None:
        """Clear working memory and firing history."""
        self._memory.clear()
        self._firings.clear()
