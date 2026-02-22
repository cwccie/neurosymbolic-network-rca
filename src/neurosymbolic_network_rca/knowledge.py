"""Network domain knowledge base.

Encodes topology rules, protocol-specific failure patterns, and
causal relationships as forward-chaining rules for the symbolic
engine. These rules represent expert knowledge about how network
failures propagate and what symptoms indicate which root causes.

Rule categories:
- Topology correlation: adjacency, failure domains, uplink dependency
- Protocol behavior: BGP convergence, OSPF adjacency, STP topology change
- Failure patterns: link down, device down, congestion, routing loop
"""

from __future__ import annotations

from .rules import (
    Fact,
    FactType,
    Rule,
    WorkingMemory,
)
from .topology import Protocol, Topology


def build_network_rules(topology: Topology) -> list[Rule]:
    """Construct all network domain rules bound to a topology.

    Parameters
    ----------
    topology : Topology
        The network topology graph providing adjacency and
        failure domain information.

    Returns
    -------
    list[Rule]
        Rules ready to be loaded into a RuleEngine.
    """
    rules: list[Rule] = []

    # --- Rule 1: Upstream device down propagates to downstream ---
    def upstream_down_condition(mem: WorkingMemory) -> list[list[Fact]]:
        matches: list[list[Fact]] = []
        for down_fact in mem.get_facts(FactType.DEVICE_DOWN):
            device = down_fact.entity
            neighbors = topology.get_neighbors(device)
            for neighbor in neighbors:
                neighbor_dev = topology.devices.get(neighbor)
                device_dev = topology.devices.get(device)
                if not neighbor_dev or not device_dev:
                    continue
                from .topology import DeviceRole
                role_order = list(DeviceRole)
                if role_order.index(device_dev.role) < role_order.index(neighbor_dev.role):
                    if mem.has_fact(FactType.ANOMALY, neighbor):
                        anomaly_facts = [
                            f for f in mem.get_facts(FactType.ANOMALY) if f.entity == neighbor
                        ]
                        for af in anomaly_facts:
                            matches.append([down_fact, af])
        return matches

    def upstream_down_action(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
        upstream = matched[0].entity
        downstream = matched[1].entity
        return [
            Fact(
                FactType.CORRELATION,
                downstream,
                {"correlated_with": upstream, "relationship": "upstream_dependency"},
                confidence=0.9,
                source="rule:upstream_propagation",
            ),
            Fact(
                FactType.ROOT_CAUSE,
                upstream,
                {
                    "cause": "upstream_device_failure",
                    "affected": downstream,
                    "explanation": (
                        f"Device {upstream} is down. Downstream device {downstream} "
                        f"shows anomalies due to upstream dependency."
                    ),
                },
                confidence=0.9,
                source="rule:upstream_propagation",
            ),
        ]

    rules.append(Rule(
        "upstream_propagation",
        "Upstream device failure propagates anomalies to downstream devices",
        upstream_down_condition,
        upstream_down_action,
        priority=10,
    ))

    # --- Rule 2: Link down between adjacent devices ---
    def link_failure_condition(mem: WorkingMemory) -> list[list[Fact]]:
        matches: list[list[Fact]] = []
        link_facts = mem.get_facts(FactType.LINK_DOWN)
        for lf in link_facts:
            source = lf.attributes.get("source", "")
            target = lf.attributes.get("target", "")
            source_anomalies = [f for f in mem.get_facts(FactType.ANOMALY) if f.entity == source]
            target_anomalies = [f for f in mem.get_facts(FactType.ANOMALY) if f.entity == target]
            for sa in source_anomalies:
                for ta in target_anomalies:
                    matches.append([lf, sa, ta])
        return matches

    def link_failure_action(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
        link_fact = matched[0]
        source = link_fact.attributes.get("source", "")
        target = link_fact.attributes.get("target", "")
        link_name = f"{source}<->{target}"
        has_redundancy = len(topology.find_redundant_paths(source, target)) > 1
        return [
            Fact(
                FactType.ROOT_CAUSE,
                link_name,
                {
                    "cause": "link_failure",
                    "source": source,
                    "target": target,
                    "has_redundancy": has_redundancy,
                    "explanation": (
                        f"Link between {source} and {target} is down. "
                        f"{'Redundant paths exist.' if has_redundancy else 'No redundant path -- single point of failure.'}"
                    ),
                },
                confidence=0.95,
                source="rule:link_failure",
            ),
        ]

    rules.append(Rule(
        "link_failure_correlation",
        "Link down between two devices with anomalies indicates link failure root cause",
        link_failure_condition,
        link_failure_action,
        priority=9,
    ))

    # --- Rule 3: Failure domain correlation ---
    def failure_domain_condition(mem: WorkingMemory) -> list[list[Fact]]:
        matches: list[list[Fact]] = []
        anomalies = mem.get_facts(FactType.ANOMALY)
        checked_pairs: set[tuple[str, str]] = set()
        for i, a1 in enumerate(anomalies):
            for a2 in anomalies[i + 1:]:
                pair = tuple(sorted([a1.entity, a2.entity]))
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                domain1 = topology.get_failure_domain(a1.entity)
                domain2 = topology.get_failure_domain(a2.entity)
                if domain1 & domain2 and len(domain1 & domain2) > 0:
                    if a1.entity != a2.entity:
                        matches.append([a1, a2])
        return matches

    def failure_domain_action(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
        e1, e2 = matched[0].entity, matched[1].entity
        shared_domain = topology.get_failure_domain(e1) & topology.get_failure_domain(e2)
        domain_str = ", ".join(sorted(shared_domain))
        return [
            Fact(
                FactType.CORRELATION,
                f"{e1}+{e2}",
                {
                    "devices": [e1, e2],
                    "shared_domain": list(shared_domain),
                    "explanation": f"Devices {e1} and {e2} are in the same failure domain ({domain_str}). Correlated failures suggest shared infrastructure issue.",
                },
                confidence=0.8,
                source="rule:failure_domain",
            ),
        ]

    rules.append(Rule(
        "failure_domain_correlation",
        "Multiple anomalies in the same failure domain suggest shared infrastructure root cause",
        failure_domain_condition,
        failure_domain_action,
        priority=7,
    ))

    # --- Rule 4: BGP convergence issue ---
    def bgp_convergence_condition(mem: WorkingMemory) -> list[list[Fact]]:
        matches: list[list[Fact]] = []
        for flap in mem.get_facts(FactType.PROTOCOL_FLAP):
            if flap.attributes.get("protocol") == "bgp":
                device = flap.entity
                bgp_neighbors = topology.get_protocol_adjacencies(device, Protocol.BGP)
                for neighbor in bgp_neighbors:
                    neighbor_anomalies = [
                        f for f in mem.get_facts(FactType.ANOMALY) if f.entity == neighbor
                    ]
                    for na in neighbor_anomalies:
                        matches.append([flap, na])
        return matches

    def bgp_convergence_action(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
        flap_device = matched[0].entity
        affected = matched[1].entity
        return [
            Fact(
                FactType.ROOT_CAUSE,
                flap_device,
                {
                    "cause": "bgp_convergence",
                    "affected_peer": affected,
                    "explanation": (
                        f"BGP session flapping on {flap_device}. "
                        f"Peer {affected} shows anomalies consistent with "
                        f"BGP reconvergence (route withdrawal/readvertisement)."
                    ),
                },
                confidence=0.85,
                source="rule:bgp_convergence",
            ),
        ]

    rules.append(Rule(
        "bgp_convergence",
        "BGP flap on a device with anomalous BGP peer suggests convergence issue",
        bgp_convergence_condition,
        bgp_convergence_action,
        priority=8,
    ))

    # --- Rule 5: OSPF adjacency loss ---
    def ospf_adjacency_condition(mem: WorkingMemory) -> list[list[Fact]]:
        matches: list[list[Fact]] = []
        for flap in mem.get_facts(FactType.PROTOCOL_FLAP):
            if flap.attributes.get("protocol") == "ospf":
                device = flap.entity
                ospf_neighbors = topology.get_protocol_adjacencies(device, Protocol.OSPF)
                for neighbor in ospf_neighbors:
                    if mem.has_fact(FactType.ANOMALY, neighbor):
                        neighbor_facts = [
                            f for f in mem.get_facts(FactType.ANOMALY) if f.entity == neighbor
                        ]
                        for nf in neighbor_facts:
                            matches.append([flap, nf])
        return matches

    def ospf_adjacency_action(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
        flap_device = matched[0].entity
        neighbor = matched[1].entity
        return [
            Fact(
                FactType.ROOT_CAUSE,
                flap_device,
                {
                    "cause": "ospf_adjacency_loss",
                    "neighbor": neighbor,
                    "explanation": (
                        f"OSPF adjacency flapping on {flap_device}. "
                        f"Neighbor {neighbor} anomalies indicate SPF recalculation "
                        f"and potential routing blackhole during convergence."
                    ),
                },
                confidence=0.85,
                source="rule:ospf_adjacency",
            ),
        ]

    rules.append(Rule(
        "ospf_adjacency_loss",
        "OSPF adjacency flap with anomalous neighbor indicates routing disruption",
        ospf_adjacency_condition,
        ospf_adjacency_action,
        priority=8,
    ))

    # --- Rule 6: STP topology change ---
    def stp_topology_condition(mem: WorkingMemory) -> list[list[Fact]]:
        matches: list[list[Fact]] = []
        for flap in mem.get_facts(FactType.PROTOCOL_FLAP):
            if flap.attributes.get("protocol") == "stp":
                device = flap.entity
                anomaly_facts = [f for f in mem.get_facts(FactType.ANOMALY) if f.entity == device]
                for af in anomaly_facts:
                    matches.append([flap, af])
        return matches

    def stp_topology_action(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
        device = matched[0].entity
        return [
            Fact(
                FactType.ROOT_CAUSE,
                device,
                {
                    "cause": "stp_topology_change",
                    "explanation": (
                        f"STP topology change notification on {device}. "
                        f"MAC address table flushing causes temporary flooding "
                        f"and increased latency across the L2 domain."
                    ),
                },
                confidence=0.75,
                source="rule:stp_topology_change",
            ),
        ]

    rules.append(Rule(
        "stp_topology_change",
        "STP topology change causes L2 flooding and transient anomalies",
        stp_topology_condition,
        stp_topology_action,
        priority=6,
    ))

    # --- Rule 7: Congestion from high utilization ---
    def congestion_condition(mem: WorkingMemory) -> list[list[Fact]]:
        matches: list[list[Fact]] = []
        for util in mem.get_facts(FactType.HIGH_UTILIZATION):
            device = util.entity
            loss_facts = [f for f in mem.get_facts(FactType.PACKET_LOSS) if f.entity == device]
            for lf in loss_facts:
                matches.append([util, lf])
        return matches

    def congestion_action(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
        device = matched[0].entity
        utilization = matched[0].attributes.get("utilization_pct", 0)
        loss_pct = matched[1].attributes.get("loss_pct", 0)
        return [
            Fact(
                FactType.CONGESTION,
                device,
                {
                    "utilization_pct": utilization,
                    "loss_pct": loss_pct,
                },
                confidence=0.9,
                source="rule:congestion",
            ),
            Fact(
                FactType.ROOT_CAUSE,
                device,
                {
                    "cause": "congestion",
                    "explanation": (
                        f"Device {device} shows high utilization ({utilization}%) "
                        f"with packet loss ({loss_pct}%). Congestion is the likely "
                        f"root cause -- consider traffic engineering or capacity upgrade."
                    ),
                },
                confidence=0.9,
                source="rule:congestion",
            ),
        ]

    rules.append(Rule(
        "congestion_detection",
        "High utilization combined with packet loss indicates congestion",
        congestion_condition,
        congestion_action,
        priority=7,
    ))

    # --- Rule 8: Routing loop detection ---
    def routing_loop_condition(mem: WorkingMemory) -> list[list[Fact]]:
        matches: list[list[Fact]] = []
        for loop_fact in mem.get_facts(FactType.ROUTING_LOOP):
            device = loop_fact.entity
            anomaly_facts = [f for f in mem.get_facts(FactType.ANOMALY) if f.entity == device]
            for af in anomaly_facts:
                matches.append([loop_fact, af])
        return matches

    def routing_loop_action(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
        device = matched[0].entity
        loop_path = matched[0].attributes.get("loop_path", [])
        return [
            Fact(
                FactType.ROOT_CAUSE,
                device,
                {
                    "cause": "routing_loop",
                    "loop_path": loop_path,
                    "explanation": (
                        f"Routing loop detected involving {device}. "
                        f"Path: {' -> '.join(loop_path) if loop_path else 'unknown'}. "
                        f"TTL expiry and packet duplication cause anomalous metrics."
                    ),
                },
                confidence=0.95,
                source="rule:routing_loop",
            ),
        ]

    rules.append(Rule(
        "routing_loop",
        "Routing loop detected with anomalous device metrics",
        routing_loop_condition,
        routing_loop_action,
        priority=9,
    ))

    # --- Rule 9: Misconfiguration from isolated anomaly ---
    def misconfiguration_condition(mem: WorkingMemory) -> list[list[Fact]]:
        matches: list[list[Fact]] = []
        for misconfig in mem.get_facts(FactType.MISCONFIGURATION):
            device = misconfig.entity
            anomaly_facts = [f for f in mem.get_facts(FactType.ANOMALY) if f.entity == device]
            for af in anomaly_facts:
                matches.append([misconfig, af])
        return matches

    def misconfiguration_action(_mem: WorkingMemory, matched: list[Fact]) -> list[Fact]:
        device = matched[0].entity
        config_detail = matched[0].attributes.get("detail", "unknown parameter")
        return [
            Fact(
                FactType.ROOT_CAUSE,
                device,
                {
                    "cause": "misconfiguration",
                    "detail": config_detail,
                    "explanation": (
                        f"Configuration error on {device}: {config_detail}. "
                        f"Anomalous metrics are consistent with misconfiguration "
                        f"rather than hardware or connectivity failure."
                    ),
                },
                confidence=0.8,
                source="rule:misconfiguration",
            ),
        ]

    rules.append(Rule(
        "misconfiguration",
        "Configuration error on device with isolated anomaly pattern",
        misconfiguration_condition,
        misconfiguration_action,
        priority=5,
    ))

    return rules
