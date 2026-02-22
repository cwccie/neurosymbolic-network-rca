"""Simulated network failure scenarios for evaluation.

Generates synthetic normal and failure metric data, along with
the corresponding symbolic facts, for five failure types:

1. Link failure between two devices
2. Device failure (complete outage)
3. Misconfiguration (isolated anomaly)
4. Congestion (high utilization + packet loss)
5. Routing loop (TTL expiry, packet duplication)

Each scenario returns training data (normal), test data (with
injected failure), device names, and ground truth labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rules import Fact, FactType
from .topology import Topology


@dataclass
class Scenario:
    """A simulated failure scenario with data and ground truth."""

    name: str
    description: str
    normal_data: np.ndarray
    failure_data: np.ndarray
    device_names: list[str]
    ground_truth_root_cause: str
    ground_truth_affected: list[str]
    additional_facts: list[Fact] = field(default_factory=list)

    @property
    def n_devices(self) -> int:
        """Number of devices in the scenario."""
        return len(self.device_names)


def _generate_normal_metrics(
    n_samples: int,
    n_devices: int,
    n_features: int,
    seed: int = 42,
) -> np.ndarray:
    """Generate normal network metrics with realistic distributions.

    Returns shape (n_samples * n_devices, n_features).
    Each device gets slightly different baseline characteristics.
    """
    rng = np.random.default_rng(seed)
    all_data: list[np.ndarray] = []

    for _ in range(n_samples):
        sample = np.zeros((n_devices, n_features))
        for d in range(n_devices):
            # cpu_pct: 20-50% normal
            sample[d, 0] = rng.normal(35 + d * 2, 5)
            # mem_pct: 30-60% normal
            sample[d, 1] = rng.normal(45 + d, 5)
            # interface_util_pct: 10-40% normal
            sample[d, 2] = rng.normal(25 + d * 3, 8)
            # packet_loss_pct: 0-0.1% normal
            sample[d, 3] = abs(rng.normal(0.02, 0.01))
            # latency_ms: 1-5ms normal
            sample[d, 4] = rng.normal(3 + d * 0.5, 0.5)
            # error_rate: 0-0.01 normal
            sample[d, 5] = abs(rng.normal(0.002, 0.001))
            # jitter_ms: 0.1-1ms normal
            sample[d, 6] = rng.normal(0.5 + d * 0.1, 0.1)
            # throughput_mbps: 800-1000 normal
            sample[d, 7] = rng.normal(900 - d * 10, 30)

        sample = np.clip(sample, 0, None)
        all_data.append(sample)

    return np.vstack(all_data)


def create_link_failure_scenario(topology: Topology, seed: int = 42) -> Scenario:
    """Simulate a link failure between core-rtr-1 and dist-sw-1.

    Both endpoints show packet loss and increased latency.
    The distribution switch shows degraded throughput.
    """
    devices = sorted(topology.devices.keys())
    n_features = 8
    n_devices = len(devices)

    normal = _generate_normal_metrics(50, n_devices, n_features, seed)
    failure = _generate_normal_metrics(1, n_devices, n_features, seed + 100)

    rtr_idx = devices.index("core-rtr-1")
    sw_idx = devices.index("dist-sw-1")

    rng = np.random.default_rng(seed + 200)

    # core-rtr-1: increased errors, packet loss
    failure[rtr_idx, 3] = rng.normal(5.0, 1.0)   # packet_loss_pct
    failure[rtr_idx, 4] = rng.normal(50.0, 10.0)  # latency_ms
    failure[rtr_idx, 5] = rng.normal(0.5, 0.1)    # error_rate

    # dist-sw-1: packet loss, latency, throughput drop
    failure[sw_idx, 3] = rng.normal(8.0, 2.0)     # packet_loss_pct
    failure[sw_idx, 4] = rng.normal(100.0, 20.0)  # latency_ms
    failure[sw_idx, 5] = rng.normal(0.8, 0.2)     # error_rate
    failure[sw_idx, 7] = rng.normal(200.0, 50.0)  # throughput_mbps (degraded)

    facts = [
        Fact(
            FactType.LINK_DOWN,
            "core-rtr-1<->dist-sw-1",
            {"source": "core-rtr-1", "target": "dist-sw-1"},
            confidence=1.0,
            source="snmp_trap",
        ),
    ]

    return Scenario(
        name="link_failure",
        description="Link failure between core-rtr-1 and dist-sw-1",
        normal_data=normal,
        failure_data=failure,
        device_names=devices,
        ground_truth_root_cause="core-rtr-1<->dist-sw-1",
        ground_truth_affected=["core-rtr-1", "dist-sw-1"],
        additional_facts=facts,
    )


def create_device_failure_scenario(topology: Topology, seed: int = 42) -> Scenario:
    """Simulate complete failure of core-rtr-2.

    The failed device shows extreme metrics. Downstream devices
    (dist-sw-1, dist-sw-2) show degraded performance due to
    lost upstream path.
    """
    devices = sorted(topology.devices.keys())
    n_features = 8
    n_devices = len(devices)

    normal = _generate_normal_metrics(50, n_devices, n_features, seed)
    failure = _generate_normal_metrics(1, n_devices, n_features, seed + 100)

    rtr2_idx = devices.index("core-rtr-2")
    dsw1_idx = devices.index("dist-sw-1")
    dsw2_idx = devices.index("dist-sw-2")

    # core-rtr-2: completely down
    failure[rtr2_idx, :] = 0.0  # all zeros = device unresponsive
    failure[rtr2_idx, 3] = 100.0  # 100% packet loss

    rng = np.random.default_rng(seed + 200)

    # dist-sw-1: lost one upstream, increased latency
    failure[dsw1_idx, 3] = rng.normal(2.0, 0.5)    # some packet loss
    failure[dsw1_idx, 4] = rng.normal(25.0, 5.0)   # increased latency
    failure[dsw1_idx, 7] = rng.normal(500.0, 50.0)  # reduced throughput

    # dist-sw-2: same pattern
    failure[dsw2_idx, 3] = rng.normal(3.0, 0.5)
    failure[dsw2_idx, 4] = rng.normal(30.0, 5.0)
    failure[dsw2_idx, 7] = rng.normal(450.0, 50.0)

    facts = [
        Fact(
            FactType.DEVICE_DOWN,
            "core-rtr-2",
            {"reason": "icmp_unreachable"},
            confidence=1.0,
            source="icmp_monitor",
        ),
    ]

    return Scenario(
        name="device_failure",
        description="Complete failure of core-rtr-2 affecting downstream switches",
        normal_data=normal,
        failure_data=failure,
        device_names=devices,
        ground_truth_root_cause="core-rtr-2",
        ground_truth_affected=["core-rtr-2", "dist-sw-1", "dist-sw-2"],
        additional_facts=facts,
    )


def create_misconfiguration_scenario(topology: Topology, seed: int = 42) -> Scenario:
    """Simulate a misconfiguration on acc-sw-2.

    The switch shows anomalous error rate and packet loss due to
    a VLAN mismatch, but no other devices are affected.
    """
    devices = sorted(topology.devices.keys())
    n_features = 8
    n_devices = len(devices)

    normal = _generate_normal_metrics(50, n_devices, n_features, seed)
    failure = _generate_normal_metrics(1, n_devices, n_features, seed + 100)

    sw_idx = devices.index("acc-sw-2")
    rng = np.random.default_rng(seed + 200)

    # acc-sw-2: errors from VLAN mismatch
    failure[sw_idx, 3] = rng.normal(15.0, 3.0)  # high packet loss
    failure[sw_idx, 5] = rng.normal(2.0, 0.5)   # high error rate
    failure[sw_idx, 7] = rng.normal(100.0, 30.0)  # very low throughput

    facts = [
        Fact(
            FactType.MISCONFIGURATION,
            "acc-sw-2",
            {"detail": "VLAN trunk mismatch on uplink port Gi0/1"},
            confidence=0.9,
            source="config_audit",
        ),
    ]

    return Scenario(
        name="misconfiguration",
        description="VLAN trunk mismatch on acc-sw-2 causing isolated packet loss",
        normal_data=normal,
        failure_data=failure,
        device_names=devices,
        ground_truth_root_cause="acc-sw-2",
        ground_truth_affected=["acc-sw-2"],
        additional_facts=facts,
    )


def create_congestion_scenario(topology: Topology, seed: int = 42) -> Scenario:
    """Simulate congestion on dist-sw-1.

    High interface utilization combined with packet loss and
    increased latency. Downstream access switches also affected.
    """
    devices = sorted(topology.devices.keys())
    n_features = 8
    n_devices = len(devices)

    normal = _generate_normal_metrics(50, n_devices, n_features, seed)
    failure = _generate_normal_metrics(1, n_devices, n_features, seed + 100)

    dsw_idx = devices.index("dist-sw-1")
    asw1_idx = devices.index("acc-sw-1")
    asw2_idx = devices.index("acc-sw-2")

    rng = np.random.default_rng(seed + 200)

    # dist-sw-1: congested
    failure[dsw_idx, 0] = rng.normal(92.0, 3.0)   # CPU spike
    failure[dsw_idx, 1] = rng.normal(85.0, 5.0)   # memory high
    failure[dsw_idx, 2] = rng.normal(95.0, 3.0)   # interface saturated
    failure[dsw_idx, 3] = rng.normal(3.0, 0.5)    # packet loss
    failure[dsw_idx, 4] = rng.normal(40.0, 10.0)  # latency

    # acc-sw-1: some impact
    failure[asw1_idx, 3] = rng.normal(1.5, 0.3)
    failure[asw1_idx, 4] = rng.normal(20.0, 5.0)

    # acc-sw-2: some impact
    failure[asw2_idx, 3] = rng.normal(1.0, 0.2)
    failure[asw2_idx, 4] = rng.normal(15.0, 3.0)

    facts = [
        Fact(
            FactType.HIGH_UTILIZATION,
            "dist-sw-1",
            {"utilization_pct": 95},
            confidence=1.0,
            source="snmp_poller",
        ),
        Fact(
            FactType.PACKET_LOSS,
            "dist-sw-1",
            {"loss_pct": 3.0},
            confidence=1.0,
            source="snmp_poller",
        ),
    ]

    return Scenario(
        name="congestion",
        description="Congestion on dist-sw-1 from traffic oversubscription",
        normal_data=normal,
        failure_data=failure,
        device_names=devices,
        ground_truth_root_cause="dist-sw-1",
        ground_truth_affected=["dist-sw-1", "acc-sw-1", "acc-sw-2"],
        additional_facts=facts,
    )


def create_routing_loop_scenario(topology: Topology, seed: int = 42) -> Scenario:
    """Simulate a routing loop between core-rtr-1, dist-sw-1, and dist-sw-2.

    All three devices show elevated CPU, packet loss, and error rates
    from TTL-expired packets and duplicate forwarding.
    """
    devices = sorted(topology.devices.keys())
    n_features = 8
    n_devices = len(devices)

    normal = _generate_normal_metrics(50, n_devices, n_features, seed)
    failure = _generate_normal_metrics(1, n_devices, n_features, seed + 100)

    rtr1_idx = devices.index("core-rtr-1")
    dsw1_idx = devices.index("dist-sw-1")
    dsw2_idx = devices.index("dist-sw-2")

    rng = np.random.default_rng(seed + 200)

    loop_devices = [rtr1_idx, dsw1_idx, dsw2_idx]
    for idx in loop_devices:
        failure[idx, 0] = rng.normal(88.0, 5.0)   # CPU high
        failure[idx, 3] = rng.normal(10.0, 2.0)   # packet loss (TTL expiry)
        failure[idx, 5] = rng.normal(5.0, 1.0)    # high error rate
        failure[idx, 6] = rng.normal(50.0, 10.0)  # extreme jitter

    facts = [
        Fact(
            FactType.ROUTING_LOOP,
            "core-rtr-1",
            {"loop_path": ["core-rtr-1", "dist-sw-1", "dist-sw-2", "core-rtr-1"]},
            confidence=0.95,
            source="traceroute_monitor",
        ),
    ]

    return Scenario(
        name="routing_loop",
        description="Routing loop between core-rtr-1, dist-sw-1, and dist-sw-2",
        normal_data=normal,
        failure_data=failure,
        device_names=devices,
        ground_truth_root_cause="core-rtr-1",
        ground_truth_affected=["core-rtr-1", "dist-sw-1", "dist-sw-2"],
        additional_facts=facts,
    )


def all_scenarios(topology: Topology) -> list[Scenario]:
    """Return all five failure scenarios."""
    return [
        create_link_failure_scenario(topology),
        create_device_failure_scenario(topology),
        create_misconfiguration_scenario(topology),
        create_congestion_scenario(topology),
        create_routing_loop_scenario(topology),
    ]
