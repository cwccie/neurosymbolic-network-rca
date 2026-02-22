"""Network topology graph and failure domain modeling.

Builds and queries a directed graph of network devices, links, and
protocol adjacencies. Provides failure domain analysis, redundancy
path enumeration, and adjacency lookups used by the symbolic reasoner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import networkx as nx


class DeviceRole(Enum):
    """Functional role of a network device."""

    CORE_ROUTER = "core_router"
    DISTRIBUTION_SWITCH = "distribution_switch"
    ACCESS_SWITCH = "access_switch"
    FIREWALL = "firewall"
    LOAD_BALANCER = "load_balancer"
    WAN_EDGE = "wan_edge"


class LinkType(Enum):
    """Physical or logical link type."""

    ETHERNET = "ethernet"
    LAG = "lag"
    VXLAN = "vxlan"
    MPLS = "mpls"
    WAN = "wan"


class Protocol(Enum):
    """Routing or switching protocols that form adjacencies."""

    BGP = "bgp"
    OSPF = "ospf"
    STP = "stp"
    VRRP = "vrrp"
    LACP = "lacp"


@dataclass
class Device:
    """A network device node."""

    name: str
    role: DeviceRole
    failure_domain: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Link:
    """A directed link between two devices."""

    source: str
    target: str
    link_type: LinkType = LinkType.ETHERNET
    bandwidth_gbps: float = 10.0
    protocols: list[Protocol] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class Topology:
    """Network topology graph with device and link metadata.

    Wraps a networkx DiGraph and provides network-specific queries
    for failure domains, redundancy paths, and protocol adjacencies.
    """

    def __init__(self) -> None:
        self._graph: nx.DiGraph = nx.DiGraph()
        self._devices: dict[str, Device] = {}
        self._failure_domains: dict[str, set[str]] = {}

    @property
    def graph(self) -> nx.DiGraph:
        """Return the underlying networkx graph."""
        return self._graph

    @property
    def devices(self) -> dict[str, Device]:
        """Return all registered devices."""
        return dict(self._devices)

    def add_device(self, device: Device) -> None:
        """Add a device to the topology."""
        self._devices[device.name] = device
        self._graph.add_node(
            device.name,
            role=device.role.value,
            failure_domain=device.failure_domain,
        )
        if device.failure_domain:
            domain_set = self._failure_domains.setdefault(device.failure_domain, set())
            domain_set.add(device.name)

    def add_link(self, link: Link) -> None:
        """Add a bidirectional link between two devices."""
        proto_names = [p.value for p in link.protocols]
        attrs = {
            "link_type": link.link_type.value,
            "bandwidth_gbps": link.bandwidth_gbps,
            "protocols": proto_names,
            **link.metadata,
        }
        self._graph.add_edge(link.source, link.target, **attrs)
        self._graph.add_edge(link.target, link.source, **attrs)

    def get_neighbors(self, device_name: str) -> list[str]:
        """Return all directly connected neighbors."""
        if device_name not in self._graph:
            return []
        return list(self._graph.neighbors(device_name))

    def get_failure_domain(self, device_name: str) -> set[str]:
        """Return all devices in the same failure domain."""
        device = self._devices.get(device_name)
        if not device or not device.failure_domain:
            return {device_name}
        return self._failure_domains.get(device.failure_domain, {device_name})

    def find_redundant_paths(self, source: str, target: str, cutoff: int = 4) -> list[list[str]]:
        """Find all simple paths between two devices up to a hop cutoff."""
        if source not in self._graph or target not in self._graph:
            return []
        undirected = self._graph.to_undirected()
        return list(nx.all_simple_paths(undirected, source, target, cutoff=cutoff))

    def get_protocol_adjacencies(self, device_name: str, protocol: Protocol) -> list[str]:
        """Return neighbors that share a specific protocol adjacency."""
        results: list[str] = []
        for neighbor in self.get_neighbors(device_name):
            edge_data = self._graph.get_edge_data(device_name, neighbor)
            if edge_data and protocol.value in edge_data.get("protocols", []):
                results.append(neighbor)
        return results

    def get_upstream_devices(self, device_name: str) -> list[str]:
        """Return devices that are upstream (higher role tier) from the given device."""
        device = self._devices.get(device_name)
        if not device:
            return []
        role_order = list(DeviceRole)
        device_idx = role_order.index(device.role)
        upstream: list[str] = []
        for neighbor in self.get_neighbors(device_name):
            neighbor_dev = self._devices.get(neighbor)
            if neighbor_dev and role_order.index(neighbor_dev.role) < device_idx:
                upstream.append(neighbor)
        return upstream

    def get_link_between(self, source: str, target: str) -> dict[str, Any] | None:
        """Return link attributes between two devices, or None."""
        return self._graph.get_edge_data(source, target)

    def is_single_point_of_failure(self, device_name: str) -> bool:
        """Check if removing a device disconnects the topology."""
        if device_name not in self._graph:
            return False
        undirected = self._graph.to_undirected()
        if not nx.is_connected(undirected):
            return False
        test_graph = undirected.copy()
        test_graph.remove_node(device_name)
        return not nx.is_connected(test_graph)


def build_sample_topology() -> Topology:
    """Build a realistic 3-tier campus network topology for testing.

    Topology::

        [core-rtr-1] ---- [core-rtr-2]      (OSPF, BGP, VRRP)
           |    \\            /    |
           |     \\          /     |
        [dist-sw-1]    [dist-sw-2]           (OSPF, STP)
           |    \\       /    |
           |     \\     /     |
        [acc-sw-1] [acc-sw-2] [acc-sw-3]     (STP, LACP)
           |
        [fw-1]                               (static)
           |
        [wan-edge-1]                         (BGP)
    """
    topo = Topology()

    devices = [
        Device("core-rtr-1", DeviceRole.CORE_ROUTER, "core"),
        Device("core-rtr-2", DeviceRole.CORE_ROUTER, "core"),
        Device("dist-sw-1", DeviceRole.DISTRIBUTION_SWITCH, "distribution-a"),
        Device("dist-sw-2", DeviceRole.DISTRIBUTION_SWITCH, "distribution-b"),
        Device("acc-sw-1", DeviceRole.ACCESS_SWITCH, "access-floor1"),
        Device("acc-sw-2", DeviceRole.ACCESS_SWITCH, "access-floor2"),
        Device("acc-sw-3", DeviceRole.ACCESS_SWITCH, "access-floor3"),
        Device("fw-1", DeviceRole.FIREWALL, "dmz"),
        Device("wan-edge-1", DeviceRole.WAN_EDGE, "wan"),
    ]
    for device in devices:
        topo.add_device(device)

    links = [
        Link("core-rtr-1", "core-rtr-2", LinkType.LAG, 40.0, [Protocol.OSPF, Protocol.BGP, Protocol.VRRP]),
        Link("core-rtr-1", "dist-sw-1", LinkType.ETHERNET, 10.0, [Protocol.OSPF, Protocol.STP]),
        Link("core-rtr-1", "dist-sw-2", LinkType.ETHERNET, 10.0, [Protocol.OSPF, Protocol.STP]),
        Link("core-rtr-2", "dist-sw-1", LinkType.ETHERNET, 10.0, [Protocol.OSPF, Protocol.STP]),
        Link("core-rtr-2", "dist-sw-2", LinkType.ETHERNET, 10.0, [Protocol.OSPF, Protocol.STP]),
        Link("dist-sw-1", "acc-sw-1", LinkType.ETHERNET, 1.0, [Protocol.STP, Protocol.LACP]),
        Link("dist-sw-1", "acc-sw-2", LinkType.ETHERNET, 1.0, [Protocol.STP, Protocol.LACP]),
        Link("dist-sw-2", "acc-sw-2", LinkType.ETHERNET, 1.0, [Protocol.STP, Protocol.LACP]),
        Link("dist-sw-2", "acc-sw-3", LinkType.ETHERNET, 1.0, [Protocol.STP, Protocol.LACP]),
        Link("acc-sw-1", "fw-1", LinkType.ETHERNET, 1.0, []),
        Link("fw-1", "wan-edge-1", LinkType.ETHERNET, 1.0, [Protocol.BGP]),
    ]
    for link in links:
        topo.add_link(link)

    return topo
