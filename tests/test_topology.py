"""Tests for the topology module."""

from neurosymbolic_network_rca.topology import (
    Device,
    DeviceRole,
    Link,
    LinkType,
    Protocol,
    Topology,
    build_sample_topology,
)


class TestTopologyBasics:
    """Basic topology graph operations."""

    def test_add_device(self) -> None:
        topo = Topology()
        dev = Device("rtr-1", DeviceRole.CORE_ROUTER, "core")
        topo.add_device(dev)
        assert "rtr-1" in topo.devices
        assert topo.devices["rtr-1"].role == DeviceRole.CORE_ROUTER

    def test_add_link_creates_bidirectional_edges(self) -> None:
        topo = Topology()
        topo.add_device(Device("a", DeviceRole.CORE_ROUTER))
        topo.add_device(Device("b", DeviceRole.DISTRIBUTION_SWITCH))
        topo.add_link(Link("a", "b", LinkType.ETHERNET, 10.0, [Protocol.OSPF]))
        assert "b" in topo.get_neighbors("a")
        assert "a" in topo.get_neighbors("b")

    def test_get_neighbors_empty_for_unknown(self) -> None:
        topo = Topology()
        assert topo.get_neighbors("nonexistent") == []

    def test_failure_domain_grouping(self) -> None:
        topo = Topology()
        topo.add_device(Device("sw-1", DeviceRole.ACCESS_SWITCH, "floor1"))
        topo.add_device(Device("sw-2", DeviceRole.ACCESS_SWITCH, "floor1"))
        topo.add_device(Device("sw-3", DeviceRole.ACCESS_SWITCH, "floor2"))
        domain = topo.get_failure_domain("sw-1")
        assert "sw-1" in domain
        assert "sw-2" in domain
        assert "sw-3" not in domain


class TestTopologyAdvanced:
    """Advanced topology queries."""

    def test_protocol_adjacencies(self) -> None:
        topo = Topology()
        topo.add_device(Device("r1", DeviceRole.CORE_ROUTER))
        topo.add_device(Device("r2", DeviceRole.CORE_ROUTER))
        topo.add_device(Device("sw1", DeviceRole.DISTRIBUTION_SWITCH))
        topo.add_link(Link("r1", "r2", protocols=[Protocol.BGP, Protocol.OSPF]))
        topo.add_link(Link("r1", "sw1", protocols=[Protocol.OSPF]))
        bgp_adj = topo.get_protocol_adjacencies("r1", Protocol.BGP)
        assert "r2" in bgp_adj
        assert "sw1" not in bgp_adj

    def test_redundant_paths(self) -> None:
        topo = build_sample_topology()
        paths = topo.find_redundant_paths("core-rtr-1", "dist-sw-2")
        assert len(paths) >= 2, "Expected multiple paths between core and distribution"

    def test_single_point_of_failure(self) -> None:
        topo = build_sample_topology()
        # fw-1 is the only path between acc-sw-1 and wan-edge-1
        assert topo.is_single_point_of_failure("fw-1")

    def test_upstream_devices(self) -> None:
        topo = build_sample_topology()
        upstream = topo.get_upstream_devices("dist-sw-1")
        assert "core-rtr-1" in upstream or "core-rtr-2" in upstream

    def test_link_between(self) -> None:
        topo = build_sample_topology()
        link = topo.get_link_between("core-rtr-1", "core-rtr-2")
        assert link is not None
        assert link["link_type"] == "lag"


class TestSampleTopology:
    """Verify the sample topology structure."""

    def test_device_count(self) -> None:
        topo = build_sample_topology()
        assert len(topo.devices) == 9

    def test_all_roles_present(self) -> None:
        topo = build_sample_topology()
        roles = {d.role for d in topo.devices.values()}
        assert DeviceRole.CORE_ROUTER in roles
        assert DeviceRole.ACCESS_SWITCH in roles
        assert DeviceRole.FIREWALL in roles
