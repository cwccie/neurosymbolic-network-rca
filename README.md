# Neurosymbolic Network Root Cause Analysis

Hybrid neural anomaly pattern detection combined with symbolic topology
rules for automated network root cause analysis.

## Problem Statement

Network operations teams face a persistent diagnostic challenge: when
multiple alarms fire simultaneously across interconnected devices, identifying
the **root cause** versus **secondary symptoms** requires deep topology
knowledge and protocol expertise. Pure statistical anomaly detectors flag
*what* is abnormal but cannot explain *why*. Pure rule-based systems require
exhaustive rule authoring and miss novel failure patterns.

This research notebook explores a **neurosymbolic hybrid** that combines:

- A neural autoencoder trained on normal metric baselines to detect anomalous
  device states from raw telemetry (CPU, memory, interface utilization,
  packet loss, latency, errors, jitter, throughput)
- A symbolic forward-chaining rule engine encoding network topology knowledge,
  protocol behavior models, and failure propagation patterns

The neural component answers **"WHAT is anomalous?"** while the symbolic
component explains **"WHY it is anomalous and WHERE the root cause is."**

## Architecture

```
                    Raw Device Metrics
                          |
                          v
              +-----------------------+
              |   Neural Detector     |
              |   (Autoencoder)       |
              |                       |
              |  Input -> Encode ->   |
              |  Decode -> Recon Err  |
              +-----------+-----------+
                          |
                   Anomaly Scores
                          |
          +---------------+---------------+
          |                               |
          v                               v
+---------+---------+          +----------+----------+
| Anomaly Facts     |          | External Facts      |
| (per-device,      |          | (SNMP traps, ICMP,  |
|  per-feature)     |          |  config audits)     |
+---------+---------+          +----------+----------+
          |                               |
          +---------------+---------------+
                          |
                          v
              +-----------------------+
              |   Symbolic Engine     |
              |   (Forward Chaining)  |
              |                       |
              |  9 Domain Rules:      |
              |  - Upstream propag.   |
              |  - Link failure       |
              |  - Failure domains    |
              |  - BGP convergence    |
              |  - OSPF adjacency     |
              |  - STP topology chg   |
              |  - Congestion         |
              |  - Routing loop       |
              |  - Misconfiguration   |
              +-----------+-----------+
                          |
                          v
              +-----------------------+
              |   Diagnosis Report    |
              |                       |
              |  Root Causes ranked   |
              |  by confidence with   |
              |  causal explanations  |
              |  and rule chains      |
              +-----------------------+
```

## Sample Topology

```
    [core-rtr-1] ----LAG---- [core-rtr-2]     OSPF, BGP, VRRP
       |    \                  /    |
       |     \                /     |
    [dist-sw-1]          [dist-sw-2]           OSPF, STP
       |    \              /    |
       |     \            /     |
    [acc-sw-1] [acc-sw-2] [acc-sw-3]           STP, LACP
       |
    [fw-1]                                     Static
       |
    [wan-edge-1]                               BGP
```

9 devices, 11 bidirectional links, 5 failure domains, 5 protocol types.

## Methodology

### Neural Component

A single-hidden-layer autoencoder (numpy, no deep learning framework)
trained on 8-dimensional metric vectors representing normal device state.
Training uses gradient descent with momentum and Xavier initialization.
The anomaly threshold is set at the 95th percentile of training
reconstruction errors.

Key design choices:
- Z-score normalization per feature
- Numerically stable sigmoid activation
- Per-feature error decomposition for interpretability
- Deterministic seeding for reproducibility

### Symbolic Component

A forward-chaining inference engine that operates on a typed fact store
(working memory). Rules are condition-action pairs evaluated in priority
order until fixpoint (no new facts generated).

9 domain rules encode:
- **Topology**: upstream device propagation, failure domain correlation
- **Protocols**: BGP convergence, OSPF adjacency loss, STP topology change
- **Patterns**: link failure, congestion, routing loop, misconfiguration

### Hybrid Integration

1. Neural detector scores all devices against learned baseline
2. Anomalous devices generate typed facts (ANOMALY, PACKET_LOSS, HIGH_UTILIZATION)
3. External monitoring facts supplement neural findings
4. Symbolic engine infers root causes through forward chaining
5. Results ranked by confidence with full explanation chains

## Simulated Failure Scenarios

| Scenario | Description | Affected Devices |
|----------|-------------|------------------|
| Link Failure | core-rtr-1 to dist-sw-1 link down | core-rtr-1, dist-sw-1 |
| Device Failure | core-rtr-2 complete outage | core-rtr-2, dist-sw-1, dist-sw-2 |
| Misconfiguration | VLAN trunk mismatch on acc-sw-2 | acc-sw-2 |
| Congestion | Traffic oversubscription on dist-sw-1 | dist-sw-1, acc-sw-1, acc-sw-2 |
| Routing Loop | Loop between core and distribution tier | core-rtr-1, dist-sw-1, dist-sw-2 |

## Results Summary

Comparison across 5 failure scenarios (200 training epochs):

| Mode | RCA Accuracy | Detection Rate | Avg Confidence | Explanation Depth |
|------|-------------|----------------|----------------|-------------------|
| Neural Only | Moderate | High | 0.5-0.8 | 0 (no explanations) |
| Symbolic Only | High (with facts) | N/A (needs facts) | 0.8-0.95 | 1-3 rule firings |
| Hybrid | Highest | High | 0.8-0.95 | 1-3 rule firings |

Key findings:
- **Neural-only** detects anomalies reliably but cannot distinguish root cause
  from symptom. All anomalous devices are reported equally.
- **Symbolic-only** produces precise root causes with explanations but requires
  pre-classified input facts (cannot work from raw metrics alone).
- **Hybrid** achieves the best of both: neural detection from raw telemetry
  feeds symbolic reasoning that identifies the actual root cause with
  topology-aware explanations.

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

### Detect anomalies (neural only)

```bash
neuro-rca detect --scenario link_failure
neuro-rca detect --scenario device_failure --json-output
```

### Full hybrid diagnosis

```bash
neuro-rca diagnose --scenario congestion
neuro-rca diagnose --scenario routing_loop --json-output
```

### Comparison report

```bash
neuro-rca report
neuro-rca report --json-output
```

## Development

```bash
pip install -e ".[dev]"
ruff check src/ tests/
pytest -v
```

## Project Structure

```
src/neurosymbolic_network_rca/
    __init__.py          Package metadata
    topology.py          Network topology graph and queries
    neural.py            Autoencoder anomaly detector (numpy)
    rules.py             Forward-chaining rule engine
    knowledge.py         Network domain rules (9 rules)
    reasoner.py          Hybrid neurosymbolic orchestrator
    scenarios.py         Simulated failure data generation
    comparison.py        Multi-mode evaluation framework
    cli.py               Click CLI (detect, diagnose, report)
tests/
    test_topology.py     Topology graph tests
    test_neural.py       Autoencoder and detector tests
    test_rules.py        Rule engine tests
    test_knowledge.py    Domain rule tests
    test_reasoner.py     Integration tests
    test_scenarios.py    Scenario data tests
    test_comparison.py   Comparison framework tests
    test_cli.py          CLI smoke tests
```

## License

MIT License. Copyright (c) 2026 Corey Wade.
