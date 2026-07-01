"""
Control Intelligence — Network Traffic & Switching Simulation
AI7 Private Limited

Implements queuing-theory and traffic models for data center networking:
  1. M/M/1/K finite buffer queue per switch port (Erlang loss formula)
  2. Little's Law for latency calculation
  3. Diurnal synthetic traffic workload generator
  4. All-reduce (ring-allreduce) bandwidth model for distributed AI training
  5. ECMP (Equal-Cost Multipath) traffic distribution
  6. QoS priority queuing model

References:
  [1] Kleinrock, L., "Queuing Systems, Vol. 1: Theory," Wiley, 1975.
      Chapter 3: M/M/1/K queue, Eq. (3.26) for state probabilities.
  [2] Little, J.D.C., "A Proof of the Queuing Formula L=λW," Operations Research, 1961.
  [3] NVIDIA, "NCCL All-Reduce Performance Analysis," SC15 Workshop, 2015.
      Ring-allreduce bandwidth: B_eff = 2(N-1)/N × B_link / N_chunks
  [4] Raiciu, C. et al., "Improving Datacenter Performance and Robustness with MPTCP,"
      SIGCOMM 2011 (ECMP analysis).
  [5] IEEE 802.1p (QoS priority queuing standard).
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..utils.config import NetworkingConfig


# ---------------------------------------------------------------------------
# Switch port / link state
# ---------------------------------------------------------------------------

@dataclass
class PortState:
    """
    State of one switch port (M/M/1/K queue model).

    Each port is modeled as an independent M/M/1/K queue.
    Traffic classes: training (EF), inference (AF), management (BE).
    """
    link_capacity_Gbps: float = 25.0  # Physical link speed
    arrival_rate_Gbps: float = 5.0    # Current offered load
    queue_depth: int = 0              # Current queue occupancy (packets)
    avg_latency_ms: float = 0.1       # Current average latency
    packet_loss_rate: float = 0.0     # Current packet loss probability
    utilization_pct: float = 20.0     # Link utilization [%]


@dataclass
class NetworkState:
    """Global network state."""
    total_bandwidth_util_pct: float = 20.0
    mean_latency_ms: float = 0.1
    packet_loss_pct: float = 0.0
    east_west_ratio: float = 0.7      # East-west (server-to-server) vs north-south
    active_flows: int = 100
    jitter_ms: float = 0.05
    sla_violations: int = 0


# ---------------------------------------------------------------------------
# Network Simulator
# ---------------------------------------------------------------------------

class NetworkSim:
    """
    Data center network simulation using M/M/1/K queuing theory.

    Topology: 
      Servers → ToR switches → Spine switches
      (Fat-tree simplified to 2-tier for Phase 1-3)

    Per port model:
      Arrival rate λ [packets/sec] ← from traffic model
      Service rate μ = link_capacity / packet_size [packets/sec]
      Buffer size K [packets]
      
      M/M/1/K state probabilities:
        P(n) = (1-ρ)×ρⁿ / (1-ρ^(K+1))  for ρ ≠ 1
        P(n) = 1/(K+1)                   for ρ = 1
      
      Mean queue length: L = Σ n×P(n)
      Mean latency (Little's Law): W = L / λ_eff
      Packet loss: P(K) = probability of full buffer
      Link utilization: ρ = λ/μ (truncated to ρ < K/(K+1))

    Args:
        config: NetworkingConfig from default.yaml.
        n_racks: Number of racks (→ determines n_tor switches, n_links).
        dt: Timestep [seconds].
        rng: Random generator.
    """

    def __init__(
        self,
        config: NetworkingConfig,
        n_racks: int = 1,
        dt: float = 30.0,
        rng: Optional[np.random.Generator] = None,
    ):
        self.cfg = config
        self.n_racks = n_racks
        self.dt = dt
        self.rng = rng or np.random.default_rng()

        # Number of switch ports to simulate
        # Each rack has: n_servers server ports + 1 uplink to spine
        self.n_server_ports = n_racks * config.ports_per_tor
        self.n_uplink_ports = n_racks  # One uplink per ToR

        # Total monitored ports (server-facing)
        self.n_ports = n_racks  # Simplified: one aggregate port per rack for performance

        # Service rate per port [packets/sec]
        # μ = link_capacity [bits/s] / (packet_size [bits])
        packet_bits = config.packet_size_bytes * 8
        self.mu_server_port = (config.server_uplink_Gbps * 1e9) / packet_bits
        self.mu_uplink_port = (config.tor_uplink_Gbps * 1e9) / packet_bits

        # Precompute: congestion burst tracking
        self._congestion_burst_active = False
        self._congestion_burst_steps_remaining = 0
        self._congestion_multiplier = 1.0

        # State
        self.port_states: List[PortState] = []
        self.network_state = NetworkState()
        self._sim_time_s: float = 0.0

        self.reset()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset network state to baseline conditions."""
        self._congestion_burst_active = False
        self._congestion_burst_steps_remaining = 0
        self._congestion_multiplier = 1.0
        self._sim_time_s = 0.0

        self.port_states = [
            PortState(
                link_capacity_Gbps=self.cfg.server_uplink_Gbps,
                arrival_rate_Gbps=self.cfg.server_uplink_Gbps * 0.2,
                queue_depth=0,
                avg_latency_ms=0.05,
                packet_loss_rate=0.0,
                utilization_pct=20.0,
            )
            for _ in range(self.n_ports)
        ]

        self.network_state = NetworkState()

    # ------------------------------------------------------------------
    # M/M/1/K queue model
    # ------------------------------------------------------------------

    def compute_mm1k_metrics(
        self,
        arrival_rate_pps: float,
        service_rate_pps: float,
        K: int,
    ) -> Tuple[float, float, float, float]:
        """
        Compute M/M/1/K queue metrics analytically.

        State probabilities:
          ρ = λ/μ
          P(0) = (1 - ρ) / (1 - ρ^(K+1))           [for ρ ≠ 1]
          P(n) = P(0) × ρⁿ
          P(0) = 1/(K+1)                              [for ρ = 1]

        Mean queue length:
          L = Σ_{n=0}^{K} n × P(n)
            = ρ/(1-ρ) - (K+1)×ρ^(K+1)/(1-ρ^(K+1))  [for ρ ≠ 1]
            = K/2                                      [for ρ = 1]

        Effective arrival rate (accounting for loss):
          λ_eff = λ × (1 - P(K))

        Latency via Little's Law:
          W = L / λ_eff  [seconds per packet]

        Reference: Kleinrock, "Queuing Systems Vol.1," 1975, Chapter 3, Eq. (3.26).

        Args:
            arrival_rate_pps: Packet arrival rate λ [packets/sec].
            service_rate_pps: Packet service rate μ [packets/sec].
            K: Maximum queue depth (buffer size) [packets].
        Returns:
            Tuple of (mean_queue_length, avg_latency_s, packet_loss_prob, utilization).
        """
        if arrival_rate_pps <= 0 or service_rate_pps <= 0:
            return 0.0, 0.0, 0.0, 0.0

        rho = arrival_rate_pps / service_rate_pps
        rho = min(rho, 0.9999)  # Numerical stability

        if abs(rho - 1.0) < 1e-6:
            # ρ ≈ 1: equal arrival and service rates
            P0 = 1.0 / (K + 1)
            Pk = P0  # All states equally likely
            L = K / 2.0
        else:
            # General M/M/1/K formula
            rho_K1 = rho ** (K + 1)
            if abs(1 - rho_K1) < 1e-12:
                rho_K1 = 1.0 - 1e-12  # Prevent division by zero
            P0 = (1 - rho) / (1 - rho_K1)
            Pk = P0 * (rho ** K)  # Probability of blocking (full buffer)

            # Mean queue length: closed-form
            # L = ρ/(1-ρ) - (K+1)ρ^(K+1)/(1-ρ^(K+1))
            # Ref: Kleinrock Vol.1, Eq. (3.27)
            L = rho / (1 - rho) - (K + 1) * rho ** (K + 1) / (1 - rho_K1)
            L = max(L, 0.0)

        # Effective throughput (Little's Law denominator)
        lambda_eff = arrival_rate_pps * (1 - Pk)

        # Average latency [seconds] — Little's Law: W = L/λ_eff
        if lambda_eff > 1e-6:
            W_s = L / lambda_eff
        else:
            W_s = 0.0

        utilization = min(rho, 1.0)

        return float(L), float(W_s), float(Pk), float(utilization)

    # ------------------------------------------------------------------
    # All-reduce traffic model
    # ------------------------------------------------------------------

    def compute_allreduce_bandwidth_Gbps(self, n_gpus_total: int) -> float:
        """
        Compute bandwidth consumed by ring all-reduce during distributed training.

        Ring all-reduce algorithm:
          Bandwidth per GPU per direction = 2×(N-1)/N × B_link
          Total bandwidth consumed per iteration = model_size × 2 / time_per_iter

        For N GPUs with B_link bandwidth each:
          B_allreduce = 2 × (N-1)/N × B_link × η_efficiency

        Reference:
          NVIDIA NCCL, "Optimized Primitives for Collective Multi-GPU Communication,"
          SC15 Workshop, 2015. Also: Baidu's "Bringing HPC techniques to deep learning."
          Ring-allreduce: B_eff = 2(N-1)/N × link_bandwidth

        Args:
            n_gpus_total: Total number of GPUs participating in all-reduce.
        Returns:
            All-reduce bandwidth demand [Gbps].
        """
        if n_gpus_total < 2:
            return 0.0

        # Ring all-reduce bandwidth per link
        bandwidth_per_link_Gbps = self.cfg.server_uplink_Gbps
        N = n_gpus_total
        ring_efficiency = 2 * (N - 1) / N  # Fraction of link used by all-reduce

        B_allreduce = ring_efficiency * bandwidth_per_link_Gbps * self.cfg.allreduce_efficiency
        return float(B_allreduce)

    # ------------------------------------------------------------------
    # Traffic generation
    # ------------------------------------------------------------------

    def generate_traffic_Gbps(
        self,
        hour: float,
        gpu_utilizations: np.ndarray,
        load_variance: float = 0.1,
    ) -> np.ndarray:
        """
        Generate per-rack traffic demand [Gbps].

        Traffic composition:
          - East-west training traffic (all-reduce): scales with GPU utilization
          - East-west inference traffic: moderate, more stable
          - North-south management: small background

        Diurnal pattern: higher during business hours (AI training jobs).
        Burst events: modeled as Poisson arrival of large batch jobs.

        Args:
            hour: Current hour of day [0, 24).
            gpu_utilizations: GPU utilization per rack [0, 1].
            load_variance: Noise scale (curriculum-controlled).
        Returns:
            Traffic demand per rack [Gbps], shape (n_racks,).
        """
        # Diurnal baseline traffic
        diurnal_factor = 0.3 + 0.4 * np.sin(np.pi * (hour - 9) / 12) ** 2
        diurnal_factor = float(np.clip(diurnal_factor, 0.2, 0.9))

        # Training traffic: proportional to GPU utilization (all-reduce pattern)
        training_demand = gpu_utilizations * self.cfg.server_uplink_Gbps * 0.7

        # Inference traffic: baseline proportional to diurnal
        inference_demand = (
            np.ones(self.n_racks) * self.cfg.server_uplink_Gbps * 0.15 * diurnal_factor
        )

        # Management traffic: constant low background
        mgmt_demand = np.ones(self.n_racks) * 0.1  # Gbps

        # Apply congestion burst multiplier
        total_demand = (training_demand + inference_demand + mgmt_demand) * self._congestion_multiplier

        # Add noise
        noise = self.rng.normal(0, load_variance * 0.5, size=self.n_racks)
        total_demand = np.clip(total_demand + noise, 0.1, self.cfg.server_uplink_Gbps * 0.99)

        return total_demand.astype(np.float32)

    # ------------------------------------------------------------------
    # ECMP routing (simplified)
    # ------------------------------------------------------------------

    def apply_ecmp_rebalance(
        self,
        traffic_per_rack: np.ndarray,
        n_paths: int = 4,
    ) -> np.ndarray:
        """
        Apply ECMP (Equal-Cost Multipath) load balancing.

        In ECMP, traffic is hashed across N equal-cost paths.
        Perfect ECMP: each path carries traffic/N.
        Real ECMP: hash collisions create imbalance (~10–20% variation).

        Reference: Raiciu et al., "MPTCP in Data Centers," SIGCOMM 2011.

        Args:
            traffic_per_rack: Offered load per rack [Gbps].
            n_paths: Number of ECMP paths.
        Returns:
            Effective load per path [Gbps] (accounting for hash imbalance).
        """
        # Imbalance factor: 1.0 = perfect balance, 1.2 = 20% worst-case
        # Ref: Alizadeh et al. "CONGA: Distributed Congestion-Aware Load Balancing"
        imbalance = 1.0 + 0.1 * self.rng.random(size=self.n_racks)
        per_path_load = (traffic_per_rack / n_paths) * imbalance
        return per_path_load.astype(np.float32)

    # ------------------------------------------------------------------
    # QoS model
    # ------------------------------------------------------------------

    def apply_qos_priority(
        self,
        traffic_per_rack: np.ndarray,
        qos_config: Dict[str, float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply QoS priority queuing (IEEE 802.1p / DSCP-based).

        Traffic classes and target allocations:
          EF (Expedited Forwarding): inference traffic (low latency, high priority)
          AF (Assured Forwarding):   training traffic (bandwidth-guaranteed)
          BE (Best Effort):          management, background

        Args:
            traffic_per_rack: Total offered load per rack [Gbps].
            qos_config: Dict with keys "ef_fraction", "af_fraction", "be_fraction".
        Returns:
            ef_load, af_load, be_load [Gbps] per rack.
        """
        ef_frac = qos_config.get("ef_fraction", 0.3)
        af_frac = qos_config.get("af_fraction", 0.6)
        be_frac = 1.0 - ef_frac - af_frac

        ef_load = traffic_per_rack * ef_frac
        af_load = traffic_per_rack * af_frac
        be_load = traffic_per_rack * be_frac

        return ef_load, af_load, be_load

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------

    def step(
        self,
        hour: float,
        gpu_utilizations: np.ndarray,
        routing_ecmp_paths: int,
        qos_priority: str,
        bandwidth_allocation: str,
        load_variance: float = 0.1,
    ) -> Dict:
        """
        Advance the network simulation by one timestep.

        Args:
            hour: Current time of day [0, 24).
            gpu_utilizations: GPU utilization per rack, for traffic generation.
            routing_ecmp_paths: ECMP path count for routing rebalance.
            qos_priority: QoS config name ("best_effort", "af", "ef").
            bandwidth_allocation: Traffic class allocation ("training", "inference", "balanced").
            load_variance: Noise magnitude for curriculum learning.
        Returns:
            Dict of network state variables and metrics.
        """
        self._sim_time_s += self.dt

        # Step congestion burst tracking
        if self._congestion_burst_active:
            self._congestion_burst_steps_remaining -= 1
            if self._congestion_burst_steps_remaining <= 0:
                self._congestion_burst_active = False
                self._congestion_multiplier = 1.0

        # Generate traffic demand
        traffic_Gbps = self.generate_traffic_Gbps(hour, gpu_utilizations, load_variance)

        # Apply ECMP routing
        effective_load_Gbps = self.apply_ecmp_rebalance(traffic_Gbps, routing_ecmp_paths)

        # Convert Gbps to packets/sec for queuing model
        packet_bits = self.cfg.packet_size_bytes * 8

        all_latencies_ms = []
        all_losses = []
        all_utils = []
        all_queue_depths = []

        for i in range(self.n_ports):
            port = self.port_states[i]

            # Arrival rate [packets/sec]
            lambda_pps = (effective_load_Gbps[i] * 1e9) / packet_bits

            # Service rate [packets/sec] based on link capacity
            mu_pps = self.mu_server_port

            # M/M/1/K queue analysis
            L, W_s, Pk, util = self.compute_mm1k_metrics(
                lambda_pps,
                mu_pps,
                K=self.cfg.queue_buffer_K,
            )

            # Convert latency to milliseconds
            W_ms = W_s * 1000.0

            # Update port state
            port.arrival_rate_Gbps = float(effective_load_Gbps[i])
            port.queue_depth = int(L)
            port.avg_latency_ms = float(W_ms)
            port.packet_loss_rate = float(Pk)
            port.utilization_pct = float(util * 100.0)

            all_latencies_ms.append(W_ms)
            all_losses.append(Pk)
            all_utils.append(util * 100.0)
            all_queue_depths.append(L)

        # Jitter: standard deviation of latency across ports
        latency_arr = np.array(all_latencies_ms)
        jitter_ms = float(np.std(latency_arr)) if len(latency_arr) > 1 else 0.0

        # SLA compliance
        inference_sla = self.cfg.max_inference_latency_ms
        sla_violations = int(np.sum(latency_arr > inference_sla))

        # Active flows estimate (simplified)
        mean_util = np.mean(all_utils)
        active_flows = int(mean_util * 10)  # Rough approximation

        # East-west ratio
        ew_ratio = 0.7  # Typical for AI workloads (more server-to-server)

        # Update global state
        ns = self.network_state
        ns.total_bandwidth_util_pct = float(np.mean(all_utils))
        ns.mean_latency_ms = float(np.mean(latency_arr))
        ns.packet_loss_pct = float(np.mean(all_losses) * 100.0)
        ns.east_west_ratio = ew_ratio
        ns.active_flows = active_flows
        ns.jitter_ms = jitter_ms
        ns.sla_violations = sla_violations

        return {
            "bandwidth_util_pct": np.array(all_utils, dtype=np.float32),
            "avg_latency_ms": np.array(all_latencies_ms, dtype=np.float32),
            "packet_loss_pct": np.array(all_losses, dtype=np.float32) * 100,
            "queue_depth": np.array(all_queue_depths, dtype=np.float32),
            "mean_bandwidth_util_pct": float(ns.total_bandwidth_util_pct),
            "mean_latency_ms": float(ns.mean_latency_ms),
            "mean_packet_loss_pct": float(ns.packet_loss_pct),
            "jitter_ms": float(jitter_ms),
            "active_flows": active_flows,
            "east_west_ratio": ew_ratio,
            "sla_violations": sla_violations,
            "sla_compliance_pct": float(
                (self.n_ports - sla_violations) / max(self.n_ports, 1) * 100.0
            ),
        }

    # ------------------------------------------------------------------
    # Fault injection
    # ------------------------------------------------------------------

    def inject_congestion_burst(self, multiplier: float, duration_steps: int) -> None:
        """
        Inject a traffic burst (congestion event).

        Simulates sudden traffic spike (e.g., job completion all-reduce flood).

        Args:
            multiplier: Traffic multiplier (e.g., 3.0 = 3× normal traffic).
            duration_steps: Number of timesteps the burst lasts.
        """
        self._congestion_burst_active = True
        self._congestion_multiplier = float(np.clip(multiplier, 1.0, 5.0))
        self._congestion_burst_steps_remaining = duration_steps

    def clear_congestion_fault(self) -> None:
        """Clear any active congestion fault."""
        self._congestion_burst_active = False
        self._congestion_multiplier = 1.0
        self._congestion_burst_steps_remaining = 0

    # ------------------------------------------------------------------
    # Observation vector
    # ------------------------------------------------------------------

    def get_obs_vector(self) -> np.ndarray:
        """
        Return flat observation vector for the networking domain.

        Layout:
          [bandwidth_util_pct × N, mean_latency_ms, mean_packet_loss_pct,
           mean_queue_depth, jitter_ms, sla_compliance_pct]
        """
        utils = np.array([p.utilization_pct for p in self.port_states])
        ns = self.network_state

        return np.concatenate([
            utils,
            [ns.mean_latency_ms,
             ns.packet_loss_pct,
             float(np.mean([p.queue_depth for p in self.port_states])),
             ns.jitter_ms,
             (self.n_ports - ns.sla_violations) / max(self.n_ports, 1) * 100.0],
        ]).astype(np.float32)

    @property
    def obs_dim(self) -> int:
        return self.n_ports + 5
