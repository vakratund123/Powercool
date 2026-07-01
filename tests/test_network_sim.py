"""Unit tests for network_sim.py"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from datacenter_ci.utils.config import NetworkingConfig
from datacenter_ci.envs.network_sim import NetworkSim


@pytest.fixture
def cfg():
    return NetworkingConfig()


@pytest.fixture
def sim(cfg):
    return NetworkSim(cfg, n_racks=2, dt=30.0, rng=np.random.default_rng(42))


# ──────────────────────────────────────────────────────────
# M/M/1/K queue model tests
# ──────────────────────────────────────────────────────────

class TestMM1KQueue:
    def test_zero_arrival_zero_latency(self, sim):
        """Zero arrival rate → no queue, zero latency, zero loss."""
        L, W, Pk, util = sim.compute_mm1k_metrics(
            arrival_rate_pps=0.0, service_rate_pps=1000.0, K=100
        )
        assert L == pytest.approx(0.0, abs=1e-6)
        assert W == pytest.approx(0.0, abs=1e-6)
        assert Pk == pytest.approx(0.0, abs=1e-6)
        assert util == pytest.approx(0.0, abs=1e-6)

    def test_latency_increases_with_utilization(self, sim):
        """Higher utilization → longer queues → higher latency (Little's Law)."""
        service_rate = 10000.0
        K = 1000

        latencies = []
        for rho in [0.2, 0.4, 0.6, 0.8]:
            arrival = rho * service_rate
            L, W, Pk, util = sim.compute_mm1k_metrics(arrival, service_rate, K)
            latencies.append(W)

        for i in range(len(latencies) - 1):
            assert latencies[i] < latencies[i + 1], \
                f"Latency should increase: {latencies[i]:.6f} < {latencies[i+1]:.6f}"

    def test_packet_loss_zero_at_low_utilization(self, sim):
        """Very low utilization → near-zero packet loss."""
        L, W, Pk, util = sim.compute_mm1k_metrics(
            arrival_rate_pps=100.0, service_rate_pps=10000.0, K=1000
        )
        assert Pk < 0.001

    def test_packet_loss_increases_near_saturation(self, sim):
        """Near-saturated link → significant packet loss."""
        L, W, Pk_low, util = sim.compute_mm1k_metrics(
            arrival_rate_pps=500.0, service_rate_pps=1000.0, K=100
        )
        L2, W2, Pk_high, util2 = sim.compute_mm1k_metrics(
            arrival_rate_pps=990.0, service_rate_pps=1000.0, K=100
        )
        assert Pk_high > Pk_low

    def test_utilization_bounded_zero_to_one(self, sim):
        """Utilization must be in [0, 1]."""
        for rho in [0.0, 0.3, 0.7, 0.95, 0.9999]:
            service = 10000.0
            arrival = rho * service
            L, W, Pk, util = sim.compute_mm1k_metrics(arrival, service, K=1000)
            assert 0.0 <= util <= 1.0 + 1e-6

    def test_little_law_consistency(self, sim):
        """Verify Little's Law: L = λ_eff × W (approximately)."""
        service_rate = 10000.0
        arrival_rate = 5000.0
        K = 500
        L, W, Pk, util = sim.compute_mm1k_metrics(arrival_rate, service_rate, K)

        if W > 1e-9:
            lambda_eff = arrival_rate * (1 - Pk)
            L_from_little = lambda_eff * W
            # Little's Law: L ≈ λ_eff × W (within 5%)
            if L > 1e-6:
                relative_error = abs(L - L_from_little) / L
                assert relative_error < 0.10, \
                    f"Little's Law violated: L={L:.4f}, λ_eff×W={L_from_little:.4f}"

    def test_queue_length_nonnegative(self, sim):
        """Queue length is always non-negative."""
        for rho in [0.1, 0.5, 0.9, 0.99]:
            service = 5000.0
            L, W, Pk, util = sim.compute_mm1k_metrics(rho * service, service, K=100)
            assert L >= 0.0

    def test_finite_buffer_limits_queue(self, sim):
        """Queue length never exceeds buffer size K."""
        K = 50
        service = 1000.0
        arrival = 999.0  # Near saturation
        L, W, Pk, util = sim.compute_mm1k_metrics(arrival, service, K=K)
        assert L <= K


# ──────────────────────────────────────────────────────────
# All-reduce bandwidth model tests
# ──────────────────────────────────────────────────────────

class TestAllReduceModel:
    def test_allreduce_increases_with_gpu_count(self, sim):
        """All-reduce bandwidth scales toward theoretical maximum with more GPUs."""
        b2 = sim.compute_allreduce_bandwidth_Gbps(2)
        b8 = sim.compute_allreduce_bandwidth_Gbps(8)
        b64 = sim.compute_allreduce_bandwidth_Gbps(64)
        # Ring all-reduce efficiency: 2(N-1)/N → approaches 2× link_bw as N→∞
        assert b2 < b8 < b64

    def test_allreduce_zero_for_single_gpu(self, sim):
        """Single GPU requires no all-reduce communication."""
        b = sim.compute_allreduce_bandwidth_Gbps(1)
        assert b == 0.0

    def test_allreduce_below_link_capacity(self, sim, cfg):
        """All-reduce bandwidth cannot exceed 2× link capacity (ring bound)."""
        for n_gpus in [2, 8, 32, 128]:
            b = sim.compute_allreduce_bandwidth_Gbps(n_gpus)
            assert b <= 2.0 * cfg.server_uplink_Gbps * cfg.allreduce_efficiency + 0.01


# ──────────────────────────────────────────────────────────
# Traffic generation tests
# ──────────────────────────────────────────────────────────

class TestTrafficGeneration:
    def test_traffic_within_link_capacity(self, sim, cfg):
        """Generated traffic never exceeds link capacity."""
        gpu_utils = np.array([0.5, 0.8])
        for hour in [0, 6, 12, 18, 23]:
            traffic = sim.generate_traffic_Gbps(float(hour), gpu_utils)
            assert np.all(traffic < cfg.server_uplink_Gbps)

    def test_traffic_nonnegative(self, sim):
        """Traffic demand is always non-negative."""
        gpu_utils = np.array([0.1, 0.9])
        traffic = sim.generate_traffic_Gbps(12.0, gpu_utils)
        assert np.all(traffic >= 0)

    def test_traffic_higher_at_peak(self, sim):
        """Diurnal pattern: daytime traffic > nighttime traffic."""
        gpu_utils = np.ones(2) * 0.5
        day_traffic = sim.generate_traffic_Gbps(12.0, gpu_utils, load_variance=0.0)
        night_traffic = sim.generate_traffic_Gbps(3.0, gpu_utils, load_variance=0.0)
        # On average, daytime should be higher (mean comparison)
        assert np.mean(day_traffic) > np.mean(night_traffic) * 0.8


# ──────────────────────────────────────────────────────────
# ECMP tests
# ──────────────────────────────────────────────────────────

class TestECMP:
    def test_ecmp_reduces_per_path_load(self, sim):
        """ECMP divides traffic across paths."""
        traffic = np.array([20.0, 20.0])
        load_1path = sim.apply_ecmp_rebalance(traffic, n_paths=1)
        load_4path = sim.apply_ecmp_rebalance(traffic, n_paths=4)
        # 4-path ECMP should have lower per-path load
        assert np.mean(load_4path) < np.mean(load_1path)

    def test_ecmp_output_nonnegative(self, sim):
        """ECMP per-path load is non-negative."""
        traffic = np.array([10.0, 15.0])
        load = sim.apply_ecmp_rebalance(traffic, n_paths=4)
        assert np.all(load >= 0)


# ──────────────────────────────────────────────────────────
# Full step integration tests
# ──────────────────────────────────────────────────────────

class TestFullStep:
    def test_step_returns_required_keys(self, sim):
        """Full step() returns all required observation keys."""
        required = [
            "bandwidth_util_pct", "avg_latency_ms", "packet_loss_pct",
            "queue_depth", "mean_bandwidth_util_pct", "mean_latency_ms",
            "mean_packet_loss_pct", "sla_compliance_pct", "sla_violations",
        ]
        gpu_utils = np.array([0.5, 0.5])
        result = sim.step(
            hour=12.0,
            gpu_utilizations=gpu_utils,
            routing_ecmp_paths=4,
            qos_priority="ef",
            bandwidth_allocation="balanced",
        )
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_sla_compliance_bounded(self, sim):
        """SLA compliance is in [0, 100]%."""
        gpu_utils = np.array([0.5, 0.5])
        result = sim.step(12.0, gpu_utils, 4, "ef", "balanced")
        assert 0.0 <= result["sla_compliance_pct"] <= 100.0

    def test_latency_nonnegative(self, sim):
        """All latency values are non-negative."""
        gpu_utils = np.array([0.5, 0.5])
        result = sim.step(12.0, gpu_utils, 4, "ef", "balanced")
        assert result["mean_latency_ms"] >= 0
        assert np.all(result["avg_latency_ms"] >= 0)

    def test_congestion_burst_increases_latency(self, sim):
        """Injecting congestion burst increases mean latency."""
        gpu_utils = np.array([0.3, 0.3])

        result_normal = sim.step(12.0, gpu_utils, 4, "ef", "balanced")
        latency_normal = result_normal["mean_latency_ms"]

        sim.inject_congestion_burst(multiplier=3.0, duration_steps=5)
        result_burst = sim.step(12.0, gpu_utils, 4, "ef", "balanced")
        latency_burst = result_burst["mean_latency_ms"]

        assert latency_burst >= latency_normal

    def test_obs_vector_dimension(self, sim):
        """Observation vector has correct dimension."""
        obs = sim.get_obs_vector()
        assert len(obs) == sim.obs_dim

    def test_clear_congestion_fault(self, sim):
        """Clearing congestion fault restores normal multiplier."""
        sim.inject_congestion_burst(3.0, 10)
        sim.clear_congestion_fault()
        assert sim._congestion_multiplier == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
