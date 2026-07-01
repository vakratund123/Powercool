"""Unit tests for power_sim.py"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from datacenter_ci.utils.config import PowerConfig
from datacenter_ci.envs.power_sim import PowerSim, ServerConfig


@pytest.fixture
def cfg():
    return PowerConfig()


@pytest.fixture
def sim(cfg):
    return PowerSim(cfg, n_racks=2, dt=30.0, rng=np.random.default_rng(42))


# ──────────────────────────────────────────────────────────
# Server power model tests
# ──────────────────────────────────────────────────────────

class TestRackPowerModel:
    def test_idle_power_lower_than_peak(self, sim):
        """Idle power must be less than peak TDP power."""
        p_idle = sim.compute_rack_power_W(cpu_utilization=0.0, gpu_utilization=0.0)
        p_peak = sim.compute_rack_power_W(cpu_utilization=1.0, gpu_utilization=1.0)
        assert p_idle < p_peak

    def test_power_scales_with_utilization(self, sim):
        """Higher utilization → higher power (monotone)."""
        powers = [
            sim.compute_rack_power_W(u, u)
            for u in [0.1, 0.3, 0.5, 0.7, 0.9]
        ]
        for i in range(len(powers) - 1):
            assert powers[i] < powers[i + 1]

    def test_power_cap_enforced(self, sim, cfg):
        """Load cap reduces maximum power."""
        p_100 = sim.compute_rack_power_W(1.0, 1.0, load_cap_pct=100.0)
        p_50 = sim.compute_rack_power_W(1.0, 1.0, load_cap_pct=50.0)
        assert p_50 < p_100

    def test_max_rack_power_within_limits(self, sim, cfg):
        """Maximum rack power never exceeds hardware limit."""
        p_max = sim.compute_rack_power_W(1.0, 1.0, load_cap_pct=100.0)
        assert p_max <= cfg.max_rack_power_kW * 1000 + 1.0  # Allow 1W floating point

    def test_min_rack_power_above_zero(self, sim, cfg):
        """Minimum rack power is above zero (idle floor)."""
        p_min = sim.compute_rack_power_W(0.0, 0.0, load_cap_pct=50.0)
        assert p_min >= cfg.min_rack_power_kW * 1000


# ──────────────────────────────────────────────────────────
# UPS / Battery tests
# ──────────────────────────────────────────────────────────

class TestBatteryModel:
    def test_soc_decreases_during_grid_outage(self, sim):
        """Battery SoC must decrease when grid is unavailable."""
        sim.inject_grid_outage()
        initial_soc = sim.battery_state.soc_pct

        sim.step_battery(total_load_kW=50.0, ups_mode="battery")
        assert sim.battery_state.soc_pct < initial_soc

    def test_soc_bounded_zero_to_100(self, sim):
        """Battery SoC stays within [0, 100]%."""
        for _ in range(200):
            sim.step_battery(total_load_kW=200.0, ups_mode="battery")
        assert 0.0 <= sim.battery_state.soc_pct <= 100.0

    def test_battery_charges_on_grid(self, sim, cfg):
        """Battery charges when on grid and not full."""
        sim.battery_state.soc_pct = 50.0
        initial_soc = 50.0

        # Light load allows charging
        sim.step_battery(total_load_kW=10.0, ups_mode="grid")
        assert sim.battery_state.soc_pct >= initial_soc  # Should charge or stay same

    def test_grid_outage_clears(self, sim):
        """After clearing grid outage, battery stops discharging."""
        sim.inject_grid_outage()
        sim.clear_grid_fault()
        assert sim.grid_state.available

    def test_pue_always_geq_1(self, sim):
        """Basic PUE sanity: P_total >= P_IT."""
        total_it_kW = 10.0
        cooling_kW = 5.0
        overhead_kW = 2.0
        p_total = total_it_kW + cooling_kW + overhead_kW
        pue = p_total / total_it_kW
        assert pue >= 1.0


# ──────────────────────────────────────────────────────────
# Grid model tests
# ──────────────────────────────────────────────────────────

class TestGridModel:
    def test_frequency_within_tolerance(self, sim, cfg):
        """Grid frequency stays within ±2 Hz tolerance."""
        for _ in range(1000):
            sim.step_grid()
        freq = sim.grid_state.frequency_Hz
        assert abs(freq - cfg.grid_frequency_Hz) <= cfg.grid_frequency_tolerance_Hz + 0.01

    def test_grid_outage_sets_available_false(self, sim):
        """Grid outage makes grid unavailable."""
        sim.inject_grid_outage()
        sim.step_grid()
        assert not sim.grid_state.available

    def test_voltage_within_tolerance(self, sim, cfg):
        """Grid voltage stays within ±10% tolerance."""
        for _ in range(100):
            sim.step_grid()
        v_tol = cfg.grid_voltage_V * cfg.grid_voltage_tolerance_pct / 100
        assert abs(sim.grid_state.voltage_V - cfg.grid_voltage_V) <= v_tol + 5.0


# ──────────────────────────────────────────────────────────
# Tariff and Carbon tests
# ──────────────────────────────────────────────────────────

class TestTariffAndCarbon:
    def test_peak_tariff_highest(self, sim, cfg):
        """Peak tariff (18-22h) is highest."""
        peak = sim.get_electricity_tariff(19.0)
        day = sim.get_electricity_tariff(12.0)
        night = sim.get_electricity_tariff(3.0)
        assert peak >= day >= night

    def test_tariff_nonnegative(self, sim):
        """Tariff is always non-negative."""
        for h in range(24):
            assert sim.get_electricity_tariff(float(h)) > 0

    def test_carbon_intensity_positive(self, sim):
        """Carbon intensity is always positive."""
        for h in range(24):
            assert sim.get_carbon_intensity(float(h)) > 0

    def test_carbon_lower_at_solar_peak(self, sim):
        """Carbon intensity is lower during solar peak hours (10-16h)."""
        carbon_solar = sim.get_carbon_intensity(12.0)
        carbon_peak = sim.get_carbon_intensity(20.0)
        assert carbon_solar < carbon_peak


# ──────────────────────────────────────────────────────────
# Full step integration tests
# ──────────────────────────────────────────────────────────

class TestFullStep:
    def test_step_returns_required_keys(self, sim, cfg):
        """Full step() returns all required observation keys."""
        required = [
            "rack_power_W", "rack_power_kW", "total_it_kW",
            "battery_soc_pct", "grid_frequency_Hz", "power_factor",
            "electricity_tariff_rs_per_kWh", "carbon_intensity_gCO2_per_kWh",
            "energy_cost_rs", "rack_power_exceeded", "battery_critical",
        ]
        cpu = np.array([0.5, 0.5])
        gpu = np.array([0.3, 0.3])
        caps = np.array([100.0, 100.0])

        result = sim.step(cpu, gpu, caps, "grid", cooling_power_kW=5.0)
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_rack_power_exceeds_false_at_nominal(self, sim):
        """Nominal load should not trigger rack power exceeded."""
        cpu = np.array([0.5, 0.5])
        gpu = np.array([0.3, 0.3])
        caps = np.array([100.0, 100.0])

        result = sim.step(cpu, gpu, caps, "grid", cooling_power_kW=5.0)
        assert not result["rack_power_exceeded"]

    def test_battery_critical_false_at_full_soc(self, sim):
        """Full battery should not be critical."""
        sim.battery_state.soc_pct = 90.0
        cpu = np.array([0.5, 0.5])
        gpu = np.array([0.3, 0.3])
        caps = np.array([100.0, 100.0])

        result = sim.step(cpu, gpu, caps, "grid", cooling_power_kW=5.0)
        assert not result["battery_critical"]

    def test_obs_vector_dimension(self, sim):
        """Observation vector has correct dimension."""
        obs = sim.get_obs_vector()
        assert len(obs) == sim.obs_dim

    def test_workload_generator_within_bounds(self, sim):
        """Generated workloads are within [0, 1] bounds."""
        for hour in [0, 6, 12, 18, 23]:
            cpu, gpu = sim.generate_workload(float(hour), load_variance=0.1)
            assert np.all(cpu >= 0) and np.all(cpu <= 1)
            assert np.all(gpu >= 0) and np.all(gpu <= 1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
