"""Unit tests for cooling_sim.py"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from datacenter_ci.utils.config import CoolingConfig
from datacenter_ci.envs.cooling_sim import CoolingSim


@pytest.fixture
def cfg():
    return CoolingConfig()


@pytest.fixture
def sim(cfg):
    return CoolingSim(cfg, n_racks=2, dt=30.0, rng=np.random.default_rng(42))


# ──────────────────────────────────────────────────────────
# Fan model tests
# ──────────────────────────────────────────────────────────

class TestFanModel:
    def test_fan_flow_proportional_to_speed(self, sim):
        """Airflow scales linearly with fan speed."""
        q50 = sim.compute_airflow_m3_per_s(50.0)
        q100 = sim.compute_airflow_m3_per_s(100.0)
        # At 50%, flow should be ~50% of max
        assert abs(q50 / q100 - 0.5) < 0.01

    def test_fan_power_cubic_law(self, sim):
        """Fan power scales as speed^3 (affinity law)."""
        p50 = sim.compute_fan_power_kW(50.0)
        p100 = sim.compute_fan_power_kW(100.0)
        ratio = p100 / p50
        # Should be 100^3 / 50^3 = 8×
        assert abs(ratio - 8.0) < 0.1

    def test_fan_minimum_speed_clamped(self, sim):
        """Fan speed below mechanical minimum returns min flow."""
        q_min_speed = sim.compute_airflow_m3_per_s(5.0)   # Below 20%
        q_min = sim.compute_airflow_m3_per_s(20.0)        # At minimum
        assert abs(q_min_speed - q_min) < 1e-6

    def test_fan_power_nonnegative(self, sim):
        """Fan power is always non-negative."""
        for speed in [0, 10, 20, 50, 100]:
            assert sim.compute_fan_power_kW(speed) >= 0


# ──────────────────────────────────────────────────────────
# CRAC model tests
# ──────────────────────────────────────────────────────────

class TestCRACModel:
    def test_cop_positive(self, sim):
        """COP is always positive."""
        cop = sim.compute_crac_cop(21.0, 35.0)
        assert cop > 0

    def test_cop_decreases_with_delta_T(self, sim):
        """Higher temperature lift → lower COP (thermodynamics)."""
        cop_small = sim.compute_crac_cop(21.0, 30.0)
        cop_large = sim.compute_crac_cop(21.0, 45.0)
        assert cop_small > cop_large

    def test_crac_power_equals_cooling_over_cop(self, sim):
        """P_CRAC = Q_cooling / COP (basic refrigeration identity)."""
        cooling_kW = 20.0
        cop = 3.0
        power_kW = sim.compute_crac_power_kW(cooling_kW, cop)
        assert abs(power_kW - cooling_kW / cop) < 1e-6

    def test_crac_output_scales_with_flow(self, sim, cfg):
        """Higher coolant flow → higher cooling output."""
        q_lo = sim.compute_crac_output_kW(10.0, cfg.coolant_supply_temp_C, 35.0)
        q_hi = sim.compute_crac_output_kW(50.0, cfg.coolant_supply_temp_C, 35.0)
        assert q_hi > q_lo

    def test_crac_output_zero_when_no_delta_T(self, sim, cfg):
        """No cooling when supply and return temperatures are equal."""
        q = sim.compute_crac_output_kW(30.0, 12.0, 12.0)  # No temperature difference
        assert q == pytest.approx(0.0, abs=1e-3)


# ──────────────────────────────────────────────────────────
# Thermal ODE tests
# ──────────────────────────────────────────────────────────

class TestThermalODE:
    def test_temperature_rises_without_cooling(self, sim, cfg):
        """Without airflow, temperature must rise under heat load."""
        # Disable airflow by setting fan to minimum
        sim.rack_states[0].fan_speed_pct = cfg.fan_min_speed_pct
        initial_outlet = sim.rack_states[0].outlet_temp

        # Apply high server load, minimal cooling
        sim.step_rack_thermal(0, Q_server_W=15000, supply_temp_C=35.0)
        assert sim.rack_states[0].outlet_temp >= initial_outlet

    def test_temperature_stable_at_equilibrium(self, sim, cfg):
        """At balanced Q_gen = Q_removed, temperature should be roughly stable."""
        # Run for many steps toward equilibrium
        for _ in range(100):
            sim.step_rack_thermal(0, Q_server_W=5000, supply_temp_C=21.0)

        # After convergence, change in one more step should be small
        t_before = sim.rack_states[0].outlet_temp
        sim.step_rack_thermal(0, Q_server_W=5000, supply_temp_C=21.0)
        t_after = sim.rack_states[0].outlet_temp

        assert abs(t_after - t_before) < 2.0  # <2°C change when near steady state

    def test_hotspot_above_outlet(self, sim):
        """Hotspot temperature must always be above outlet temperature."""
        for _ in range(10):
            sim.step_rack_thermal(0, Q_server_W=8000, supply_temp_C=21.0)
        assert sim.rack_states[0].hotspot_temp >= sim.rack_states[0].outlet_temp

    def test_inlet_above_supply(self, sim):
        """Inlet temperature must be >= supply temperature (recirculation)."""
        for _ in range(5):
            sim.step_rack_thermal(0, Q_server_W=5000, supply_temp_C=21.0)
        assert sim.rack_states[0].inlet_temp >= 21.0


# ──────────────────────────────────────────────────────────
# PUE tests
# ──────────────────────────────────────────────────────────

class TestPUE:
    def test_pue_always_geq_1(self, sim):
        """PUE must be ≥ 1.0 (cannot be more efficient than IT equipment alone)."""
        pue = sim.compute_pue(it_power_kW=10.0, cooling_power_kW=5.0)
        assert pue >= 1.0

    def test_pue_decreases_with_less_cooling(self, sim):
        """Lower cooling power relative to IT → better (lower) PUE."""
        pue_high_cooling = sim.compute_pue(it_power_kW=10.0, cooling_power_kW=8.0)
        pue_low_cooling = sim.compute_pue(it_power_kW=10.0, cooling_power_kW=2.0)
        assert pue_low_cooling < pue_high_cooling

    def test_pue_zero_it_returns_penalty(self, sim):
        """PUE is undefined when IT power = 0; should return penalty value."""
        pue = sim.compute_pue(it_power_kW=0.0, cooling_power_kW=5.0)
        assert pue > 1.0  # Returns penalty value (2.0)


# ──────────────────────────────────────────────────────────
# Full step integration test
# ──────────────────────────────────────────────────────────

class TestFullStep:
    def test_step_returns_required_keys(self, sim):
        """Full step() returns all required observation keys."""
        required_keys = [
            "inlet_temps", "outlet_temps", "hotspot_temps", "fan_speeds",
            "crac_setpoint", "pue", "thermal_runaway", "ashrae_violation",
        ]
        result = sim.step(
            rack_powers_W=np.array([5000.0, 5000.0]),
            fan_speed_deltas_pct=np.array([0.0, 0.0]),
            crac_setpoint_delta=0.0,
            coolant_flow_delta_pct=0.0,
        )
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_step_shapes(self, sim):
        """Observation arrays have correct shapes."""
        result = sim.step(
            rack_powers_W=np.array([5000.0, 5000.0]),
            fan_speed_deltas_pct=np.array([0.0, 0.0]),
            crac_setpoint_delta=0.0,
            coolant_flow_delta_pct=0.0,
        )
        assert result["inlet_temps"].shape == (2,)
        assert result["outlet_temps"].shape == (2,)
        assert result["fan_speeds"].shape == (2,)

    def test_no_thermal_runaway_at_nominal_load(self, sim):
        """Normal operating conditions should not trigger thermal runaway.
        
        Uses 2 kW (moderate load) at default fan speed. The cooling sim requires
        a few steps to reach steady-state from its initial conditions.
        """
        for _ in range(10):
            result = sim.step(
                rack_powers_W=np.array([2000.0, 2000.0]),
                fan_speed_deltas_pct=np.array([10.0, 10.0]),  # Ramp up fans first
                crac_setpoint_delta=0.0,
                coolant_flow_delta_pct=0.0,
            )
        assert not result["thermal_runaway"]

    def test_crac_setpoint_clamped(self, sim, cfg):
        """CRAC setpoint never goes below min or above max."""
        # Apply large negative delta repeatedly
        for _ in range(20):
            sim.step(
                rack_powers_W=np.array([1000.0, 1000.0]),
                fan_speed_deltas_pct=np.array([0.0, 0.0]),
                crac_setpoint_delta=-2.0,  # Max negative
                coolant_flow_delta_pct=0.0,
            )
        assert sim.system_state.crac_setpoint >= cfg.crac_min_setpoint_C

    def test_fan_speed_clamped(self, sim, cfg):
        """Fan speed never goes below minimum."""
        for _ in range(20):
            sim.step(
                rack_powers_W=np.array([1000.0, 1000.0]),
                fan_speed_deltas_pct=np.array([-10.0, -10.0]),
                crac_setpoint_delta=0.0,
                coolant_flow_delta_pct=0.0,
            )
        for state in sim.rack_states:
            assert state.fan_speed_pct >= cfg.fan_min_speed_pct

    def test_obs_vector_dimension(self, sim):
        """Observation vector has correct dimension."""
        obs = sim.get_obs_vector()
        assert len(obs) == sim.obs_dim

    def test_fault_injection_reduces_cooling(self, sim):
        """Injecting CRAC fault reduces effective cooling capacity."""
        sim.inject_crac_fault(0.5)

        # Under fault, CRAC output should be limited
        q_faulted = sim.compute_crac_output_kW(30.0, 12.0, 35.0)
        sim.clear_fault()
        q_normal = sim.compute_crac_output_kW(30.0, 12.0, 35.0)

        assert q_faulted <= q_normal


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
