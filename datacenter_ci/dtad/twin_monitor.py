"""
Control Intelligence — Digital Twin Shadow Monitor
AI7 Private Limited

The DTAD (Digital Twin Anomaly Detector) runs a shadow copy of the physics
simulation in parallel with live system readings. It computes prediction
error between the digital twin's expected state and actual sensor readings.

When divergence exceeds configured thresholds, the anomaly detector triggers
an alert with an anomaly score, timestamp, affected sensors, and recommended
corrective action.

Architecture:
  Real System ──→ Sensor readings (x_real)
                        ↓
  Digital Twin ──→ Predicted readings (x_pred) given same actions
                        ↓
                Divergence: Δ = x_real - x_pred
                        ↓
                Anomaly Scorer → alert if score > threshold

The digital twin is updated each step with a configurable Kalman-like
fusion factor to track slow drift (shadow twin adapts to reality slowly).

Reference:
  Grieves, M., "Digital Twin: Manufacturing Excellence through Virtual
  Factory Replication," 2014. (Original digital twin concept)
  
  Jiang, J. et al., "Digital Twin-based Anomaly Detection in Data Centers,"
  IEEE Access, 2022.
"""
from __future__ import annotations

import json
import time
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..envs.cooling_sim import CoolingSim
from ..envs.power_sim import PowerSim
from ..envs.network_sim import NetworkSim
from ..utils.config import Config, load_config


@dataclass
class TwinDivergence:
    """Divergence report between real and digital twin states."""
    timestamp_s: float
    step: int
    # Per-domain raw divergences
    cooling_delta: np.ndarray  # |real - predicted| per cooling variable
    power_delta: np.ndarray
    network_delta: np.ndarray
    # Aggregate
    max_cooling_delta: float
    max_power_delta: float
    max_network_delta: float
    # Normalized score (0 = identical, 1 = maximum divergence)
    normalized_score: float


class DigitalTwinMonitor:
    """
    Shadow digital twin that mirrors the live data center state.

    Maintains parallel copies of all three physics simulators.
    At each step:
      1. Receives real sensor readings (or sim readings in training).
      2. Steps the digital twin with the same action.
      3. Computes per-variable divergence.
      4. Applies slow Kalman-like fusion: twin tracks real with gain α.
      5. Returns TwinDivergence for anomaly scoring.

    Kalman fusion factor:
      x_twin(t+1) = (1-α) × x_twin_pred(t+1) + α × x_real(t+1)
      α = 0.05 (5% fusion per step) → twin adapts to drift over ~20 steps

    Args:
        config: Full Config object.
        n_racks: Number of racks.
        dt: Simulation timestep.
        twin_fusion_alpha: Kalman fusion factor [0, 1].
                           0 = twin runs open-loop (pure prediction).
                           1 = twin always matches real (no divergence detection).
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        n_racks: int = 1,
        dt: float = 30.0,
        twin_fusion_alpha: float = 0.05,
        seed: int = 42,
    ):
        self.cfg = config or load_config()
        self.n_racks = n_racks
        self.dt = dt
        self.alpha = twin_fusion_alpha
        self._step = 0
        self._start_time = time.time()

        rng = np.random.default_rng(seed)

        # Shadow twin physics simulators (no noise — deterministic prediction)
        self.twin_cooling = CoolingSim(
            self.cfg.cooling, n_racks=n_racks, dt=dt,
            rng=np.random.default_rng(0),  # Deterministic twin
        )
        self.twin_power = PowerSim(
            self.cfg.power, n_racks=n_racks, dt=dt,
            rng=np.random.default_rng(0),
        )
        self.twin_network = NetworkSim(
            self.cfg.networking, n_racks=n_racks, dt=dt,
            rng=np.random.default_rng(0),
        )

        # Normalization reference ranges for divergence scoring
        # These are the expected natural variation ranges under normal operation
        self._cooling_ranges = np.array([
            5.0,   # inlet_temp: ±5°C normal variation
            8.0,   # outlet_temp: ±8°C
            20.0,  # fan_speed: ±20%
        ] * n_racks + [2.0, 5.0, 10.0, 0.5, 5.0])  # global cooling vars

        self._power_ranges = np.array(
            [5.0] * n_racks  # rack_power: ±5 kW
            + [10.0, 0.5, 0.1, 2.0, 100.0]  # global power vars
        )

        self._network_ranges = np.array(
            [20.0] * n_racks  # bandwidth_util: ±20%
            + [0.5, 1.0, 100.0, 0.2, 20.0]  # global network vars
        )

        # History for trend analysis
        self._divergence_history: List[TwinDivergence] = []
        self._max_history = 1000

    def reset(self) -> None:
        """Reset twin simulators and divergence history."""
        self.twin_cooling.reset()
        self.twin_power.reset()
        self.twin_network.reset()
        self._divergence_history = []
        self._step = 0

    def step(
        self,
        # Real sensor readings (from live system or training env)
        real_cooling_obs: np.ndarray,
        real_power_obs: np.ndarray,
        real_network_obs: np.ndarray,
        # Same action applied to live system
        action: np.ndarray,
        # Context for twin simulation
        rack_powers_W: np.ndarray,
        cpu_util: np.ndarray,
        gpu_util: np.ndarray,
        current_hour: float,
        ups_mode: str = "grid",
    ) -> TwinDivergence:
        """
        Step the digital twin and compute divergence from real readings.

        Args:
            real_cooling_obs: Real cooling observation vector.
            real_power_obs: Real power observation vector.
            real_network_obs: Real network observation vector.
            action: MultiDiscrete action applied to real system.
            rack_powers_W: Real rack power readings [W].
            cpu_util, gpu_util: Real utilization readings.
            current_hour: Current time of day.
            ups_mode: Current UPS mode.
        Returns:
            TwinDivergence report.
        """
        from ..envs.datacenter_env import (
            FAN_SPEED_DELTAS, CRAC_SETPOINT_DELTAS, COOLANT_FLOW_DELTAS,
            LOAD_CAP_VALUES, UPS_MODES, ECMP_PATHS, QOS_PRIORITIES, BW_ALLOCATIONS,
        )

        self._step += 1

        # Decode action for twin
        fan_delta = FAN_SPEED_DELTAS[int(action[0])]
        crac_delta = CRAC_SETPOINT_DELTAS[int(action[1])]
        coolant_delta = COOLANT_FLOW_DELTAS[int(action[2])]
        load_cap = LOAD_CAP_VALUES[int(action[3])]
        ups_mode_str = UPS_MODES[int(action[4])]
        ecmp_paths = ECMP_PATHS[int(action[6])]
        qos = QOS_PRIORITIES[int(action[7])]
        bw_alloc = BW_ALLOCATIONS[int(action[8])]

        fan_deltas_arr = np.full(self.n_racks, fan_delta)
        load_caps_arr = np.full(self.n_racks, load_cap)

        # Step twin cooling
        twin_cooling_info = self.twin_cooling.step(
            rack_powers_W=rack_powers_W,
            fan_speed_deltas_pct=fan_deltas_arr,
            crac_setpoint_delta=crac_delta,
            coolant_flow_delta_pct=coolant_delta,
        )
        twin_cooling_obs = self.twin_cooling.get_obs_vector()

        # Step twin power
        twin_power_info = self.twin_power.step(
            cpu_utilizations=cpu_util,
            gpu_utilizations=gpu_util,
            load_caps_pct=load_caps_arr,
            ups_mode=ups_mode_str,
            cooling_power_kW=self.twin_cooling.system_state.crac_power_kW,
        )
        twin_power_obs = self.twin_power.get_obs_vector()

        # Step twin network
        twin_network_info = self.twin_network.step(
            hour=current_hour,
            gpu_utilizations=gpu_util,
            routing_ecmp_paths=ecmp_paths,
            qos_priority=qos,
            bandwidth_allocation=bw_alloc,
            load_variance=0.1,  # Twin uses fixed variance (no curriculum noise)
        )
        twin_network_obs = self.twin_network.get_obs_vector()

        # Compute divergence
        cool_delta = np.abs(real_cooling_obs[:len(twin_cooling_obs)] - twin_cooling_obs)
        pow_delta = np.abs(real_power_obs[:len(twin_power_obs)] - twin_power_obs)
        net_delta = np.abs(real_network_obs[:len(twin_network_obs)] - twin_network_obs)

        # Normalize by expected ranges
        cool_norm = cool_delta / (self._cooling_ranges[:len(cool_delta)] + 1e-8)
        pow_norm = pow_delta / (self._power_ranges[:len(pow_delta)] + 1e-8)
        net_norm = net_delta / (self._network_ranges[:len(net_delta)] + 1e-8)

        # Aggregate normalized divergence score [0, 1]
        normalized_score = float(
            0.4 * np.mean(cool_norm) + 0.35 * np.mean(pow_norm) + 0.25 * np.mean(net_norm)
        )
        normalized_score = float(np.clip(normalized_score, 0.0, 1.0))

        divergence = TwinDivergence(
            timestamp_s=time.time() - self._start_time,
            step=self._step,
            cooling_delta=cool_delta,
            power_delta=pow_delta,
            network_delta=net_delta,
            max_cooling_delta=float(np.max(cool_delta)),
            max_power_delta=float(np.max(pow_delta)),
            max_network_delta=float(np.max(net_delta)),
            normalized_score=normalized_score,
        )

        # Kalman fusion: twin slowly adapts toward real readings
        # This prevents accumulating prediction error from model mismatch
        if self.alpha > 0:
            self._fuse_twin_to_real(real_cooling_obs, real_power_obs, real_network_obs)

        # Track history
        self._divergence_history.append(divergence)
        if len(self._divergence_history) > self._max_history:
            self._divergence_history.pop(0)

        return divergence

    def _fuse_twin_to_real(
        self,
        real_cooling_obs: np.ndarray,
        real_power_obs: np.ndarray,
        real_network_obs: np.ndarray,
    ) -> None:
        """
        Kalman-like fusion: nudge twin state toward real state.

        Prevents twin from drifting too far in long-running deployments.
        x_twin_fused = (1-α) × x_twin_predicted + α × x_real
        """
        # Cooling: fuse inlet temps and outlet temps
        for i, state in enumerate(self.twin_cooling.rack_states):
            # Extract per-rack values from real obs (layout: [inlets, outlets, fans, ...]
            n = self.n_racks
            if i < len(real_cooling_obs):
                real_inlet = real_cooling_obs[i]
                real_outlet = real_cooling_obs[n + i] if n + i < len(real_cooling_obs) else state.outlet_temp
                state.inlet_temp = (1 - self.alpha) * state.inlet_temp + self.alpha * real_inlet
                state.outlet_temp = (1 - self.alpha) * state.outlet_temp + self.alpha * real_outlet

    def get_recent_trend(self, window: int = 10) -> Dict:
        """
        Analyze recent divergence trend.

        Returns:
            Dict with mean_score, max_score, trend_direction, and anomaly_flag.
        """
        if len(self._divergence_history) < 2:
            return {"mean_score": 0.0, "max_score": 0.0, "trend": "stable", "anomaly": False}

        recent = self._divergence_history[-window:]
        scores = [d.normalized_score for d in recent]
        mean_score = float(np.mean(scores))
        max_score = float(np.max(scores))

        # Trend: compare first half vs second half
        if len(scores) >= 4:
            first_half = np.mean(scores[: len(scores) // 2])
            second_half = np.mean(scores[len(scores) // 2 :])
            trend = "increasing" if second_half > first_half * 1.1 else (
                "decreasing" if second_half < first_half * 0.9 else "stable"
            )
        else:
            trend = "stable"

        return {
            "mean_score": mean_score,
            "max_score": max_score,
            "trend": trend,
            "anomaly": max_score > self.cfg.dtad.ensemble_alert_threshold,
        }

    def save_divergence_log(self, path: Path) -> None:
        """Save divergence history to JSON for offline analysis."""
        log = [
            {
                "step": d.step,
                "timestamp_s": d.timestamp_s,
                "max_cooling_delta": d.max_cooling_delta,
                "max_power_delta": d.max_power_delta,
                "max_network_delta": d.max_network_delta,
                "normalized_score": d.normalized_score,
            }
            for d in self._divergence_history
        ]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(log, f, indent=2)
