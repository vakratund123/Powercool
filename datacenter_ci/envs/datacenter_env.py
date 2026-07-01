"""
Control Intelligence — Main Data Center Gymnasium Environment
AI7 Private Limited

Unified Gymnasium environment that wraps all three physics simulators
(cooling, power, networking) into a single closed-loop RL environment.

Observation space: Flattened Dict containing per-rack cooling, power,
  and networking state variables plus global context.

Action space: MultiDiscrete — one discrete sub-action per control variable:
  [fan_speed, crac_setpoint, coolant_flow, load_cap, ups_mode,
   demand_response, ecmp_paths, qos_priority, bw_allocation] per agent step.

Reward: Multi-objective (cooling safety + energy efficiency + network SLA)
  with hard penalty terms for constraint violations.

Register with Gymnasium:
  gymnasium.register(id="DataCenterEnv-v1", entry_point="datacenter_ci.envs:DataCenterEnv")
"""
from __future__ import annotations

import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Any, Dict, Optional, Tuple

from .cooling_sim import CoolingSim
from .power_sim import PowerSim
from .network_sim import NetworkSim
from .fault_injector import FaultInjector
from ..utils.config import Config, load_config
from ..utils.normalizer import ObservationNormalizer


# ---------------------------------------------------------------------------
# Action space definitions
# ---------------------------------------------------------------------------

# Fan speed deltas: [-10, -5, 0, +5, +10] %
FAN_SPEED_DELTAS = np.array([-10.0, -5.0, 0.0, 5.0, 10.0])

# CRAC setpoint deltas: [-2, -1, 0, +1, +2] °C
CRAC_SETPOINT_DELTAS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

# Coolant flow deltas: [-5, 0, +5] %
COOLANT_FLOW_DELTAS = np.array([-5.0, 0.0, 5.0])

# Load cap per rack: [50, 60, 70, 80, 90, 100] %
LOAD_CAP_VALUES = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 100.0])

# UPS mode: [grid, battery, hybrid]
UPS_MODES = ["grid", "battery", "hybrid"]

# Demand response: [participate, opt_out]
DEMAND_RESPONSE = [True, False]

# ECMP path count: [1, 2, 4, 8]
ECMP_PATHS = [1, 2, 4, 8]

# QoS priority: [best_effort, af, ef]
QOS_PRIORITIES = ["best_effort", "af", "ef"]

# Bandwidth allocation: [training, inference, balanced]
BW_ALLOCATIONS = ["training", "inference", "balanced"]


class DataCenterEnv(gym.Env):
    """
    Physics-accurate data center RL environment with joint Cooling + Power + Network control.

    Observation Space (flattened, normalized to ~[-5, 5]):
      Cooling per rack: inlet_temp, outlet_temp, fan_speed
      Cooling global:   crac_setpoint, coolant_flow, humidity, pue, ambient_temp
      Power per rack:   rack_power_kW
      Power global:     battery_soc, grid_freq, power_factor, tariff, carbon
      Network per rack: bandwidth_util_pct
      Network global:   mean_latency_ms, packet_loss_pct, mean_queue_depth, jitter, sla_compliance
      Time:             sin(hour), cos(hour), sin(dow), cos(dow)

    Action Space (MultiDiscrete):
      [fan_delta(5), crac_delta(5), coolant_delta(3), load_cap(6),
       ups_mode(3), demand_response(2), ecmp_paths(4), qos(3), bw_alloc(3)]
      Total: 9 sub-actions (note: fan_delta is shared for all racks in Phase 1;
             per-rack control enabled in Phase 2+)

    Args:
        config: Full Config object. Defaults to loading configs/default.yaml.
        n_racks: Override number of racks (curriculum-controlled).
        active_domains: Which domains are active ["cooling", "power", "networking"].
        fault_injection: Whether to enable fault injection.
        fault_prob: Per-episode fault probability.
        load_variance: Workload variance (curriculum difficulty).
        start_hour: Starting time of day [0, 24).
        seed: Random seed for reproducibility.
    """

    metadata = {"render_modes": ["human", "ascii", "rgb_array"]}

    def __init__(
        self,
        config: Optional[Config] = None,
        n_racks: Optional[int] = None,
        active_domains: Optional[list] = None,
        fault_injection: bool = False,
        fault_prob: float = 0.0,
        load_variance: float = 0.1,
        start_hour: float = 8.0,
        seed: Optional[int] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        self.cfg = config or load_config()
        self.n_racks = n_racks or self.cfg.environment.n_racks
        self.active_domains = active_domains or ["cooling", "power", "networking"]
        self.fault_injection = fault_injection
        self.fault_prob = fault_prob
        self.load_variance = load_variance
        self.start_hour = start_hour
        self.render_mode = render_mode
        self.dt = self.cfg.environment.dt_seconds

        # Random generator (seeded for reproducibility)
        self._np_rng = np.random.default_rng(seed)

        # Initialize physics simulators
        self.cooling_sim = CoolingSim(
            self.cfg.cooling,
            n_racks=self.n_racks,
            dt=self.dt,
            rng=np.random.default_rng(self._np_rng.integers(0, 2**31)),
        )
        self.power_sim = PowerSim(
            self.cfg.power,
            n_racks=self.n_racks,
            dt=self.dt,
            rng=np.random.default_rng(self._np_rng.integers(0, 2**31)),
        )
        self.network_sim = NetworkSim(
            self.cfg.networking,
            n_racks=self.n_racks,
            dt=self.dt,
            rng=np.random.default_rng(self._np_rng.integers(0, 2**31)),
        )
        self.fault_injector = FaultInjector(
            self.cfg.faults,
            n_racks=self.n_racks,
            rng=np.random.default_rng(self._np_rng.integers(0, 2**31)),
        )

        # Observation and action spaces
        obs_dim = self._compute_obs_dim()
        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # MultiDiscrete action space:
        # [fan_delta, crac_delta, coolant_delta, load_cap, ups_mode,
        #  demand_response, ecmp_paths, qos_priority, bw_allocation]
        self.action_space = spaces.MultiDiscrete([
            len(FAN_SPEED_DELTAS),        # 5: fan speed delta
            len(CRAC_SETPOINT_DELTAS),    # 5: CRAC setpoint delta
            len(COOLANT_FLOW_DELTAS),     # 3: coolant flow delta
            len(LOAD_CAP_VALUES),         # 6: load cap
            len(UPS_MODES),               # 3: UPS mode
            len(DEMAND_RESPONSE),         # 2: demand response
            len(ECMP_PATHS),              # 4: ECMP paths
            len(QOS_PRIORITIES),          # 3: QoS priority
            len(BW_ALLOCATIONS),          # 3: bandwidth allocation
        ])

        # Observation normalizer (Welford's running mean/std)
        self.normalizer = ObservationNormalizer(
            obs_dim=obs_dim,
            warmup_steps=1000,
        )

        # Episode tracking
        self._episode_step = 0
        self._episode_rewards = []
        self._episode_info: Dict = {}
        self._thermal_runaway_occurred = False

        # Time
        self._current_hour = start_hour
        self._current_day = 0  # Day of week (0=Monday)

        # Previous state for reward shaping
        self._prev_pue: float = 1.5
        self._prev_peak_temp: float = 25.0

    def _compute_obs_dim(self) -> int:
        """Compute total observation dimension."""
        # Cooling: 3 per-rack (inlet, outlet, fan) + 5 global
        cooling_dim = 3 * self.n_racks + 5
        # Power: 1 per-rack (power_kW) + 5 global
        power_dim = self.n_racks + 5
        # Network: 1 per-rack (util_pct) + 5 global
        network_dim = self.n_racks + 5
        # Time context: sin(hour), cos(hour), sin(dow), cos(dow)
        time_dim = 4
        return cooling_dim + power_dim + network_dim + time_dim

    def _get_time_encoding(self) -> np.ndarray:
        """
        Encode time of day and day of week using sine/cosine.

        This ensures the agent receives continuous time context that
        wraps correctly (hour 23 → hour 0 is close, not far).

        Reference: Vaswani et al., "Attention Is All You Need" (2017) — 
        positional encoding concept applied to time.
        """
        hour_phase = 2 * np.pi * self._current_hour / 24.0
        dow_phase = 2 * np.pi * (self._current_day % 7) / 7.0
        return np.array([
            np.sin(hour_phase),
            np.cos(hour_phase),
            np.sin(dow_phase),
            np.cos(dow_phase),
        ], dtype=np.float32)

    def _build_observation(
        self,
        cooling_obs: np.ndarray,
        power_obs: np.ndarray,
        network_obs: np.ndarray,
    ) -> np.ndarray:
        """Concatenate domain observations and time encoding into one flat vector."""
        time_enc = self._get_time_encoding()
        raw_obs = np.concatenate([cooling_obs, power_obs, network_obs, time_enc])
        return self.normalizer.update_and_normalize(raw_obs)

    # ------------------------------------------------------------------
    # Reward function
    # ------------------------------------------------------------------

    def _compute_reward(
        self,
        cooling_info: Dict,
        power_info: Dict,
        network_info: Dict,
        fault_info: Dict,
    ) -> Tuple[float, Dict]:
        """
        Compute multi-objective reward.

        R_total = w1×R_cooling + w2×R_power + w3×R_network + R_penalty

        R_cooling = -α × max(0, T_hotspot - T_threshold) + β × (1/PUE)
        R_power   = -γ × energy_cost + δ × (1 - carbon_norm) - ε × |load_variance|
        R_network = -ζ × latency_norm - η × packet_loss + θ × bandwidth_efficiency

        R_penalty = hard negative rewards for constraint violations.

        Reward shaping:
          Φ(s) = potential function = -T_hotspot - PUE
          Shaping: F = γ × Φ(s') - Φ(s)
          (Ng et al., 1999 — policy invariance under reward transformations)
        """
        rc = self.cfg.reward

        # --- Cooling reward ---
        peak_hotspot = cooling_info.get("peak_hotspot_temp", 40.0)
        pue = cooling_info.get("pue", 1.5)

        R_cooling = (
            -rc.alpha_hotspot * max(0.0, peak_hotspot - self.cfg.cooling.hotspot_alarm_C)
            + rc.beta_pue * (1.0 / max(pue, 1.01))
        )

        # --- Power reward ---
        energy_cost = power_info.get("energy_cost_rs", 0.0)
        carbon = power_info.get("carbon_intensity_gCO2_per_kWh", 720.0)
        # Normalize carbon: 0 = peak (820), 1 = min (640)
        carbon_norm = (carbon - 640.0) / (820.0 - 640.0)
        carbon_norm = float(np.clip(carbon_norm, 0.0, 1.0))

        rack_powers = power_info.get("rack_power_kW", np.zeros(self.n_racks))
        load_variance = float(np.std(rack_powers))

        R_power = (
            -rc.gamma_energy_cost * energy_cost
            + rc.delta_carbon * (1.0 - carbon_norm)
            - rc.epsilon_variance * load_variance
        )

        # --- Network reward ---
        mean_latency = network_info.get("mean_latency_ms", 0.5)
        packet_loss = network_info.get("mean_packet_loss_pct", 0.0)
        bw_util = network_info.get("mean_bandwidth_util_pct", 20.0)

        # Normalize latency: 0 = 0ms, 1 = 2×SLA threshold
        latency_norm = min(mean_latency / (2 * self.cfg.networking.max_inference_latency_ms), 1.0)
        # Bandwidth efficiency: how well utilized is the network (up to ~80% is ideal)
        bw_efficiency = min(bw_util / 80.0, 1.0)

        R_network = (
            -rc.zeta_latency * latency_norm
            - rc.eta_packet_loss * (packet_loss / 100.0)
            + rc.theta_bandwidth * bw_efficiency
        )

        # --- Weighted combination ---
        R_domains = (
            rc.w_cooling * R_cooling
            + rc.w_power * R_power
            + rc.w_network * R_network
        )

        # --- Hard penalties ---
        R_penalty = 0.0

        # Thermal runaway
        if cooling_info.get("thermal_runaway", False):
            R_penalty += rc.penalty_thermal_runaway
            self._thermal_runaway_occurred = True

        # Rack power exceeded
        if power_info.get("rack_power_exceeded", False):
            R_penalty += rc.penalty_rack_power_exceeded

        # Battery critical
        if power_info.get("battery_critical", False):
            R_penalty += rc.penalty_battery_critical

        # SLA violations (network latency)
        if network_info.get("sla_violations", 0) > 0:
            R_penalty += rc.penalty_sla_violated * (
                network_info["sla_violations"] / max(self.n_racks, 1)
            )

        # ASHRAE inlet temperature violation
        if cooling_info.get("ashrae_violation", False):
            R_penalty += -100.0 * np.sum([
                max(0, t - self.cfg.cooling.max_inlet_temp_C)
                for t in cooling_info.get("inlet_temps", [])
            ])

        # --- Reward shaping (potential-based) ---
        # Φ(s) = -(T_hotspot / T_alarm) - (PUE - 1.0)
        Phi_s_prime = -(peak_hotspot / self.cfg.cooling.hotspot_alarm_C) - (pue - 1.0)
        Phi_s = -(self._prev_peak_temp / self.cfg.cooling.hotspot_alarm_C) - (self._prev_pue - 1.0)
        shaping = rc.shaping_gamma * Phi_s_prime - Phi_s
        shaping = float(np.clip(shaping, -5.0, 5.0))  # Bound shaping to prevent dominance

        self._prev_pue = pue
        self._prev_peak_temp = peak_hotspot

        R_total = R_domains + R_penalty + 0.1 * shaping

        reward_breakdown = {
            "R_cooling": float(R_cooling),
            "R_power": float(R_power),
            "R_network": float(R_network),
            "R_penalty": float(R_penalty),
            "R_shaping": float(shaping),
            "R_total": float(R_total),
        }

        return float(R_total), reward_breakdown

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)

        # Randomize start hour (diurnal diversity during training)
        start_hour = options.get("start_hour", self.start_hour) if options else self.start_hour
        if options and options.get("random_start_hour", False):
            start_hour = float(self._np_rng.uniform(0, 24))
        self._current_hour = start_hour

        # Reset all simulators
        self.cooling_sim.reset()
        self.power_sim.reset(start_hour=start_hour)
        self.network_sim.reset()
        self.fault_injector.reset()

        # Episode tracking
        self._episode_step = 0
        self._episode_rewards = []
        self._thermal_runaway_occurred = False
        self._prev_pue = 1.5
        self._prev_peak_temp = 25.0

        # Inject episode-level faults (if enabled)
        self.fault_injector.maybe_inject_faults(
            self.fault_injection,
            self.fault_prob,
        )

        # Step all simulators once to get initial observations
        cpu_util, gpu_util = self.power_sim.generate_workload(self._current_hour, self.load_variance)
        rack_powers_W = np.array([
            self.power_sim.compute_rack_power_W(cpu_util[i], gpu_util[i], 100.0)
            for i in range(self.n_racks)
        ], dtype=np.float32)

        cooling_obs = self.cooling_sim.get_obs_vector()
        power_obs = self.power_sim.get_obs_vector()
        network_obs = self.network_sim.get_obs_vector()

        obs = self._build_observation(cooling_obs, power_obs, network_obs)

        info = {
            "episode_step": 0,
            "n_racks": self.n_racks,
            "start_hour": start_hour,
            "active_domains": self.active_domains,
        }
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one control timestep.

        Args:
            action: MultiDiscrete action vector of shape (9,).
                    [fan_delta_idx, crac_delta_idx, coolant_delta_idx, load_cap_idx,
                     ups_mode_idx, demand_response_idx, ecmp_paths_idx,
                     qos_priority_idx, bw_alloc_idx]
        Returns:
            observation: Normalized flat observation vector.
            reward: Scalar reward.
            terminated: True if thermal runaway (catastrophic failure).
            truncated: True if max episode steps reached.
            info: Dict with physics metrics and reward breakdown.
        """
        self._episode_step += 1

        # Decode MultiDiscrete action
        fan_delta_idx = int(action[0])
        crac_delta_idx = int(action[1])
        coolant_delta_idx = int(action[2])
        load_cap_idx = int(action[3])
        ups_mode_idx = int(action[4])
        # demand_response_idx = int(action[5])  # Reserved for future use
        ecmp_paths_idx = int(action[6])
        qos_priority_idx = int(action[7])
        bw_alloc_idx = int(action[8])

        fan_speed_delta = FAN_SPEED_DELTAS[fan_delta_idx]
        crac_setpoint_delta = CRAC_SETPOINT_DELTAS[crac_delta_idx]
        coolant_flow_delta_pct = COOLANT_FLOW_DELTAS[coolant_delta_idx]
        load_cap_pct = LOAD_CAP_VALUES[load_cap_idx]
        ups_mode = UPS_MODES[ups_mode_idx]
        ecmp_paths = ECMP_PATHS[ecmp_paths_idx]
        qos_priority = QOS_PRIORITIES[qos_priority_idx]
        bw_allocation = BW_ALLOCATIONS[bw_alloc_idx]

        # Fan delta applies uniformly to all racks (Phase 1)
        # In Phase 2+, this can be extended to per-rack control
        fan_speed_deltas = np.full(self.n_racks, fan_speed_delta, dtype=np.float32)
        load_caps = np.full(self.n_racks, load_cap_pct, dtype=np.float32)

        # Generate workload for this step
        cpu_util, gpu_util = self.power_sim.generate_workload(self._current_hour, self.load_variance)

        # Advance fault injector (applies/clears fault effects)
        fault_info = self.fault_injector.step(
            self.cooling_sim, self.power_sim, self.network_sim
        )

        # Compute rack power from workload
        rack_powers_W = np.array([
            self.power_sim.compute_rack_power_W(
                cpu_util[i], gpu_util[i], load_caps[i]
            )
            for i in range(self.n_racks)
        ], dtype=np.float32)

        # Step power simulation (must run before cooling to get cooling_power)
        power_info = self.power_sim.step(
            cpu_utilizations=cpu_util,
            gpu_utilizations=gpu_util,
            load_caps_pct=load_caps,
            ups_mode=ups_mode,
            cooling_power_kW=self.cooling_sim.system_state.crac_power_kW,
        )

        # Step cooling simulation
        cooling_info = self.cooling_sim.step(
            rack_powers_W=rack_powers_W,
            fan_speed_deltas_pct=fan_speed_deltas,
            crac_setpoint_delta=crac_setpoint_delta,
            coolant_flow_delta_pct=coolant_flow_delta_pct,
        )

        # Step network simulation
        network_info = self.network_sim.step(
            hour=self._current_hour,
            gpu_utilizations=gpu_util,
            routing_ecmp_paths=ecmp_paths,
            qos_priority=qos_priority,
            bandwidth_allocation=bw_allocation,
            load_variance=self.load_variance,
        )

        # Compute reward
        reward, reward_breakdown = self._compute_reward(
            cooling_info, power_info, network_info, fault_info
        )

        # Advance time
        self._current_hour = (self._current_hour + self.dt / 3600.0) % 24.0

        # Track episode metrics
        self._episode_rewards.append(reward)

        # Build observation
        cooling_obs = self.cooling_sim.get_obs_vector()
        power_obs = self.power_sim.get_obs_vector()
        network_obs = self.network_sim.get_obs_vector()
        obs = self._build_observation(cooling_obs, power_obs, network_obs)

        # Termination conditions
        terminated = cooling_info.get("thermal_runaway", False)
        truncated = self._episode_step >= self.cfg.environment.max_episode_steps

        # Info dict (raw physics metrics for logging)
        info = {
            # Episode tracking
            "episode_step": self._episode_step,
            "time_of_day_h": self._current_hour,
            # Cooling
            "mean_pue": float(cooling_info.get("pue", 1.5)),
            "peak_inlet_temp": float(cooling_info.get("peak_inlet_temp", 25.0)),
            "peak_hotspot_temp": float(cooling_info.get("peak_hotspot_temp", 33.0)),
            "thermal_runaway_occurred": self._thermal_runaway_occurred,
            "mean_fan_speed": float(np.mean(cooling_info.get("fan_speeds", [50.0]))),
            "ashrae_violation": bool(cooling_info.get("ashrae_violation", False)),
            # Power
            "total_energy_cost_rs": float(power_info.get("energy_cost_rs", 0.0)),
            "mean_battery_soc": float(power_info.get("battery_soc_pct", 90.0)),
            "min_battery_soc": float(power_info.get("battery_soc_pct", 90.0)),
            "mean_power_factor": float(power_info.get("power_factor", 0.97)),
            "mean_carbon_intensity": float(power_info.get("carbon_intensity_gCO2_per_kWh", 720.0)),
            "grid_available": bool(power_info.get("grid_available", True)),
            # Network
            "sla_compliance_pct": float(network_info.get("sla_compliance_pct", 100.0)),
            "mean_latency_ms": float(network_info.get("mean_latency_ms", 0.1)),
            "mean_packet_loss_pct": float(network_info.get("mean_packet_loss_pct", 0.0)),
            "mean_bandwidth_util_pct": float(network_info.get("mean_bandwidth_util_pct", 20.0)),
            # Faults
            "n_active_faults": int(fault_info.get("n_active_faults", 0)),
            # Reward breakdown
            **reward_breakdown,
        }

        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[str]:
        """Render current environment state as ASCII dashboard."""
        if self.render_mode not in ("human", "ascii"):
            return None

        cool = self.cooling_sim
        power = self.power_sim
        net = self.network_sim

        lines = [
            "=" * 65,
            f"  CONTROL INTELLIGENCE — Step {self._episode_step:4d}  |  "
            f"Time: {self._current_hour:5.1f}h",
            "=" * 65,
            f"  COOLING",
            f"    PUE:          {cool.system_state.pue:.3f}  (target < 1.4)",
            f"    CRAC Setpoint: {cool.system_state.crac_setpoint:.1f}°C",
            f"    Peak Inlet:   {max(s.inlet_temp for s in cool.rack_states):.1f}°C  (limit: {self.cfg.cooling.max_inlet_temp_C}°C)",
            f"    Peak Hotspot: {max(s.hotspot_temp for s in cool.rack_states):.1f}°C  (alarm: {self.cfg.cooling.hotspot_alarm_C}°C)",
            f"  POWER",
            f"    Total IT:     {sum(s.power_W for s in power.rack_states)/1000:.1f} kW",
            f"    Battery SoC:  {power.battery_state.soc_pct:.1f}%  [{power.battery_state.mode}]",
            f"    Grid Freq:    {power.grid_state.frequency_Hz:.2f} Hz",
            f"    Tariff:       ₹{power.get_electricity_tariff(self._current_hour):.2f}/kWh",
            f"  NETWORK",
            f"    BW Util:      {net.network_state.total_bandwidth_util_pct:.1f}%",
            f"    Latency:      {net.network_state.mean_latency_ms:.3f} ms  (SLA: {self.cfg.networking.max_inference_latency_ms} ms)",
            f"    Packet Loss:  {net.network_state.packet_loss_pct:.4f}%",
            f"  FAULTS: {len(self.fault_injector.active_faults)} active",
            "=" * 65,
        ]

        output = "\n".join(lines)
        if self.render_mode == "human":
            print(output)
        return output

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Seeding (Gymnasium v0.26+ style — handled by super().reset(seed=))
    # ------------------------------------------------------------------

    def action_masks(self) -> np.ndarray:
        """
        Return valid action masks (all actions valid by default).

        Can be extended to mask invalid UPS transitions, etc.
        """
        return np.ones(self.action_space.nvec, dtype=bool)
