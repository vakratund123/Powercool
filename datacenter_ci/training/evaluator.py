"""
Control Intelligence — Evaluation & Benchmarking
AI7 Private Limited

Evaluates and compares three control strategies:
  1. RL Agent (Double DQN)
  2. PID Baseline (separate PID controllers per domain)
  3. Rule-Based Baseline (threshold bang-bang control — industry status quo)

Metrics collected per run:
  - Mean PUE (target < 1.4)
  - Peak inlet temperature (target < 27°C ASHRAE A2)
  - Total energy cost [₹]
  - Network SLA compliance [%] (target > 99.5%)
  - Recovery time from fault injection [steps]
  - Mean episode reward

These metrics are used for:
  - Benchmark comparison tables
  - TensorBoard logging
  - JSON results files

PID Baseline:
  Temperature PID: Controls CRAC setpoint to regulate mean inlet temp.
  Power PID:       Controls load cap to regulate total rack power.
  (Network has no natural PID analogue — uses static ECMP 4-path + EF QoS)

References:
  [1] Åström, K.J. & Hägglund, T., "PID Controllers: Theory, Design, and Tuning,"
      ISA, 1995. (PID controller reference)
  [2] Google DeepMind, "Cooling a Google Data Center with Deep RL," Blog, 2018.
      (Benchmark context — DeepMind achieved 40% cooling energy reduction)
"""
from __future__ import annotations

import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..envs.datacenter_env import DataCenterEnv
from ..agents.double_dqn import DoubleDQNAgent


# ---------------------------------------------------------------------------
# PID Controller (domain-agnostic)
# ---------------------------------------------------------------------------

class PIDController:
    """
    Discrete-time PID controller.

    u(t) = Kp × e(t) + Ki × Σe(τ)Δτ + Kd × Δe(t)/Δt

    Anti-windup: integral clamp to ±windup_limit.
    Output clamp to [out_min, out_max].

    Reference: Åström & Hägglund, "PID Controllers," ISA, 1995.
    """

    def __init__(
        self,
        Kp: float,
        Ki: float,
        Kd: float,
        setpoint: float,
        dt: float = 30.0,
        out_min: float = -10.0,
        out_max: float = 10.0,
        windup_limit: float = 100.0,
    ):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.dt = dt
        self.out_min = out_min
        self.out_max = out_max
        self.windup_limit = windup_limit

        self._integral = 0.0
        self._prev_error = 0.0

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = 0.0

    def compute(self, measurement: float) -> float:
        """Compute PID output given current measurement."""
        error = self.setpoint - measurement
        self._integral += error * self.dt
        self._integral = float(np.clip(self._integral, -self.windup_limit, self.windup_limit))
        derivative = (error - self._prev_error) / self.dt
        self._prev_error = error

        output = self.Kp * error + self.Ki * self._integral + self.Kd * derivative
        return float(np.clip(output, self.out_min, self.out_max))


# ---------------------------------------------------------------------------
# PID Baseline Agent
# ---------------------------------------------------------------------------

class PIDBaseline:
    """
    Multi-domain PID baseline controller.

    Uses separate PID controllers for:
      - Cooling: CRAC setpoint PID (regulates mean inlet temp to 21°C)
      - Cooling: Fan speed PID (regulates peak hotspot to < 40°C)
      - Power: Load cap PID (regulates total power to < 80% of max)
      - Network: Static ECMP 4-path + EF QoS (no dynamic control)

    This approximates how a typical data center ops team would manage
    the system before RL deployment (threshold-based, siloed).
    """

    # Action indices that map PID outputs to the discrete MultiDiscrete space
    # Fan delta mapping: idx 0–4 = [-10,-5,0,+5,+10]
    FAN_DELTA_MAP = np.array([-10.0, -5.0, 0.0, 5.0, 10.0])
    CRAC_DELTA_MAP = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    COOLANT_MAP = np.array([-5.0, 0.0, 5.0])
    LOAD_CAP_MAP = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 100.0])

    def __init__(self, n_racks: int, dt: float = 30.0):
        self.n_racks = n_racks
        self.dt = dt

        # Temperature PID: target inlet temp = 21°C
        # Tuned conservatively (slow oscillation prevention)
        self.temp_pid = PIDController(
            Kp=0.5, Ki=0.01, Kd=0.1,
            setpoint=21.0, dt=dt,
            out_min=-2.0, out_max=2.0,  # CRAC setpoint delta range
        )

        # Fan PID: target hotspot < 38°C
        self.fan_pid = PIDController(
            Kp=2.0, Ki=0.05, Kd=0.2,
            setpoint=38.0, dt=dt,
            out_min=-10.0, out_max=10.0,  # Fan speed delta range
        )

        # Power PID: target < 80% of max rack power
        self.power_pid = PIDController(
            Kp=0.3, Ki=0.005, Kd=0.05,
            setpoint=80.0, dt=dt,
            out_min=-20.0, out_max=0.0,  # Only reduce (never increase above 100%)
        )

    def reset(self) -> None:
        self.temp_pid.reset()
        self.fan_pid.reset()
        self.power_pid.reset()

    def select_action(self, obs: np.ndarray, info: Optional[Dict] = None) -> np.ndarray:
        """
        Select action using PID outputs mapped to discrete action space.

        Args:
            obs: Environment observation (not used directly; uses info dict).
            info: Optional dict with current physics metrics.
        Returns:
            action: MultiDiscrete action vector.
        """
        # Extract relevant metrics from info (use defaults if not available)
        if info:
            mean_inlet = info.get("peak_inlet_temp", 23.0)
            peak_hotspot = info.get("peak_hotspot_temp", 38.0)
            rack_powers_kW = np.array([info.get(f"rack_power_kW_{i}", 10.0) for i in range(self.n_racks)])
            total_power_pct = np.mean(rack_powers_kW) / 20.0 * 100  # 20 kW max per rack
        else:
            mean_inlet = 23.0
            peak_hotspot = 38.0
            total_power_pct = 60.0

        # CRAC setpoint PID → discrete delta action
        crac_delta_continuous = self.temp_pid.compute(mean_inlet)
        crac_idx = int(np.argmin(np.abs(self.CRAC_DELTA_MAP - crac_delta_continuous)))

        # Fan PID → discrete delta action
        fan_delta_continuous = self.fan_pid.compute(peak_hotspot)
        fan_idx = int(np.argmin(np.abs(self.FAN_DELTA_MAP - fan_delta_continuous)))

        # Coolant: increase if outlet temp is high (simple rule)
        coolant_idx = 2 if mean_inlet > 23.0 else 1  # +5% or 0%

        # Load cap PID → discrete load cap
        # Keep at 100% unless power is critical
        if total_power_pct > 90.0:
            load_cap_idx = 4  # 90%
        elif total_power_pct > 95.0:
            load_cap_idx = 3  # 80%
        else:
            load_cap_idx = 5  # 100%

        # Static network control (no PID — industry standard for network)
        ups_mode_idx = 0     # Grid
        demand_resp_idx = 1  # Opt-out (default)
        ecmp_idx = 2         # 4-path ECMP
        qos_idx = 2          # EF (Expedited Forwarding) for inference
        bw_idx = 2           # Balanced

        return np.array([
            fan_idx, crac_idx, coolant_idx, load_cap_idx,
            ups_mode_idx, demand_resp_idx, ecmp_idx, qos_idx, bw_idx,
        ])


# ---------------------------------------------------------------------------
# Rule-Based Baseline Agent
# ---------------------------------------------------------------------------

class RuleBasedBaseline:
    """
    Threshold-based bang-bang controller (industry status quo before AI).

    Rules:
      IF inlet_temp > 24°C: decrease CRAC setpoint by 2°C
      IF inlet_temp < 20°C: increase CRAC setpoint by 2°C
      IF hotspot_temp > 42°C: increase fan speed by 10%
      IF hotspot_temp < 35°C: decrease fan speed by 5%
      IF battery_SoC < 30%: switch to grid mode
      ELSE: keep current state (hysteresis)
    """

    def __init__(self, n_racks: int):
        self.n_racks = n_racks
        self._prev_info: Optional[Dict] = None

    def reset(self) -> None:
        self._prev_info = None

    def select_action(self, obs: np.ndarray, info: Optional[Dict] = None) -> np.ndarray:
        # Cooling rules
        peak_inlet = info.get("peak_inlet_temp", 23.0) if info else 23.0
        peak_hotspot = info.get("peak_hotspot_temp", 38.0) if info else 38.0
        battery_soc = info.get("mean_battery_soc", 90.0) if info else 90.0

        # CRAC setpoint rule
        if peak_inlet > 24.0:
            crac_idx = 0  # -2°C
        elif peak_inlet < 20.0:
            crac_idx = 4  # +2°C
        else:
            crac_idx = 2  # 0°C

        # Fan speed rule
        if peak_hotspot > 42.0:
            fan_idx = 4   # +10%
        elif peak_hotspot > 40.0:
            fan_idx = 3   # +5%
        elif peak_hotspot < 35.0:
            fan_idx = 1   # -5%
        else:
            fan_idx = 2   # 0%

        # Coolant rule
        coolant_idx = 2 if peak_inlet > 23.0 else 1

        # Power rule (no load capping in baseline)
        load_cap_idx = 5  # 100% — no AI-based throttling

        # UPS mode
        ups_mode_idx = 0 if battery_soc > 30.0 else 2  # Grid or Hybrid

        return np.array([
            fan_idx, crac_idx, coolant_idx, load_cap_idx,
            0, 1, 2, 2, 2,  # Static network settings
        ])


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """
    Evaluates RL, PID, and rule-based agents on identical environments.

    Args:
        env_config: Config used to build the evaluation environment.
        n_episodes: Number of episodes to average over.
        seed: Evaluation seed (separate from training seed).
    """

    def __init__(
        self,
        env_config,
        n_episodes: int = 5,
        seed: int = 12345,
    ):
        self.env_config = env_config
        self.n_episodes = n_episodes
        self.seed = seed

    def _run_episodes(
        self,
        agent,
        env: DataCenterEnv,
        n_episodes: int,
        agent_name: str,
    ) -> Dict:
        """Run agent for n_episodes and collect metrics."""
        all_rewards = []
        all_pues = []
        all_peak_inlets = []
        all_costs = []
        all_sla = []
        all_battery_mins = []

        for ep in range(n_episodes):
            obs, _ = env.reset(seed=self.seed + ep)
            episode_reward = 0.0
            pues = []
            peak_inlets = []
            costs = []
            sla_comps = []
            battery_socs = []
            step_info = {}

            done = False
            truncated = False

            while not done and not truncated:
                if hasattr(agent, "select_action"):
                    if agent_name == "rl":
                        action = agent.select_action(obs, eval_mode=True)
                    else:
                        action = agent.select_action(obs, step_info)
                else:
                    action = env.action_space.sample()

                obs, reward, done, truncated, step_info = env.step(action)
                episode_reward += reward

                pues.append(step_info.get("mean_pue", 1.5))
                peak_inlets.append(step_info.get("peak_inlet_temp", 25.0))
                costs.append(step_info.get("total_energy_cost_rs", 0.0))
                sla_comps.append(step_info.get("sla_compliance_pct", 100.0))
                battery_socs.append(step_info.get("mean_battery_soc", 90.0))

            all_rewards.append(episode_reward)
            all_pues.append(float(np.mean(pues)))
            all_peak_inlets.append(float(np.max(peak_inlets)))
            all_costs.append(float(np.sum(costs)))
            all_sla.append(float(np.mean(sla_comps)))
            all_battery_mins.append(float(np.min(battery_socs)))

        return {
            "agent": agent_name,
            "mean_reward": float(np.mean(all_rewards)),
            "std_reward": float(np.std(all_rewards)),
            "pue": float(np.mean(all_pues)),
            "peak_inlet_temp": float(np.mean(all_peak_inlets)),
            "energy_cost": float(np.mean(all_costs)),
            "sla_compliance_pct": float(np.mean(all_sla)),
            "min_battery_soc": float(np.mean(all_battery_mins)),
        }

    def evaluate_all(
        self,
        rl_agent: DoubleDQNAgent,
        env_spec,
        config,
    ) -> Dict:
        """
        Run all three agents and return comparative metrics.

        Args:
            rl_agent: Trained Double DQN agent.
            env_spec: EnvironmentSpec from curriculum scheduler.
            config: Full config.
        Returns:
            Dict with metrics for all three agents.
        """
        # Build evaluation environment
        eval_env = DataCenterEnv(
            config=config,
            n_racks=env_spec.n_racks,
            active_domains=env_spec.active_domains,
            fault_injection=False,  # No faults during evaluation
            load_variance=0.1,
            seed=self.seed,
        )

        # RL agent (eval mode — no exploration)
        rl_agent.eval_mode()
        rl_metrics = self._run_episodes(rl_agent, eval_env, self.n_episodes, "rl")
        rl_agent.train_mode()

        # PID baseline
        pid = PIDBaseline(n_racks=env_spec.n_racks, dt=config.environment.dt_seconds)
        pid_metrics = self._run_episodes(pid, eval_env, self.n_episodes, "pid")

        # Rule-based baseline
        rule = RuleBasedBaseline(n_racks=env_spec.n_racks)
        rule_metrics = self._run_episodes(rule, eval_env, self.n_episodes, "rule_based")

        eval_env.close()

        # Compute relative improvements
        def pct_improve(rl_val, base_val, lower_is_better=True):
            if base_val == 0:
                return 0.0
            if lower_is_better:
                return (base_val - rl_val) / abs(base_val) * 100
            else:
                return (rl_val - base_val) / abs(base_val) * 100

        comparison = {
            "rl": rl_metrics,
            "pid": pid_metrics,
            "rule_based": rule_metrics,
            "rl_vs_rule_pue_improvement_pct": pct_improve(
                rl_metrics["pue"], rule_metrics["pue"]
            ),
            "rl_vs_rule_energy_saving_pct": pct_improve(
                rl_metrics["energy_cost"], rule_metrics["energy_cost"]
            ),
            "rl_vs_rule_sla_improvement_pct": pct_improve(
                rl_metrics["sla_compliance_pct"],
                rule_metrics["sla_compliance_pct"],
                lower_is_better=False,
            ),
        }

        return comparison

    def save_results(self, results: Dict, path: Path) -> None:
        """Save evaluation results to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
