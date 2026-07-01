"""
Control Intelligence — Adversarial Fault Injector
AI7 Private Limited

Implements a stochastic fault injection scheduler for adversarial testing.

Fault types:
  1. CoolingFailure   — CRAC unit degradation/failure
  2. GridOutage       — Complete grid supply loss
  3. NetworkCongestion — Traffic burst / congestion event
  4. RackFailure      — Server failure causing thermal/power spike
  5. PDUFailure       — Power distribution unit fault

Usage in training:
  Phase 3: Low probability faults (p=0.05 per episode)
  Phase 4: High probability faults (p=0.15 per episode), multiple concurrent faults

Design:
  - Each fault type is independent (separate Bernoulli trials per episode)
  - Fault duration is drawn from an exponential distribution
  - Multiple simultaneous faults are allowed (stress testing)
  - Each fault injects into the corresponding physics simulator
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .cooling_sim import CoolingSim
    from .power_sim import PowerSim
    from .network_sim import NetworkSim


class FaultType(Enum):
    COOLING_FAILURE = auto()
    GRID_OUTAGE = auto()
    NETWORK_CONGESTION = auto()
    RACK_FAILURE = auto()
    PDU_FAILURE = auto()


@dataclass
class ActiveFault:
    """Represents a currently active fault."""
    fault_type: FaultType
    start_step: int
    duration_steps: int
    severity: float          # 0.0 (mild) to 1.0 (catastrophic)
    affected_rack: int = -1  # -1 = global fault
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    @property
    def is_expired(self) -> bool:
        return self._steps_elapsed >= self.duration_steps

    def tick(self) -> None:
        self._steps_elapsed += 1

    def __post_init__(self):
        self._steps_elapsed = 0
        if self.metadata is None:
            self.metadata = {}


class FaultInjector:
    """
    Stochastic fault injection scheduler.

    Faults are injected at the episode level based on configured probabilities.
    During a fault, the relevant physics simulator is modified to reflect
    degraded conditions. Faults auto-clear after their duration expires.

    Args:
        config_faults: FaultsConfig from default.yaml.
        n_racks: Number of racks (for rack-level faults).
        rng: Random generator.
    """

    def __init__(self, config_faults, n_racks: int = 1, rng: Optional[np.random.Generator] = None):
        self.cfg = config_faults
        self.n_racks = n_racks
        self.rng = rng or np.random.default_rng()

        self._active_faults: List[ActiveFault] = []
        self._current_step: int = 0
        self._fault_history: List[Dict] = []  # For episode logging

    def reset(self) -> None:
        """Clear all active faults at episode start."""
        self._active_faults = []
        self._current_step = 0
        self._fault_history = []

    def maybe_inject_faults(
        self,
        fault_injection_enabled: bool,
        fault_prob: float,
    ) -> List[ActiveFault]:
        """
        Check and inject faults at the start of each episode.

        Each fault type is independently drawn from Bernoulli(prob).
        Multiple simultaneous faults are allowed.

        Args:
            fault_injection_enabled: Master switch from curriculum.
            fault_prob: Per-fault-type injection probability.
        Returns:
            List of newly injected faults.
        """
        if not fault_injection_enabled:
            return []

        newly_injected = []

        # Cooling failure
        if self.rng.random() < self.cfg.cooling_failure.prob * fault_prob / 0.05:
            # Duration from exponential distribution around configured mean
            mean_duration = self.cfg.cooling_failure.duration_steps
            duration = max(5, int(self.rng.exponential(mean_duration)))
            severity = self.rng.uniform(0.3, 1.0)
            fault = ActiveFault(
                fault_type=FaultType.COOLING_FAILURE,
                start_step=self._current_step,
                duration_steps=duration,
                severity=severity,
                metadata={"capacity_reduction": self.cfg.cooling_failure.crac_capacity_reduction},
            )
            self._active_faults.append(fault)
            newly_injected.append(fault)

        # Grid outage
        if self.rng.random() < self.cfg.grid_outage.prob * fault_prob / 0.05:
            mean_duration = self.cfg.grid_outage.duration_steps
            duration = max(3, int(self.rng.exponential(mean_duration)))
            fault = ActiveFault(
                fault_type=FaultType.GRID_OUTAGE,
                start_step=self._current_step,
                duration_steps=duration,
                severity=1.0,  # Grid outage is always full severity
            )
            self._active_faults.append(fault)
            newly_injected.append(fault)

        # Network congestion
        if self.rng.random() < self.cfg.network_congestion.prob * fault_prob / 0.05:
            mean_duration = self.cfg.network_congestion.duration_steps
            duration = max(2, int(self.rng.exponential(mean_duration)))
            multiplier = self.cfg.network_congestion.traffic_multiplier * self.rng.uniform(0.8, 1.5)
            fault = ActiveFault(
                fault_type=FaultType.NETWORK_CONGESTION,
                start_step=self._current_step,
                duration_steps=duration,
                severity=float(np.clip((multiplier - 1) / 4, 0, 1)),
                metadata={"traffic_multiplier": multiplier},
            )
            self._active_faults.append(fault)
            newly_injected.append(fault)

        # Rack failure (random rack)
        if self.rng.random() < self.cfg.rack_failure.prob * fault_prob / 0.05:
            affected_rack = int(self.rng.integers(0, self.n_racks))
            mean_duration = self.cfg.rack_failure.duration_steps
            duration = max(2, int(self.rng.exponential(mean_duration)))
            fault = ActiveFault(
                fault_type=FaultType.RACK_FAILURE,
                start_step=self._current_step,
                duration_steps=duration,
                severity=self.rng.uniform(0.5, 1.0),
                affected_rack=affected_rack,
                metadata={"power_spike_kW": self.cfg.rack_failure.power_spike_kW},
            )
            self._active_faults.append(fault)
            newly_injected.append(fault)

        return newly_injected

    def step(
        self,
        cooling_sim: "CoolingSim",
        power_sim: "PowerSim",
        network_sim: "NetworkSim",
    ) -> Dict:
        """
        Advance fault state by one timestep.

        Applies active fault effects to simulators and expires ended faults.

        Args:
            cooling_sim: Cooling physics simulator.
            power_sim: Power physics simulator.
            network_sim: Network physics simulator.
        Returns:
            Dict of fault status information.
        """
        self._current_step += 1

        active_types = set()
        faults_to_remove = []

        for fault in self._active_faults:
            fault.tick()
            active_types.add(fault.fault_type)

            if fault.is_expired:
                # Clear fault effects from simulators
                self._clear_fault_effect(fault, cooling_sim, power_sim, network_sim)
                faults_to_remove.append(fault)
                self._fault_history.append({
                    "type": fault.fault_type.name,
                    "start": fault.start_step,
                    "duration": fault.duration_steps,
                    "severity": fault.severity,
                })
            else:
                # Apply fault effects to simulators
                self._apply_fault_effect(fault, cooling_sim, power_sim, network_sim)

        # Remove expired faults
        for f in faults_to_remove:
            self._active_faults.remove(f)

        return {
            "n_active_faults": len(self._active_faults),
            "active_fault_types": [f.fault_type.name for f in self._active_faults],
            "cooling_fault": FaultType.COOLING_FAILURE in active_types,
            "grid_fault": FaultType.GRID_OUTAGE in active_types,
            "network_fault": FaultType.NETWORK_CONGESTION in active_types,
            "rack_fault": FaultType.RACK_FAILURE in active_types,
        }

    def _apply_fault_effect(
        self,
        fault: ActiveFault,
        cooling_sim: "CoolingSim",
        power_sim: "PowerSim",
        network_sim: "NetworkSim",
    ) -> None:
        """Apply the physics effect of an active fault."""
        if fault.fault_type == FaultType.COOLING_FAILURE:
            capacity_factor = 1.0 - fault.severity * fault.metadata.get("capacity_reduction", 0.5)
            cooling_sim.inject_crac_fault(capacity_factor)

        elif fault.fault_type == FaultType.GRID_OUTAGE:
            power_sim.inject_grid_outage()

        elif fault.fault_type == FaultType.NETWORK_CONGESTION:
            multiplier = fault.metadata.get("traffic_multiplier", 3.0)
            remaining = fault.duration_steps - fault._steps_elapsed
            network_sim.inject_congestion_burst(multiplier, max(remaining, 1))

        elif fault.fault_type == FaultType.RACK_FAILURE:
            # Rack failure: inject thermal overload on adjacent racks
            rack_idx = fault.affected_rack
            if rack_idx >= 0 and rack_idx < cooling_sim.n_racks:
                # Simulate thermal spike by temporarily reducing airflow to affected rack
                cooling_sim.rack_states[rack_idx].fan_speed_pct = max(
                    cooling_sim.rack_states[rack_idx].fan_speed_pct - 20,
                    cooling_sim.cfg.fan_min_speed_pct,
                )

    def _clear_fault_effect(
        self,
        fault: ActiveFault,
        cooling_sim: "CoolingSim",
        power_sim: "PowerSim",
        network_sim: "NetworkSim",
    ) -> None:
        """Clear fault effects from physics simulators when fault expires."""
        if fault.fault_type == FaultType.COOLING_FAILURE:
            cooling_sim.clear_fault()

        elif fault.fault_type == FaultType.GRID_OUTAGE:
            power_sim.clear_grid_fault()

        elif fault.fault_type == FaultType.NETWORK_CONGESTION:
            network_sim.clear_congestion_fault()

        # RACK_FAILURE self-heals (no explicit clear needed — fan speed recovers naturally)

    @property
    def active_faults(self) -> List[ActiveFault]:
        return list(self._active_faults)

    @property
    def fault_history(self) -> List[Dict]:
        return list(self._fault_history)

    def get_fault_summary(self) -> Dict:
        """Return summary statistics for episode fault injection."""
        return {
            "total_faults_injected": len(self._fault_history),
            "types": list(set(f["type"] for f in self._fault_history)),
            "mean_severity": float(np.mean([f["severity"] for f in self._fault_history]))
            if self._fault_history else 0.0,
        }
