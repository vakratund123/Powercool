"""
Control Intelligence — Power Infrastructure Simulation
AI7 Private Limited

Implements the electrical power model for a data center, including:
  1. Rack power consumption model (CPU + GPU + Memory + Storage TDP)
  2. UPS battery state-of-charge ODE
  3. Grid power quality simulation (frequency, voltage stability)
  4. Power factor model
  5. Time-of-day electricity tariff (BESCOM ToD structure)
  6. Carbon intensity signal (India CEA grid approximation)
  7. PUE tracking

References:
  [1] IEEE 1159-2019, "Recommended Practice for Monitoring Electric Power Quality."
  [2] IEEE 1184-2006, "Guide for Batteries for Uninterruptible Power Systems."
  [3] NVIDIA H100 SXM Datasheet (2023). TDP: 700W.
  [4] AMD EPYC 9654 Datasheet (2023). TDP: 360W (using 400W for headroom).
  [5] BESCOM Tariff Order 2023-24, Karnataka Electricity Regulatory Commission.
  [6] Central Electricity Authority (CEA), National Electricity Plan 2023.
  [7] Li-ion battery model: Peukert's law approximation, IEC 61427.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..utils.config import PowerConfig


# ---------------------------------------------------------------------------
# Server power model (per rack)
# ---------------------------------------------------------------------------

@dataclass
class ServerConfig:
    """Hardware configuration for servers in one rack."""
    n_servers: int = 4
    cpus_per_server: int = 2
    gpus_per_server: int = 8
    dimms_per_server: int = 24
    nvme_per_server: int = 4
    cpu_tdp_W: float = 400.0
    gpu_tdp_W: float = 700.0
    mem_tdp_W_per_DIMM: float = 10.0
    storage_tdp_W: float = 20.0

    @property
    def max_power_per_server_W(self) -> float:
        return (
            self.cpus_per_server * self.cpu_tdp_W
            + self.gpus_per_server * self.gpu_tdp_W
            + self.dimms_per_server * self.mem_tdp_W_per_DIMM
            + self.nvme_per_server * self.storage_tdp_W
        )

    @property
    def max_power_per_rack_W(self) -> float:
        return self.n_servers * self.max_power_per_server_W


@dataclass
class RackPowerState:
    """Electrical state of one rack."""
    power_W: float = 5000.0         # Current power draw [W]
    cpu_utilization: float = 0.5    # Fractional CPU load (0–1)
    gpu_utilization: float = 0.3    # Fractional GPU load (0–1)
    load_cap_pct: float = 100.0     # Applied power cap [%]


@dataclass
class GridState:
    """Grid power quality state variables."""
    frequency_Hz: float = 50.0      # Grid frequency [Hz]
    voltage_V: float = 415.0        # 3-phase line-to-line [V]
    power_factor: float = 0.97      # Current power factor
    available: bool = True          # Grid supply available


@dataclass
class BatteryState:
    """UPS battery state."""
    soc_pct: float = 90.0           # State of charge [%]
    mode: str = "grid"              # "grid", "battery", "hybrid", "bypass"
    power_draw_kW: float = 0.0      # Current UPS output [kW]


# ---------------------------------------------------------------------------
# Power Simulator
# ---------------------------------------------------------------------------

class PowerSim:
    """
    Physics-based electrical power simulation for N racks.

    Models:
      - Rack power: P = Σ_components (utilization × TDP)
      - UPS SoC: SoC(t+1) = SoC(t) - (P_discharge × dt / capacity) × (1/η)
      - Grid: frequency oscillation with Gaussian noise + fault events
      - Power factor: slow drift with PF correction capacitor model
      - ToD tariff: BESCOM Karnataka step function
      - Carbon intensity: CEA India grid diurnal approximation

    Args:
        config: PowerConfig from default.yaml.
        n_racks: Number of racks to simulate.
        dt: Timestep [seconds].
        rng: Random generator for reproducibility.
    """

    def __init__(
        self,
        config: PowerConfig,
        n_racks: int = 1,
        dt: float = 30.0,
        rng: Optional[np.random.Generator] = None,
    ):
        self.cfg = config
        self.n_racks = n_racks
        self.dt = dt
        self.rng = rng or np.random.default_rng()

        # Server configuration per rack
        self.server_cfg = ServerConfig(
            n_servers=config.servers_per_rack,
            cpus_per_server=config.cpus_per_server,
            gpus_per_server=config.gpus_per_server,
            dimms_per_server=config.dimms_per_server,
            nvme_per_server=config.nvme_per_server,
            cpu_tdp_W=config.cpu_tdp_W,
            gpu_tdp_W=config.gpu_tdp_W,
            mem_tdp_W_per_DIMM=config.mem_tdp_W_per_DIMM,
            storage_tdp_W=config.storage_tdp_W,
        )

        self._max_rack_W = min(
            self.server_cfg.max_power_per_rack_W,
            config.max_rack_power_kW * 1000
        )

        # State
        self.rack_states: List[RackPowerState] = []
        self.grid_state = GridState()
        self.battery_state = BatteryState()

        # Grid fault tracking
        self._grid_outage_active: bool = False
        self._grid_voltage_sag_pct: float = 0.0

        # Simulation time (seconds since episode start)
        self._sim_time_s: float = 0.0
        self._time_of_day_h: float = 8.0  # Start at 08:00

        self.reset()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self, start_hour: float = 8.0) -> None:
        """Reset all power states to nominal conditions."""
        self._sim_time_s = 0.0
        self._time_of_day_h = start_hour
        self._grid_outage_active = False
        self._grid_voltage_sag_pct = 0.0

        self.rack_states = [
            RackPowerState(
                power_W=self.server_cfg.max_power_per_rack_W * 0.5,
                cpu_utilization=0.5,
                gpu_utilization=0.3,
                load_cap_pct=100.0,
            )
            for _ in range(self.n_racks)
        ]

        self.grid_state = GridState(
            frequency_Hz=self.cfg.grid_frequency_Hz,
            voltage_V=self.cfg.grid_voltage_V,
            power_factor=0.97,
            available=True,
        )

        self.battery_state = BatteryState(
            soc_pct=self.cfg.battery_soc_initial_pct,
            mode="grid",
            power_draw_kW=0.0,
        )

    # ------------------------------------------------------------------
    # Rack power model
    # ------------------------------------------------------------------

    def compute_rack_power_W(
        self,
        cpu_utilization: float,
        gpu_utilization: float,
        load_cap_pct: float = 100.0,
    ) -> float:
        """
        Compute instantaneous rack power draw.

        Model:
          P_rack = P_static + P_dynamic
          P_dynamic = cpu_util × (n_cpu × TDP_cpu) + gpu_util × (n_gpu × TDP_gpu)
                    + mem_load × (n_dimm × TDP_mem) + storage × (n_nvme × TDP_storage)

        Static power (idle floor): ~15% of TDP for modern servers.
        Dynamic power: scales linearly with utilization (simplified from SPEC SPECpower).

        Reference: SPEC, "SPECpower_ssj2008 Results," 2023.

        Args:
            cpu_utilization: Fractional CPU load [0, 1].
            gpu_utilization: Fractional GPU load [0, 1].
            load_cap_pct: Applied power cap as % of max [50–100].
        Returns:
            Rack power [W].
        """
        sc = self.server_cfg
        static_fraction = 0.15  # Idle power as fraction of TDP

        # Per-server power (linear utilization model + static floor)
        P_cpu_per_server = (
            static_fraction + (1 - static_fraction) * cpu_utilization
        ) * sc.cpus_per_server * sc.cpu_tdp_W

        P_gpu_per_server = (
            static_fraction + (1 - static_fraction) * gpu_utilization
        ) * sc.gpus_per_server * sc.gpu_tdp_W

        P_mem_per_server = (
            static_fraction + (1 - static_fraction) * cpu_utilization
        ) * sc.dimms_per_server * sc.mem_tdp_W_per_DIMM

        P_storage_per_server = 0.6 * sc.nvme_per_server * sc.storage_tdp_W  # NVMe at ~60%

        P_per_server = P_cpu_per_server + P_gpu_per_server + P_mem_per_server + P_storage_per_server
        P_rack = P_per_server * sc.n_servers

        # Apply power cap
        cap_fraction = np.clip(load_cap_pct / 100.0, 0.5, 1.0)
        max_allowed = self._max_rack_W * cap_fraction

        return float(np.clip(P_rack, self.cfg.min_rack_power_kW * 1000, max_allowed))

    # ------------------------------------------------------------------
    # Grid simulation
    # ------------------------------------------------------------------

    def step_grid(self) -> GridState:
        """
        Simulate grid power quality dynamics.

        Frequency: Ornstein-Uhlenbeck process centered at 50Hz.
          dω = -θ(ω - ω₀)dt + σ dW
          where θ=0.1 (mean-reversion), σ=0.05 Hz/√s

        Reference: IEEE 1159-2019, Section 5 (Power Frequency Variations).

        Voltage: similar OU process around nominal 415V.
        Power factor: slow drift, corrected by PFC capacitors.
        """
        g = self.grid_state

        if self._grid_outage_active:
            g.available = False
            g.frequency_Hz = 0.0
            g.voltage_V = 0.0
            return g

        g.available = True

        # Frequency OU process
        theta_f = 0.1
        sigma_f = 0.05
        dW = self.rng.standard_normal() * np.sqrt(self.dt)
        g.frequency_Hz += (
            -theta_f * (g.frequency_Hz - self.cfg.grid_frequency_Hz) * self.dt
            + sigma_f * dW
        )
        g.frequency_Hz = float(np.clip(
            g.frequency_Hz,
            self.cfg.grid_frequency_Hz - self.cfg.grid_frequency_tolerance_Hz,
            self.cfg.grid_frequency_Hz + self.cfg.grid_frequency_tolerance_Hz,
        ))

        # Voltage OU process (normalized to per-unit, then scaled back)
        theta_v = 0.05
        sigma_v = 0.5  # V per √s
        g.voltage_V += (
            -theta_v * (g.voltage_V - self.cfg.grid_voltage_V) * self.dt
            + sigma_v * self.rng.standard_normal() * np.sqrt(self.dt)
        )
        v_min = self.cfg.grid_voltage_V * (1 - self.cfg.grid_voltage_tolerance_pct / 100)
        v_max = self.cfg.grid_voltage_V * (1 + self.cfg.grid_voltage_tolerance_pct / 100)
        g.voltage_V = float(np.clip(g.voltage_V, v_min, v_max))

        # Apply voltage sag if active
        if self._grid_voltage_sag_pct > 0:
            g.voltage_V *= (1 - self._grid_voltage_sag_pct / 100)

        # Power factor drift (slow, targeted at 0.95–0.99)
        pf_target = 0.97
        g.power_factor += (
            (pf_target - g.power_factor) * 0.001 * self.dt
            + self.rng.normal(0, 0.0005)
        )
        g.power_factor = float(np.clip(g.power_factor, 0.80, 1.0))

        return g

    # ------------------------------------------------------------------
    # UPS / Battery model
    # ------------------------------------------------------------------

    def step_battery(
        self,
        total_load_kW: float,
        ups_mode: str,
    ) -> BatteryState:
        """
        Update UPS battery state-of-charge.

        ODE for SoC [% per timestep]:
          SoC(t+1) = SoC(t) - (P_discharge × dt) / (capacity_kWh × 3600) × (100/η)

        Charging case:
          SoC(t+1) = SoC(t) + (P_charge × dt) / (capacity_kWh × 3600) × η × 100

        Reference: IEC 61427 (Battery storage), Li-ion Peukert approximation.
        IEEE 1184-2006 (UPS Guide), Section 4.

        Args:
            total_load_kW: Current IT + cooling load on UPS output [kW].
            ups_mode: "grid", "battery", "hybrid"
        Returns:
            Updated BatteryState.
        """
        b = self.battery_state
        g = self.grid_state
        cap_kWh = self.cfg.battery_capacity_kWh * self.n_racks
        eta = self.cfg.battery_round_trip_efficiency

        b.mode = ups_mode

        if not g.available or ups_mode == "battery":
            # Battery is discharging to supply load
            P_discharge = min(total_load_kW, self.cfg.battery_discharge_rate_kW * self.n_racks)
            # dSoC = -P × dt / (C × 3600) × 100%
            delta_soc = -(P_discharge * self.dt) / (cap_kWh * 3600) * 100.0 / eta
            b.soc_pct = float(np.clip(b.soc_pct + delta_soc, 0.0, 100.0))
            b.power_draw_kW = P_discharge

        elif ups_mode == "grid" and g.available:
            # Grid is powering load; battery may charge if not full
            if b.soc_pct < 98.0:
                P_charge = min(
                    self.cfg.battery_charge_rate_kW * self.n_racks,
                    self.cfg.ups_capacity_kW * self.n_racks - total_load_kW
                )
                P_charge = max(0.0, P_charge)
                delta_soc = (P_charge * self.dt * eta) / (cap_kWh * 3600) * 100.0
                b.soc_pct = float(np.clip(b.soc_pct + delta_soc, 0.0, 100.0))
                b.power_draw_kW = total_load_kW
            else:
                b.power_draw_kW = total_load_kW

        elif ups_mode == "hybrid":
            # Grid provides base, battery provides peak shaving
            grid_fraction = 0.7
            battery_fraction = 0.3
            P_discharge = total_load_kW * battery_fraction
            delta_soc = -(P_discharge * self.dt) / (cap_kWh * 3600) * 100.0 / eta
            b.soc_pct = float(np.clip(b.soc_pct + delta_soc, 0.0, 100.0))
            b.power_draw_kW = total_load_kW

        return b

    # ------------------------------------------------------------------
    # Tariff and carbon intensity (time-varying)
    # ------------------------------------------------------------------

    def get_electricity_tariff(self, hour: float) -> float:
        """
        BESCOM Karnataka Time-of-Day tariff [₹/kWh].

        Schedule:
          Off-peak: 22:00–06:00 → ₹5.20/kWh
          Daytime:  06:00–18:00 → ₹6.80/kWh
          Peak:     18:00–22:00 → ₹8.50/kWh

        Reference: BESCOM Tariff Order 2023-24, KERC.
        """
        h = hour % 24
        if 22 <= h or h < 6:
            return self.cfg.tariff_offpeak_rs_per_kWh
        elif 6 <= h < 18:
            return self.cfg.tariff_daytime_rs_per_kWh
        else:
            return self.cfg.tariff_peak_rs_per_kWh

    def get_carbon_intensity(self, hour: float) -> float:
        """
        India grid carbon intensity [gCO2/kWh] — diurnal approximation.

        Based on CEA National Electricity Plan 2023 and typical India grid mix.
        Solar generation reduces carbon intensity during daytime (10:00–16:00).

        Reference: Central Electricity Authority, National Electricity Plan 2023.
        """
        h = hour % 24
        if 22 <= h or h < 6:
            return self.cfg.carbon_intensity_offpeak_gCO2_per_kWh
        elif 10 <= h < 16:
            # Solar generation peak — lower carbon intensity
            solar_reduction = 80.0  # gCO2/kWh reduction during solar peak
            return self.cfg.carbon_intensity_daytime_gCO2_per_kWh - solar_reduction
        elif 18 <= h < 22:
            return self.cfg.carbon_intensity_peak_gCO2_per_kWh
        else:
            return self.cfg.carbon_intensity_daytime_gCO2_per_kWh

    # ------------------------------------------------------------------
    # Workload generator
    # ------------------------------------------------------------------

    def generate_workload(
        self,
        hour: float,
        load_variance: float = 0.1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate realistic CPU and GPU utilization for each rack.

        Diurnal pattern: higher utilization during business hours.
        Training jobs: high GPU utilization bursts (all-or-nothing).
        Inference: moderate GPU utilization, smoother profile.

        Args:
            hour: Current hour of day [0, 24).
            load_variance: Noise standard deviation (curriculum-controlled).
        Returns:
            cpu_util, gpu_util: Arrays of shape (n_racks,), values in [0, 1].
        """
        # Diurnal base load pattern
        # Business hours: 09:00–21:00 for Indian data centers (also serves US night)
        diurnal = 0.4 + 0.4 * np.sin(np.pi * (hour - 3) / 18) ** 2
        diurnal = float(np.clip(diurnal, 0.2, 0.95))

        cpu_base = diurnal * 0.7
        gpu_base = diurnal * 0.8  # GPU servers are typically higher utilization

        # Add per-rack variation
        cpu_noise = self.rng.normal(0, load_variance, size=self.n_racks)
        gpu_noise = self.rng.normal(0, load_variance, size=self.n_racks)

        cpu_util = np.clip(cpu_base + cpu_noise, 0.1, 0.98)
        gpu_util = np.clip(gpu_base + gpu_noise, 0.05, 0.98)

        return cpu_util.astype(np.float32), gpu_util.astype(np.float32)

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------

    def step(
        self,
        cpu_utilizations: np.ndarray,
        gpu_utilizations: np.ndarray,
        load_caps_pct: np.ndarray,
        ups_mode: str,
        cooling_power_kW: float,
    ) -> Dict:
        """
        Advance power simulation by one timestep.

        Args:
            cpu_utilizations:  CPU util per rack, shape (n_racks,).
            gpu_utilizations:  GPU util per rack, shape (n_racks,).
            load_caps_pct:     Power cap per rack [50–100%], shape (n_racks,).
            ups_mode:          UPS operating mode: "grid", "battery", "hybrid".
            cooling_power_kW:  Current cooling system power (from cooling sim).
        Returns:
            Dict of power state variables and metrics.
        """
        # Advance time
        self._sim_time_s += self.dt
        self._time_of_day_h = (self._time_of_day_h + self.dt / 3600.0) % 24.0

        # Update rack power states
        rack_powers_W = np.zeros(self.n_racks, dtype=np.float32)
        for i in range(self.n_racks):
            self.rack_states[i].cpu_utilization = float(cpu_utilizations[i])
            self.rack_states[i].gpu_utilization = float(gpu_utilizations[i])
            self.rack_states[i].load_cap_pct = float(load_caps_pct[i])

            rack_powers_W[i] = self.compute_rack_power_W(
                cpu_utilizations[i],
                gpu_utilizations[i],
                load_caps_pct[i],
            )
            self.rack_states[i].power_W = rack_powers_W[i]

        total_it_kW = float(np.sum(rack_powers_W)) / 1000.0

        # Grid dynamics
        grid = self.step_grid()

        # Total facility load (IT + cooling + ancillary)
        ancillary_kW = 2.0 * self.n_racks  # Lighting, network equipment
        total_facility_kW = total_it_kW + cooling_power_kW + ancillary_kW

        # UPS / battery
        battery = self.step_battery(total_facility_kW, ups_mode)

        # Tariff and carbon intensity
        tariff = self.get_electricity_tariff(self._time_of_day_h)
        carbon = self.get_carbon_intensity(self._time_of_day_h)

        # Energy cost for this timestep [₹]
        # Energy [kWh] = power [kW] × time [s] / 3600
        energy_kWh = total_facility_kW * self.dt / 3600.0
        energy_cost_rs = energy_kWh * tariff

        # Carbon emissions for this timestep [gCO2]
        carbon_g = energy_kWh * carbon

        # Check constraints
        rack_power_exceeded = bool(np.any(rack_powers_W > self.cfg.max_rack_power_kW * 1000))
        battery_critical = battery.soc_pct < self.cfg.battery_soc_critical_pct

        return {
            "rack_power_W": rack_powers_W.copy(),
            "rack_power_kW": (rack_powers_W / 1000.0).astype(np.float32),
            "total_it_kW": float(total_it_kW),
            "total_facility_kW": float(total_facility_kW),
            "cpu_utilizations": cpu_utilizations.copy(),
            "gpu_utilizations": gpu_utilizations.copy(),
            "battery_soc_pct": float(battery.soc_pct),
            "ups_mode": battery.mode,
            "grid_frequency_Hz": float(grid.frequency_Hz),
            "grid_voltage_V": float(grid.voltage_V),
            "grid_available": bool(grid.available),
            "power_factor": float(grid.power_factor),
            "electricity_tariff_rs_per_kWh": float(tariff),
            "carbon_intensity_gCO2_per_kWh": float(carbon),
            "energy_cost_rs": float(energy_cost_rs),
            "carbon_g": float(carbon_g),
            "time_of_day_h": float(self._time_of_day_h),
            "rack_power_exceeded": rack_power_exceeded,
            "battery_critical": battery_critical,
            "battery_low": battery.soc_pct < self.cfg.battery_soc_min_pct,
        }

    # ------------------------------------------------------------------
    # Fault injection interface
    # ------------------------------------------------------------------

    def inject_grid_outage(self) -> None:
        """Simulate complete grid supply failure — UPS takes over."""
        self._grid_outage_active = True
        self.grid_state.available = False

    def inject_voltage_sag(self, sag_pct: float) -> None:
        """Simulate voltage sag/swell. sag_pct > 0 means voltage drops."""
        self._grid_voltage_sag_pct = float(np.clip(sag_pct, 0.0, 30.0))

    def clear_grid_fault(self) -> None:
        """Restore normal grid supply."""
        self._grid_outage_active = False
        self._grid_voltage_sag_pct = 0.0
        self.grid_state.available = True

    # ------------------------------------------------------------------
    # Observation vector
    # ------------------------------------------------------------------

    def get_obs_vector(self) -> np.ndarray:
        """
        Return flat observation vector for the power domain.

        Layout:
          [rack_power_kW × N, battery_soc, grid_freq_norm, pf, tariff_norm, carbon_norm]
        """
        rack_kW = np.array([s.power_W / 1000.0 for s in self.rack_states])
        tariff = self.get_electricity_tariff(self._time_of_day_h)
        carbon = self.get_carbon_intensity(self._time_of_day_h)

        return np.concatenate([
            rack_kW,
            [self.battery_state.soc_pct,
             self.grid_state.frequency_Hz,
             self.grid_state.power_factor,
             tariff,
             carbon],
        ]).astype(np.float32)

    @property
    def obs_dim(self) -> int:
        return self.n_racks + 5
