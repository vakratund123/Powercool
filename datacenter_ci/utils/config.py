"""
Control Intelligence — Configuration Loader
AI7 Private Limited

Loads and validates configs/default.yaml into a frozen dataclass hierarchy.
Override any value via environment variable CI_<SECTION>_<KEY>=value.
"""
from __future__ import annotations

import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Config root resolution
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent.parent  # datacenter_ci/
_PROJECT_ROOT = _THIS_DIR.parent                     # Powercool/
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "configs" / "default.yaml"


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Sub-config dataclasses (one per top-level YAML key)
# ---------------------------------------------------------------------------

@dataclass
class EnvironmentConfig:
    name: str = "DataCenterEnv-v1"
    n_racks: int = 1
    n_rows: int = 1
    racks_per_row: int = 10
    rack_units: int = 42
    rack_depth_m: float = 1.000
    rack_width_m: float = 0.600
    rack_height_m: float = 2.000
    dt_seconds: float = 30.0
    max_episode_steps: int = 2880
    sim_speedup_target: float = 10.0


@dataclass
class CoolingConfig:
    Cp_air_J_per_kgK: float = 1005.0
    rho_air_kg_per_m3: float = 1.200
    rack_zone_volume_m3: float = 1.2
    max_inlet_temp_C: float = 27.0
    min_inlet_temp_C: float = 15.0
    max_outlet_temp_C: float = 45.0
    hotspot_alarm_C: float = 40.0
    thermal_runaway_C: float = 55.0
    crac_capacity_kW: float = 30.0
    crac_min_setpoint_C: float = 16.0
    crac_max_setpoint_C: float = 26.0
    crac_default_setpoint_C: float = 21.0
    crac_cop_nominal: float = 3.0
    crac_T_cold_nom_K: float = 294.15
    crac_T_hot_nom_K: float = 318.15
    fan_min_speed_pct: float = 20.0
    fan_max_speed_pct: float = 100.0
    fan_default_speed_pct: float = 50.0
    fan_Q_max_m3_per_s: float = 0.15
    fan_power_coeff: float = 0.0015
    coolant_flow_min_L_per_min: float = 10.0
    coolant_flow_max_L_per_min: float = 50.0
    coolant_flow_default_L_per_min: float = 30.0
    coolant_supply_temp_C: float = 12.0
    humidity_min_pct: float = 20.0
    humidity_max_pct: float = 80.0
    humidity_nominal_pct: float = 45.0
    pue_target: float = 1.4
    pue_best_in_class: float = 1.2
    thermal_mass_factor: float = 2.5


@dataclass
class PowerConfig:
    cpu_tdp_W: float = 400.0
    gpu_tdp_W: float = 700.0
    mem_tdp_W_per_DIMM: float = 10.0
    storage_tdp_W: float = 20.0
    cpus_per_server: int = 2
    gpus_per_server: int = 8
    dimms_per_server: int = 24
    nvme_per_server: int = 4
    servers_per_rack: int = 4
    max_rack_power_kW: float = 20.0
    typical_rack_power_kW: float = 10.0
    min_rack_power_kW: float = 1.0
    ups_capacity_kW: float = 500.0
    battery_capacity_kWh: float = 50.0
    battery_soc_initial_pct: float = 90.0
    battery_soc_min_pct: float = 20.0
    battery_soc_critical_pct: float = 10.0
    battery_charge_rate_kW: float = 25.0
    battery_discharge_rate_kW: float = 100.0
    battery_round_trip_efficiency: float = 0.92
    grid_voltage_V: float = 415.0
    grid_frequency_Hz: float = 50.0
    grid_frequency_tolerance_Hz: float = 2.0
    grid_voltage_tolerance_pct: float = 10.0
    power_factor_target: float = 0.95
    tariff_peak_rs_per_kWh: float = 8.50
    tariff_offpeak_rs_per_kWh: float = 5.20
    tariff_daytime_rs_per_kWh: float = 6.80
    carbon_intensity_peak_gCO2_per_kWh: float = 820.0
    carbon_intensity_offpeak_gCO2_per_kWh: float = 650.0
    carbon_intensity_daytime_gCO2_per_kWh: float = 720.0


@dataclass
class NetworkingConfig:
    n_tor_switches: int = 1
    n_spine_switches: int = 2
    ports_per_tor: int = 48
    server_uplink_Gbps: float = 25.0
    tor_uplink_Gbps: float = 100.0
    spine_capacity_Gbps: float = 400.0
    queue_buffer_K: int = 1000
    packet_size_bytes: int = 1500
    max_inference_latency_ms: float = 1.0
    max_training_latency_ms: float = 10.0
    max_storage_latency_ms: float = 0.5
    traffic_load_day_pct: float = 70.0
    traffic_load_night_pct: float = 30.0
    traffic_burst_multiplier: float = 3.0
    traffic_burst_duration_steps: int = 10
    allreduce_model_size_GB: float = 70.0
    allreduce_iterations_per_step: int = 100
    allreduce_efficiency: float = 0.85
    ecmp_paths: int = 4


@dataclass
class RewardConfig:
    w_cooling: float = 0.40
    w_power: float = 0.35
    w_network: float = 0.25
    alpha_hotspot: float = 1.0
    beta_pue: float = 0.5
    gamma_energy_cost: float = 0.001
    delta_carbon: float = 0.3
    epsilon_variance: float = 0.01
    zeta_latency: float = 2.0
    eta_packet_loss: float = 5.0
    theta_bandwidth: float = 0.5
    penalty_thermal_runaway: float = -10000.0
    penalty_rack_power_exceeded: float = -1000.0
    penalty_battery_critical: float = -500.0
    penalty_sla_violated: float = -200.0
    shaping_gamma: float = 0.99
    shaping_pue_target: float = 1.4
    shaping_temp_target: float = 25.0


@dataclass
class AgentConfig:
    obs_encoding_dim: int = 512
    hidden_dim: int = 256
    value_hidden_dim: int = 128
    advantage_hidden_dim: int = 128
    learning_rate: float = 3e-4
    lr_scheduler: str = "cosine"
    lr_min: float = 1e-5
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    gradient_clip_norm: float = 1.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_steps: int = 500000
    target_update_freq: int = 1000
    replay_buffer_size: int = 1000000
    replay_per_alpha: float = 0.6
    replay_per_beta_start: float = 0.4
    replay_per_beta_steps: int = 1000000
    replay_per_epsilon: float = 1e-6
    learning_starts: int = 10000


@dataclass
class CurriculumPhaseConfig:
    start_episode: int = 0
    end_episode: int = 100
    n_racks: int = 1
    active_domains: List[str] = field(default_factory=lambda: ["cooling"])
    load_variance: float = 0.1
    fault_injection: bool = False
    fault_prob: float = 0.0


@dataclass
class CurriculumConfig:
    phase1: CurriculumPhaseConfig = field(default_factory=CurriculumPhaseConfig)
    phase2: CurriculumPhaseConfig = field(default_factory=CurriculumPhaseConfig)
    phase3: CurriculumPhaseConfig = field(default_factory=CurriculumPhaseConfig)
    phase4: CurriculumPhaseConfig = field(default_factory=CurriculumPhaseConfig)


@dataclass
class TrainingConfig:
    total_episodes: int = 500
    eval_every_episodes: int = 10
    checkpoint_every_episodes: int = 50
    log_dir: str = "runs/"
    checkpoint_dir: str = "checkpoints/"
    results_dir: str = "results/"
    seed: int = 42
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)


@dataclass
class DTADConfig:
    mahalanobis_threshold: float = 3.0
    mahalanobis_warmup_steps: int = 100
    cusum_k: float = 0.5
    cusum_h: float = 5.0
    cusum_reset_on_alert: bool = True
    iforest_n_estimators: int = 100
    iforest_contamination: float = 0.05
    iforest_fit_every_steps: int = 500
    ensemble_w_mahalanobis: float = 0.4
    ensemble_w_cusum: float = 0.35
    ensemble_w_iforest: float = 0.25
    ensemble_alert_threshold: float = 0.6
    alert_cooldown_steps: int = 10


@dataclass
class FaultTypeConfig:
    prob: float = 0.0
    duration_steps: int = 10
    crac_capacity_reduction: float = 0.5
    voltage_drop_pct: float = 0.0
    traffic_multiplier: float = 1.0
    power_spike_kW: float = 0.0


@dataclass
class FaultsConfig:
    cooling_failure: FaultTypeConfig = field(default_factory=FaultTypeConfig)
    grid_outage: FaultTypeConfig = field(default_factory=FaultTypeConfig)
    network_congestion: FaultTypeConfig = field(default_factory=FaultTypeConfig)
    rack_failure: FaultTypeConfig = field(default_factory=FaultTypeConfig)


@dataclass
class LoggingConfig:
    tensorboard: bool = True
    wandb: bool = False
    wandb_project: str = "control-intelligence"
    wandb_entity: str = "ai7"
    log_level: str = "INFO"
    metrics_every_steps: int = 100


@dataclass
class Config:
    """Top-level configuration object. All values sourced from default.yaml."""
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    cooling: CoolingConfig = field(default_factory=CoolingConfig)
    power: PowerConfig = field(default_factory=PowerConfig)
    networking: NetworkingConfig = field(default_factory=NetworkingConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    dtad: DTADConfig = field(default_factory=DTADConfig)
    faults: FaultsConfig = field(default_factory=FaultsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------

def _dict_to_dataclass(cls, data: dict):
    """Recursively hydrate a dataclass from a dict, handling nested dataclasses."""
    if not isinstance(data, dict):
        return data
    import dataclasses as dc
    if not dc.is_dataclass(cls):
        return data
    kwargs = {}
    fields = {f.name: f for f in dc.fields(cls)}
    for key, val in data.items():
        if key not in fields:
            continue  # Ignore unknown keys gracefully
        f = fields[key]
        # Resolve the actual type hint
        field_type = f.type
        if isinstance(field_type, str):
            # Forward reference — skip nested hydration for string annotations
            kwargs[key] = val
        elif dc.is_dataclass(field_type):
            kwargs[key] = _dict_to_dataclass(field_type, val)
        else:
            kwargs[key] = val
    return cls(**kwargs)


def _hydrate_config(raw: dict) -> Config:
    """Hydrate the full Config from a raw YAML dict."""
    env_cfg = _dict_to_dataclass(EnvironmentConfig, raw.get("environment", {}))
    cool_cfg = _dict_to_dataclass(CoolingConfig, raw.get("cooling", {}))
    pow_cfg = _dict_to_dataclass(PowerConfig, raw.get("power", {}))
    net_cfg = _dict_to_dataclass(NetworkingConfig, raw.get("networking", {}))
    rew_cfg = _dict_to_dataclass(RewardConfig, raw.get("reward", {}))
    agent_cfg = _dict_to_dataclass(AgentConfig, raw.get("agent", {}))
    dtad_cfg = _dict_to_dataclass(DTADConfig, raw.get("dtad", {}))
    log_cfg = _dict_to_dataclass(LoggingConfig, raw.get("logging", {}))

    # Training + curriculum (nested)
    train_raw = raw.get("training", {})
    curr_raw = train_raw.pop("curriculum", {})
    phase1 = _dict_to_dataclass(CurriculumPhaseConfig, curr_raw.get("phase1", {}))
    phase2 = _dict_to_dataclass(CurriculumPhaseConfig, curr_raw.get("phase2", {}))
    phase3 = _dict_to_dataclass(CurriculumPhaseConfig, curr_raw.get("phase3", {}))
    phase4 = _dict_to_dataclass(CurriculumPhaseConfig, curr_raw.get("phase4", {}))
    curr_cfg = CurriculumConfig(phase1=phase1, phase2=phase2, phase3=phase3, phase4=phase4)
    train_cfg = _dict_to_dataclass(TrainingConfig, train_raw)
    train_cfg.curriculum = curr_cfg

    # Faults (nested)
    faults_raw = raw.get("faults", {})
    faults_cfg = FaultsConfig(
        cooling_failure=_dict_to_dataclass(FaultTypeConfig, faults_raw.get("cooling_failure", {})),
        grid_outage=_dict_to_dataclass(FaultTypeConfig, faults_raw.get("grid_outage", {})),
        network_congestion=_dict_to_dataclass(FaultTypeConfig, faults_raw.get("network_congestion", {})),
        rack_failure=_dict_to_dataclass(FaultTypeConfig, faults_raw.get("rack_failure", {})),
    )

    return Config(
        environment=env_cfg,
        cooling=cool_cfg,
        power=pow_cfg,
        networking=net_cfg,
        reward=rew_cfg,
        agent=agent_cfg,
        training=train_cfg,
        dtad=dtad_cfg,
        faults=faults_cfg,
        logging=log_cfg,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_config(path: Optional[Path] = None, overrides: Optional[Dict] = None) -> Config:
    """
    Load configuration from YAML file.

    Args:
        path: Path to YAML file. Defaults to configs/default.yaml.
        overrides: Dict of dot-separated key overrides, e.g.
                   {"agent.learning_rate": 1e-3, "environment.n_racks": 5}
    Returns:
        Fully populated Config dataclass.
    """
    config_path = path or DEFAULT_CONFIG_PATH
    raw = _load_yaml(config_path)

    # Apply dict overrides
    if overrides:
        for dotkey, val in overrides.items():
            keys = dotkey.split(".")
            node = raw
            for k in keys[:-1]:
                node = node.setdefault(k, {})
            node[keys[-1]] = val

    # Apply environment variable overrides: CI_AGENT_LEARNING_RATE=1e-3
    for env_key, env_val in os.environ.items():
        if env_key.startswith("CI_"):
            parts = env_key[3:].lower().split("_", 1)
            if len(parts) == 2:
                section, key = parts
                if section in raw and key in raw[section]:
                    # Attempt type coercion based on existing value
                    existing = raw[section][key]
                    try:
                        if isinstance(existing, bool):
                            raw[section][key] = env_val.lower() in ("true", "1", "yes")
                        elif isinstance(existing, int):
                            raw[section][key] = int(env_val)
                        elif isinstance(existing, float):
                            raw[section][key] = float(env_val)
                        else:
                            raw[section][key] = env_val
                    except ValueError:
                        pass  # Leave as string if coercion fails

    return _hydrate_config(raw)


# Singleton for module-level access
_default_config: Optional[Config] = None


def get_config() -> Config:
    """Return the default config singleton (loads once, cached)."""
    global _default_config
    if _default_config is None:
        _default_config = load_config()
    return _default_config
