"""datacenter_ci.envs package"""
from .cooling_sim import CoolingSim, RackThermalState, CoolingSystemState
from .power_sim import PowerSim, RackPowerState, GridState, BatteryState
from .network_sim import NetworkSim, PortState, NetworkState
from .fault_injector import FaultInjector, FaultType
from .datacenter_env import DataCenterEnv

import gymnasium as gym

gym.register(
    id="DataCenterEnv-v1",
    entry_point="datacenter_ci.envs:DataCenterEnv",
)

__all__ = [
    "DataCenterEnv",
    "CoolingSim", "RackThermalState", "CoolingSystemState",
    "PowerSim", "RackPowerState", "GridState", "BatteryState",
    "NetworkSim", "PortState", "NetworkState",
    "FaultInjector", "FaultType",
]
