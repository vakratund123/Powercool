# Control Intelligence
### AI7 Private Limited — Production-Grade RL for Data Center Optimization

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: Proprietary](https://img.shields.io/badge/license-Proprietary-red.svg)]()

---

## Overview

**Control Intelligence** is a simulation-first, closed-loop Reinforcement Learning system that jointly optimizes **Cooling**, **Power**, and **Networking** in production data centers — from a single rack to a full 100-rack floor.

The system is built on four principles:

| Principle | Implementation |
|---|---|
| **Simulation First** | Physics-accurate environment; agent learns entirely in simulation before touching hardware |
| **Closed Loop** | Observe → Decide → Act → Observe in 30-second control cycles |
| **Unified Brain** | One RL agent controls all three domains jointly |
| **Domain-Accurate Physics** | ASHRAE TC9.9 thermal models, IEEE power quality, Kleinrock queuing theory |

---

## Architecture

```
datacenter_ci/
├── envs/
│   ├── datacenter_env.py     # Gymnasium environment (Cooling+Power+Network)
│   ├── cooling_sim.py         # Newton's law, fan affinity, CRAC COP
│   ├── power_sim.py           # TDP model, UPS SoC ODE, ToD tariff, carbon
│   ├── network_sim.py         # M/M/1/K queuing, ring all-reduce, ECMP
│   └── fault_injector.py      # Adversarial: CRAC failure, grid outage, congestion
├── agents/
│   ├── networks.py            # Multi-Head Dueling DQN (one head per control var)
│   ├── replay_buffer.py       # Sum-tree Prioritized Experience Replay
│   └── double_dqn.py          # Double DQN + soft target update + PER
├── training/
│   ├── train.py               # Main training loop with curriculum
│   ├── curriculum.py          # 4-phase curriculum scheduler
│   └── evaluator.py           # RL vs PID vs Rule-based benchmark
├── dtad/
│   ├── twin_monitor.py        # Digital twin shadow system
│   └── anomaly_detector.py    # Mahalanobis + CUSUM + Isolation Forest ensemble
└── utils/
    ├── config.py              # YAML config loader + dataclass hydration
    ├── normalizer.py          # Welford's running mean/std
    └── logger.py              # TensorBoard + W&B metrics logger
```

---

## Quick Start

### 1. Install

```bash
# Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate        # Linux/Mac

# Install package and dependencies
pip install -e .
# OR
pip install -r requirements.txt
```

### 2. Run Tests

```bash
cd c:\Users\nirma\Powercool
python -m pytest tests/ -v --tb=short
```

Expected output: **all tests pass**.

### 3. Training Smoke Test (1 rack, 10 episodes)

```bash
python -m datacenter_ci.training.train --episodes 10 --n_racks 1 --seed 42
```

### 4. Full Training (500 episodes, curriculum)

```bash
python -m datacenter_ci.training.train --episodes 500 --seed 42
```

TensorBoard logs are written to `runs/`. View with:
```bash
tensorboard --logdir runs/
```

### 5. Resume from Checkpoint

```bash
python -m datacenter_ci.training.train --episodes 500 --resume checkpoints/checkpoint_ep00099.pt
```

---

## Physics Models

### Cooling (ASHRAE TC9.9)

**Thermal ODE (Newton's Law of Cooling):**
```
dT_outlet/dt = (Q_server - Q_removed) / (m_air × Cp_air)

Q_removed = ρ_air × vol_flow × Cp_air × (T_outlet - T_inlet)
vol_flow  = (fan_speed_ratio) × Q_max_fan       [Fan affinity law]
```

**CRAC COP (Carnot-bounded):**
```
COP = COP_nominal × (T_cold/(T_hot-T_cold)) / (T_cold_nom/(T_hot_nom-T_cold_nom))
P_CRAC = Q_cooling / COP
```

**PUE:**
```
PUE = (P_IT + P_cooling + P_overhead) / P_IT
```

### Power (IEEE 1159, IEC 61427)

**Rack Power:**
```
P_rack = Σ_component (static_fraction + (1-static_fraction) × utilization) × TDP
```

**Battery SoC ODE:**
```
SoC(t+1) = SoC(t) - (P_discharge × dt / capacity_kWh) × (100/η)
```
where `η = 0.92` (Li-ion round-trip efficiency)

**Grid Frequency (Ornstein-Uhlenbeck):**
```
dω = -θ(ω - ω₀)dt + σ dW    [θ=0.1, σ=0.05 Hz/√s]
```

### Networking (Kleinrock Queuing Theory)

**M/M/1/K Queue:**
```
ρ = λ/μ
P(0) = (1-ρ) / (1-ρ^(K+1))
L = ρ/(1-ρ) - (K+1)ρ^(K+1)/(1-ρ^(K+1))
W = L / (λ(1-P(K)))          [Little's Law]
```

**Ring All-Reduce Bandwidth:**
```
B_allreduce = 2(N-1)/N × B_link × η_efficiency
```

---

## RL Agent

**Architecture:** Multi-Head Dueling Double DQN

```
Input (obs_dim) → LayerNorm →
  Linear(obs_dim → 512) → GELU → LayerNorm →
  Linear(512 → 256) → GELU →
  [9 separate control heads]
  Each head: Linear(256→128) → GELU →
    Value head:     Linear(128→1)
    Advantage head: Linear(128→n_actions)
  Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
```

**Action Space (MultiDiscrete, 9 sub-actions):**

| Index | Variable | Actions |
|---|---|---|
| 0 | Fan speed delta | [-10%, -5%, 0%, +5%, +10%] |
| 1 | CRAC setpoint delta | [-2°C, -1°C, 0°C, +1°C, +2°C] |
| 2 | Coolant flow delta | [-5%, 0%, +5%] |
| 3 | Load cap per rack | [50%, 60%, 70%, 80%, 90%, 100%] |
| 4 | UPS mode | [Grid, Battery, Hybrid] |
| 5 | Demand response | [Participate, Opt-out] |
| 6 | ECMP paths | [1, 2, 4, 8] |
| 7 | QoS priority | [BE, AF, EF] |
| 8 | BW allocation | [Training, Inference, Balanced] |

**Training Configuration:**

| Parameter | Value | Reference |
|---|---|---|
| Optimizer | Adam | Kingma & Ba 2015 |
| Learning rate | 3e-4 (cosine annealing) | Loshchilov 2017 |
| Batch size | 256 | DQN standard |
| Replay buffer | 1M (prioritized) | Schaul et al. 2016 |
| γ (discount) | 0.99 | Standard RL |
| τ (soft update) | 0.005 | Lillicrap et al. 2016 |
| Epsilon | 1.0 → 0.01 / 500K steps | — |
| Gradient clip | 1.0 | — |

---

## Curriculum Learning

| Phase | Episodes | Racks | Domains | Variance | Faults |
|---|---|---|---|---|---|
| 1: Warm-Up | 0–100 | 1 | Cooling only | Low (0.1) | Off |
| 2: Expand | 100–300 | 5 | Cooling+Power | Medium (0.3) | Off |
| 3: Full System | 300–500 | 10 | All three | High (0.5) | On (5%) |
| 4: Stress Test | 500+ | 100 | All three | Very high (0.7) | On (15%) |

---

## Digital Twin Anomaly Detector (DTAD)

Three-method ensemble:

1. **Mahalanobis Distance** — multivariate sensor outlier detection
2. **CUSUM** — cumulative sum for sustained drift detection  
3. **Isolation Forest** — unknown anomaly pattern detection

Ensemble score: `0.4×Mahal + 0.35×CUSUM + 0.25×IForest`

**Target:** Mean detection time < 30 seconds (< 1 control step)

---

## Performance Targets

After 500 training episodes:

| Metric | Target | Industry Best |
|---|---|---|
| PUE | < 1.4 | 1.2 (Google) |
| Peak Inlet Temp | < 27°C | ASHRAE A2 |
| Energy savings vs rule-based | > 25% | DeepMind: 40% |
| Network SLA compliance | > 99.5% | — |
| Uptime (no thermal runaway) | > 99.9% | — |
| Anomaly detection latency | < 30s | — |

---

## Configuration

All parameters are in [`configs/default.yaml`](configs/default.yaml). Override via:

```bash
# CLI override
python -m datacenter_ci.training.train --n_racks 5

# Environment variable override
CI_AGENT_LEARNING_RATE=1e-3 python -m datacenter_ci.training.train

# Programmatic override
from datacenter_ci.utils.config import load_config
config = load_config(overrides={"agent.learning_rate": 1e-3, "environment.n_racks": 5})
```

---

## References

| Domain | Reference |
|---|---|
| Thermal | ASHRAE TC9.9, "Thermal Guidelines for Data Processing Environments," 4th ed., 2015 |
| Heat Transfer | Incropera et al., "Fundamentals of Heat and Mass Transfer," 7th ed., Wiley, 2011 |
| Fan Laws | ASHRAE Handbook — HVAC Systems and Equipment, 2020 |
| Refrigeration | Çengel & Boles, "Thermodynamics: An Engineering Approach," 8th ed., 2015 |
| Power Quality | IEEE 1159-2019, "Recommended Practice for Monitoring Electric Power Quality" |
| UPS/Battery | IEEE 1184-2006, "Guide for Batteries for Uninterruptible Power Systems" |
| Tariff | BESCOM Tariff Order 2023-24, KERC |
| Carbon | CEA, National Electricity Plan 2023 |
| Queuing | Kleinrock, "Queuing Systems Vol.1," Wiley, 1975 |
| All-Reduce | NVIDIA NCCL, "Optimized Primitives for Collective Multi-GPU Communication," SC15, 2015 |
| Double DQN | Van Hasselt et al., "Deep RL with Double Q-learning," AAAI 2016 |
| Dueling DQN | Wang et al., "Dueling Network Architectures," ICML 2016 |
| PER | Schaul et al., "Prioritized Experience Replay," ICLR 2016 |
| Curriculum | Bengio et al., "Curriculum Learning," ICML 2009 |
| Reward Shaping | Ng et al., "Policy Invariance Under Reward Transformations," ICML 1999 |
| CUSUM | Page, E.S., "Continuous Inspection Schemes," Biometrika, 1954 |
| Isolation Forest | Liu et al., "Isolation Forest," ICDM 2008 |
| Mahalanobis | De Maesschalck et al., Chemometrics and Intelligent Laboratory Systems, 2000 |
| Digital Twin | Grieves, M., "Digital Twin: Manufacturing Excellence," 2014 |

---

## License

Proprietary — AI7 Private Limited. All rights reserved.  
For licensing inquiries: contact@ai7.in
