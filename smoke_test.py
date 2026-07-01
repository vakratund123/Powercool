"""
Smoke test: verifies the full end-to-end stack in a quick run.
  1. Gymnasium env check (reset + step)
  2. Agent forward pass + action selection
  3. 10-episode training smoke test (Phase 1: 1 rack)
  4. DTAD twin monitor + anomaly detector integration
Run: python smoke_test.py
"""
import sys, time
import numpy as np

PYTHON = sys.executable
print("Python: %s" % PYTHON)
print("=" * 65)

# ──────────────────────────────────────────────────────────────────
# 1. Config & environment
# ──────────────────────────────────────────────────────────────────
print("\n[1/5] Loading config and building environment...")
from datacenter_ci.utils.config import load_config
cfg = load_config()

from datacenter_ci.envs.datacenter_env import DataCenterEnv
env = DataCenterEnv(
    config=cfg, n_racks=1,
    active_domains=["cooling", "power", "networking"],
    fault_injection=False, fault_prob=0.0,
    load_variance=0.1, seed=42
)

obs, info = env.reset(seed=42)
print("  Observation shape: %s" % str(obs.shape))
print("  Action space:      %s" % str(env.action_space.nvec.tolist()))
print("  Obs space bounds:  [%.1f, %.1f]" % (env.observation_space.low[0], env.observation_space.high[0]))

# Safe action: max fan (+10%), lower CRAC setpoint, increase coolant
# This avoids cold-start thermal runaway from the random initial conditions
# [fan_delta=+10%, crac_delta=-2C, coolant=+5%, load=100%, grid, opt-out, ecmp4, ef, balanced]
safe_action = np.array([4, 0, 2, 5, 0, 1, 2, 2, 2], dtype=np.int64)
obs2, reward, terminated, truncated, step_info = env.step(safe_action)
assert obs2.shape == obs.shape, "Observation shape mismatch"
assert isinstance(reward, float), "Reward must be float"
assert isinstance(terminated, bool), "Terminated must be bool"
print("  Step OK - reward=%.4f, terminated=%s" % (reward, terminated))
print("  [PASS] Gymnasium env check PASSED")

# ──────────────────────────────────────────────────────────────────
# 2. Agent construction and forward pass
# ──────────────────────────────────────────────────────────────────
print("\n[2/5] Building agent and testing forward pass...")
import torch
from datacenter_ci.agents.networks import MultiHeadDuelingDQN

obs_dim = env.observation_space.shape[0]
action_dims = list(env.action_space.nvec)

net = MultiHeadDuelingDQN(obs_dim=obs_dim, action_dims=action_dims)
obs_t = torch.FloatTensor(obs).unsqueeze(0)
q_per_head = net(obs_t)
assert len(q_per_head) == len(action_dims), "Wrong number of Q heads"
assert q_per_head[0].shape == (1, action_dims[0]), "Wrong Q head shape: %s" % str(q_per_head[0].shape)
n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
print("  Network params: %s" % format(n_params, ','))
print("  Q-value heads:  %s" % str([q.shape[1] for q in q_per_head]))
print("  [PASS] Agent forward pass PASSED")

# ──────────────────────────────────────────────────────────────────
# 3. 10-episode training smoke test
# ──────────────────────────────────────────────────────────────────
print("\n[3/5] Running 10-episode training smoke test...")
from datacenter_ci.agents.double_dqn import DoubleDQNAgent

agent = DoubleDQNAgent(obs_dim=obs_dim, action_dims=action_dims, config=cfg.agent)
print("  Agent params: %s | Device: %s" % (format(agent.n_parameters, ','), agent.device))

t0 = time.time()
total_rewards = []
sim_steps_total = 0
for ep in range(10):
    obs, _ = env.reset(seed=42 + ep)
    ep_reward = 0.0
    ep_steps = 0
    done = truncated = False
    while not done and not truncated and ep_steps < 50:
        action = agent.select_action(obs, eval_mode=False)
        next_obs, reward, done, truncated, info = env.step(action)
        agent.store_transition(obs, action, reward, next_obs, done or truncated)
        ep_reward += reward
        ep_steps += 1
        obs = next_obs
        if len(agent.replay_buffer) >= cfg.agent.batch_size:
            metrics = agent.update()
    total_rewards.append(ep_reward)
    sim_steps_total += ep_steps
    if (ep + 1) % 5 == 0:
        print("  ep %2d: steps=%d, reward=%.2f, eps=%.3f, buf=%d" % (
            ep + 1, ep_steps, ep_reward, agent.epsilon, len(agent.replay_buffer)))

elapsed = time.time() - t0
sim_time_per_s = sim_steps_total * cfg.environment.dt_seconds / elapsed
print("  Mean reward: %.3f" % np.mean(total_rewards))
print("  Throughput:  %.1fx real-time (target >10x)" % sim_time_per_s)
print("  Wall time:   %.2fs" % elapsed)
print("  [PASS] Training smoke test PASSED")

# ──────────────────────────────────────────────────────────────────
# 4. DTAD integration test
# ──────────────────────────────────────────────────────────────────
print("\n[4/5] Testing DTAD twin monitor + anomaly detector...")
from datacenter_ci.dtad.twin_monitor import DigitalTwinMonitor
from datacenter_ci.dtad.anomaly_detector import AnomalyDetector, MahalanobisScorer, CUSUMScorer

twin = DigitalTwinMonitor(config=cfg, n_racks=1, dt=30.0, twin_fusion_alpha=0.05)
twin.reset()

cool_dim = env.cooling_sim.obs_dim
pow_dim = env.power_sim.obs_dim
net_dim = env.network_sim.obs_dim

detector = AnomalyDetector(
    cooling_dim=cool_dim, power_dim=pow_dim, network_dim=net_dim,
    config=cfg.dtad, dt=30.0
)

env.reset(seed=999)
obs, reward, done, truncated, info = env.step(safe_action)

cool_obs = env.cooling_sim.get_obs_vector()
pow_obs = env.power_sim.get_obs_vector()
net_obs = env.network_sim.get_obs_vector()
rack_powers_W = np.array([env.power_sim.rack_states[0].power_W], dtype=np.float32)
cpu_util, gpu_util = env.power_sim.generate_workload(8.0, 0.1)

divergence = twin.step(
    real_cooling_obs=cool_obs,
    real_power_obs=pow_obs,
    real_network_obs=net_obs,
    action=safe_action,
    rack_powers_W=rack_powers_W,
    cpu_util=cpu_util,
    gpu_util=gpu_util,
    current_hour=8.0,
)

assert hasattr(divergence, 'normalized_score'), "Divergence missing normalized_score"
assert 0.0 <= divergence.normalized_score <= 1.0, "Score out of range: %.4f" % divergence.normalized_score
print("  Twin divergence score:              %.4f" % divergence.normalized_score)

m_scorer = MahalanobisScorer(dim=cool_dim, threshold_sigma=3.0, warmup_steps=5)
for _ in range(10):
    score_m = m_scorer.update(np.random.randn(cool_dim) * 0.1)
print("  Mahalanobis score (normal signals): %.4f" % score_m)

c_scorer = CUSUMScorer(dim=cool_dim, k=0.5, h=5.0, warmup_steps=5)
for _ in range(10):
    score_c = c_scorer.update(np.random.randn(cool_dim) * 0.1)
print("  CUSUM score (normal signals):       %.4f" % score_c)

score_e, domain_scores = detector.score(divergence)
assert 0.0 <= score_e <= 1.0, "Ensemble score out of range: %.4f" % score_e
print("  Ensemble anomaly score:             %.4f" % score_e)
print("  [PASS] DTAD integration test PASSED")

# ──────────────────────────────────────────────────────────────────
# 5. Render test
# ──────────────────────────────────────────────────────────────────
print("\n[5/5] ASCII render test...")
render_env = DataCenterEnv(config=cfg, n_racks=1, render_mode="ascii", seed=0)
render_env.reset(seed=0)
render_env.step(safe_action)
output = render_env.render()
assert "CONTROL INTELLIGENCE" in output
assert "PUE" in output
print(output.encode('ascii', errors='replace').decode('ascii'))
print("  [PASS] Render test PASSED")

print("\n" + "=" * 65)
print("  ALL SMOKE TESTS PASSED")
print("=" * 65)

env.close()
render_env.close()
