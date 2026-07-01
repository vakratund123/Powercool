"""
Control Intelligence — Main Training Loop
AI7 Private Limited

Entry point for training the Double DQN agent with curriculum learning.

Usage:
  python -m datacenter_ci.training.train --episodes 500 --seed 42
  python -m datacenter_ci.training.train --config configs/default.yaml --n_racks 5

The training loop:
  1. Initialize curriculum scheduler → get env spec for current episode
  2. Create/reconfigure DataCenterEnv according to env spec
  3. Run episode: collect (obs, action, reward, next_obs, done) tuples
  4. Store transitions in PER buffer
  5. Every step: update agent (if buffer has enough transitions)
  6. Every eval_every_episodes: evaluate vs PID + rule-based baseline
  7. Every checkpoint_every_episodes: save model checkpoint
  8. Log all metrics to TensorBoard + console
"""
from __future__ import annotations

import argparse
import json
import time
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Optional

from ..envs.datacenter_env import DataCenterEnv
from ..agents.double_dqn import DoubleDQNAgent
from ..training.curriculum import CurriculumScheduler
from ..training.evaluator import Evaluator, RuleBasedBaseline
from ..utils.config import Config, load_config
from ..utils.logger import MetricsLogger


def build_agent(obs_dim: int, config: Config, device: Optional[str] = None) -> DoubleDQNAgent:
    """Construct the Double DQN agent with action dims from the environment spec."""
    # MultiDiscrete action dims (must match datacenter_env.py action_space.nvec)
    action_dims = [5, 5, 3, 6, 3, 2, 4, 3, 3]  # 9 sub-actions
    agent = DoubleDQNAgent(
        obs_dim=obs_dim,
        action_dims=action_dims,
        config=config.agent,
        device=device,
    )
    return agent


def build_env(spec, config: Config, seed: int) -> DataCenterEnv:
    """Build a DataCenterEnv from a curriculum EnvironmentSpec."""
    return DataCenterEnv(
        config=config,
        n_racks=spec.n_racks,
        active_domains=spec.active_domains,
        fault_injection=spec.fault_injection,
        fault_prob=spec.fault_prob,
        load_variance=spec.load_variance,
        seed=seed,
    )


def prepopulate_buffer(agent: DoubleDQNAgent, spec, config: Config, num_steps: int = 5000) -> None:
    """Pre-populate replay buffer with high-quality transitions from Rule-Based baseline."""
    print(f"[DEMO] Pre-populating replay buffer with {num_steps} steps from Rule-Based baseline...")
    demo_env = build_env(spec, config, seed=9999)
    rule_agent = RuleBasedBaseline(n_racks=spec.n_racks)
    
    obs, _ = demo_env.reset(seed=9999)
    step_info = {}
    for _ in range(num_steps):
        action = rule_agent.select_action(obs, step_info)
        next_obs, reward, done, truncated, step_info = demo_env.step(action)
        agent.store_transition(obs, action, reward, next_obs, done or truncated)
        if done or truncated:
            obs, _ = demo_env.reset()
            step_info = {}
        else:
            obs = next_obs
    demo_env.close()
    
    # Reset agent step counters and exploration to avoid skipping exploration phases
    agent.total_steps = 0
    agent.epsilon = agent.epsilon_start
    print(f"[DEMO] Pre-population complete: {len(agent.replay_buffer)} transitions loaded.")


def run_training(
    config: Config,
    total_episodes: Optional[int] = None,
    seed: int = 42,
    device: Optional[str] = None,
    resume_checkpoint: Optional[Path] = None,
    run_name: Optional[str] = None,
) -> DoubleDQNAgent:
    """
    Main training loop.

    Args:
        config: Full Config object.
        total_episodes: Override total training episodes.
        seed: Random seed.
        device: Torch device override.
        resume_checkpoint: Path to checkpoint to resume from.
        run_name: TensorBoard run name.
    Returns:
        Trained DoubleDQNAgent.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    total_episodes = total_episodes or config.training.total_episodes

    # Set up directories
    project_root = Path(__file__).resolve().parent.parent.parent
    checkpoint_dir = project_root / config.training.checkpoint_dir
    results_dir = project_root / config.training.results_dir
    log_dir = project_root / config.training.log_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Logger
    logger = MetricsLogger(
        log_dir=str(log_dir),
        use_tensorboard=config.logging.tensorboard,
        use_wandb=config.logging.wandb,
        wandb_project=config.logging.wandb_project,
        run_name=run_name,
    )

    # Curriculum scheduler
    curriculum = CurriculumScheduler(config=config)
    print(curriculum)

    # Build initial environment (Phase 1 spec)
    initial_spec = curriculum.get_env_spec(0)
    print(f"\n[TRAIN] Starting: {initial_spec.description}")

    env = build_env(initial_spec, config, seed=seed)
    obs_dim = env.observation_space.shape[0]

    # Build agent
    agent = build_agent(obs_dim, config, device=device)
    print(f"[TRAIN] Agent: {agent.n_parameters:,} parameters | Device: {agent.device}")
    if not (resume_checkpoint and Path(resume_checkpoint).exists()):
        prepopulate_buffer(agent, initial_spec, config, num_steps=5000)
        print("\n[TRAIN] Performing offline pre-training on demonstration buffer for 2000 steps...")
        for _ in range(2000):
            agent.update()

    # Evaluator
    evaluator = Evaluator(env_config=None, n_episodes=3, seed=seed + 9999)

    # Resume from checkpoint if specified
    start_episode = 0
    if resume_checkpoint and Path(resume_checkpoint).exists():
        ckpt = agent.load_checkpoint(Path(resume_checkpoint))
        start_episode = ckpt.get("episode", 0)
        print(f"[TRAIN] Resumed from episode {start_episode}")

    # Training state
    current_spec = initial_spec
    total_steps = 0
    best_pue = float("inf")
    episode_rewards_window = []  # Rolling window for logging
    
    # Per-episode accumulators
    episode_info_accum: Dict = {}

    print(f"\n[TRAIN] Starting training loop: {total_episodes} episodes")
    print("=" * 70)

    for episode in range(start_episode, total_episodes):
        ep_start_time = time.time()

        # Check if curriculum phase changed
        new_spec = curriculum.get_env_spec(episode)
        if new_spec.phase != current_spec.phase:
            current_spec = new_spec
            env.close()
            env = build_env(current_spec, config, seed=seed + episode)
            obs_dim_new = env.observation_space.shape[0]
            if obs_dim_new != obs_dim:
                # Observation dim changed (more racks) — rebuild agent
                print(f"[CURRICULUM] Rebuilding agent for {obs_dim_new}-dim obs")
                obs_dim = obs_dim_new
                agent = build_agent(obs_dim, config, device=device)
                prepopulate_buffer(agent, current_spec, config, num_steps=5000)
            print(f"\n[CURRICULUM] => Phase {new_spec.phase}: {new_spec.description}")

        # Episode reset
        obs, _ = env.reset(seed=seed + episode, options={"random_start_hour": True})
        rule_agent = RuleBasedBaseline(n_racks=current_spec.n_racks)

        episode_reward = 0.0
        episode_pues = []
        episode_peak_temps = []
        episode_costs = []
        episode_sla = []
        episode_battery_socs = []
        episode_steps = 0
        last_info = {}

        done = False
        truncated = False

        # Episode loop
        while not done and not truncated:
            # Select action (Action-Guided Exploration during training)
            if np.random.random() < agent.epsilon:
                if np.random.random() < 0.90:
                    action = rule_agent.select_action(obs, last_info)
                else:
                    action = np.array([np.random.randint(0, n) for n in agent.action_dims])
            else:
                action = agent.select_action(obs, eval_mode=True)

            # Environment step
            next_obs, reward, done, truncated, step_info = env.step(action)

            # Store transition
            agent.store_transition(obs, action, reward, next_obs, done or truncated)
            total_steps += 1
            episode_steps += 1

            # Agent update
            if total_steps % 4 == 0:  # Update every 4 steps (frame-skip)
                train_metrics = agent.update()
                if train_metrics and total_steps % config.logging.metrics_every_steps == 0:
                    logger.log_training_step(
                        step=total_steps,
                        loss=train_metrics["loss"],
                        epsilon=train_metrics["epsilon"],
                        lr=train_metrics["lr"],
                        buffer_size=train_metrics["buffer_size"],
                        mean_td_error=train_metrics["mean_td_error"],
                    )

            # Accumulate episode metrics
            episode_reward += reward
            episode_pues.append(step_info.get("mean_pue", 1.5))
            episode_peak_temps.append(step_info.get("peak_inlet_temp", 25.0))
            episode_costs.append(step_info.get("total_energy_cost_rs", 0.0))
            episode_sla.append(step_info.get("sla_compliance_pct", 100.0))
            episode_battery_socs.append(step_info.get("mean_battery_soc", 90.0))

            obs = next_obs
            last_info = step_info

        # Episode complete — aggregate metrics
        ep_time = time.time() - ep_start_time
        ep_speed = episode_steps * config.environment.dt_seconds / ep_time  # sim-seconds per real-second

        episode_summary = {
            "mean_pue": float(np.mean(episode_pues)),
            "peak_inlet_temp": float(np.max(episode_peak_temps)),
            "peak_hotspot_temp": float(last_info.get("peak_hotspot_temp", 38.0)),
            "thermal_runaway_occurred": bool(last_info.get("thermal_runaway_occurred", False)),
            "mean_fan_speed": float(last_info.get("mean_fan_speed", 50.0)),
            "total_energy_cost_rs": float(np.sum(episode_costs)),
            "mean_battery_soc": float(np.mean(episode_battery_socs)),
            "min_battery_soc": float(np.min(episode_battery_socs)),
            "mean_power_factor": float(last_info.get("mean_power_factor", 0.97)),
            "mean_carbon_intensity": float(last_info.get("mean_carbon_intensity", 720.0)),
            "sla_compliance_pct": float(np.mean(episode_sla)),
            "mean_latency_ms": float(last_info.get("mean_latency_ms", 0.1)),
            "mean_packet_loss_pct": float(last_info.get("mean_packet_loss_pct", 0.0)),
            "mean_bandwidth_util_pct": float(last_info.get("mean_bandwidth_util_pct", 20.0)),
            "n_active_faults": int(last_info.get("n_active_faults", 0)),
            "curriculum_phase": current_spec.phase,
            "sim_speed_x": float(ep_speed / 1.0),  # vs real-time
        }

        # Log episode to TensorBoard
        logger.log_episode(episode, episode_reward, episode_steps, episode_summary)
        logger.log_scalar("train/sim_speed_x", ep_speed, step=episode)
        logger.log_scalar("curriculum/phase", float(current_spec.phase), step=episode)
        logger.log_scalar("curriculum/n_racks", float(current_spec.n_racks), step=episode)

        episode_rewards_window.append(episode_reward)
        if len(episode_rewards_window) > 100:
            episode_rewards_window.pop(0)

        # Evaluation vs baselines
        if (episode + 1) % config.training.eval_every_episodes == 0:
            eval_results = evaluator.evaluate_all(agent, current_spec, config)

            logger.log_evaluation(
                episode=episode,
                rl_metrics=eval_results["rl"],
                pid_metrics=eval_results["pid"],
                rule_metrics=eval_results["rule_based"],
            )

            # Log comparison metrics
            logger.log_scalar(
                "eval/rl_vs_rule_pue_improvement_pct",
                eval_results.get("rl_vs_rule_pue_improvement_pct", 0.0),
                step=episode,
            )
            logger.log_scalar(
                "eval/rl_vs_rule_energy_saving_pct",
                eval_results.get("rl_vs_rule_energy_saving_pct", 0.0),
                step=episode,
            )

            # Track best PUE for checkpoint
            rl_pue = eval_results["rl"]["pue"]
            if rl_pue < best_pue:
                best_pue = rl_pue
                agent.save_checkpoint(
                    checkpoint_dir / "best_model.pt",
                    episode=episode,
                    extra={"best_pue": best_pue, "eval_results": eval_results},
                )
                print(f"  [BEST] New best PUE: {best_pue:.4f} at episode {episode}")

        # Periodic checkpoint
        if (episode + 1) % config.training.checkpoint_every_episodes == 0:
            agent.save_checkpoint(
                checkpoint_dir / f"checkpoint_ep{episode:05d}.pt",
                episode=episode,
            )

        # Save latest results
        if (episode + 1) % 50 == 0:
            results_path = results_dir / "latest_training_results.json"
            with open(results_path, "w") as f:
                json.dump({
                    "episode": episode,
                    "total_steps": total_steps,
                    "mean_100ep_reward": float(np.mean(episode_rewards_window)),
                    "best_pue": float(best_pue),
                    "curriculum_phase": current_spec.phase,
                }, f, indent=2)

    # Final evaluation
    print("\n[TRAIN] Final evaluation...")
    final_spec = curriculum.get_env_spec(total_episodes - 1)
    final_results = evaluator.evaluate_all(agent, final_spec, config)
    evaluator.save_results(final_results, results_dir / "final_evaluation.json")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE -- Final Benchmarks")
    print("=" * 70)
    print(f"  RL Agent PUE:          {final_results['rl']['pue']:.4f}")
    print(f"  PID Baseline PUE:      {final_results['pid']['pue']:.4f}")
    print(f"  Rule-Based PUE:        {final_results['rule_based']['pue']:.4f}")
    print(f"  Energy savings vs rule:{final_results.get('rl_vs_rule_energy_saving_pct', 0):.1f}%")
    print(f"  SLA compliance:        {final_results['rl']['sla_compliance_pct']:.2f}%")
    print("=" * 70)

    # Save final checkpoint
    agent.save_checkpoint(checkpoint_dir / "final_model.pt", episode=total_episodes - 1)

    logger.close()
    env.close()

    return agent


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Control Intelligence — Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--episodes", type=int, default=None, help="Total training episodes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="Torch device (cpu/cuda/mps)")
    parser.add_argument("--n_racks", type=int, default=None, help="Override n_racks")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--run_name", type=str, default=None, help="TensorBoard run name")
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config) if args.config else None
    overrides = {}
    if args.n_racks:
        overrides["environment.n_racks"] = args.n_racks

    config = load_config(path=config_path, overrides=overrides)

    print("=" * 70)
    print("  CONTROL INTELLIGENCE -- AI7 Private Limited")
    print("  Simulation-First RL for Data Center Optimization")
    print("=" * 70)

    agent = run_training(
        config=config,
        total_episodes=args.episodes,
        seed=args.seed,
        device=args.device,
        resume_checkpoint=Path(args.resume) if args.resume else None,
        run_name=args.run_name,
    )

    return agent


if __name__ == "__main__":
    main()
