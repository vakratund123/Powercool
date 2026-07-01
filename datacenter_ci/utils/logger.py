"""
Control Intelligence — Training Metrics Logger
AI7 Private Limited

Wraps TensorBoard SummaryWriter with optional Weights & Biases integration.
Provides structured metric logging for all training and evaluation metrics.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, Optional, Any

import numpy as np

logger = logging.getLogger(__name__)


class MetricsLogger:
    """
    Unified logger for training metrics.

    Writes to TensorBoard by default. Optionally syncs to W&B.
    All metric writes are no-ops if the logger is not initialized.

    Args:
        log_dir: Directory for TensorBoard event files.
        use_tensorboard: Enable TensorBoard logging.
        use_wandb: Enable Weights & Biases logging.
        wandb_project: W&B project name.
        wandb_entity: W&B team/entity name.
        run_name: Unique run identifier.
    """

    def __init__(
        self,
        log_dir: str = "runs/",
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: str = "control-intelligence",
        wandb_entity: str = "ai7",
        run_name: Optional[str] = None,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._global_step = 0
        self._start_time = time.time()

        # Run name
        if run_name is None:
            run_name = f"ci_run_{int(time.time())}"
        self.run_name = run_name

        # TensorBoard
        self._tb_writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                tb_path = self.log_dir / run_name
                self._tb_writer = SummaryWriter(log_dir=str(tb_path))
                logger.info(f"TensorBoard logging to: {tb_path}")
            except ImportError:
                logger.warning("TensorBoard not installed. Run: pip install tensorboard")

        # Weights & Biases
        self._wandb = None
        if use_wandb:
            try:
                import wandb
                wandb.init(
                    project=wandb_project,
                    entity=wandb_entity,
                    name=run_name,
                    dir=str(self.log_dir),
                )
                self._wandb = wandb
                logger.info(f"W&B logging to project: {wandb_project}")
            except ImportError:
                logger.warning("wandb not installed. Run: pip install wandb")

        # Console logging
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    # ------------------------------------------------------------------
    # Core metric logging
    # ------------------------------------------------------------------

    def log_scalar(self, tag: str, value: float, step: Optional[int] = None) -> None:
        """Log a single scalar value."""
        step = step if step is not None else self._global_step
        if self._tb_writer:
            self._tb_writer.add_scalar(tag, value, global_step=step)
        if self._wandb:
            self._wandb.log({tag: value}, step=step)

    def log_scalars(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log multiple scalars at once."""
        step = step if step is not None else self._global_step
        for tag, value in metrics.items():
            if np.isfinite(value):
                self.log_scalar(tag, value, step=step)

    def log_histogram(self, tag: str, values: np.ndarray, step: Optional[int] = None) -> None:
        """Log a histogram (e.g. Q-value distribution)."""
        step = step if step is not None else self._global_step
        if self._tb_writer:
            self._tb_writer.add_histogram(tag, values, global_step=step)

    def log_episode(
        self,
        episode: int,
        episode_reward: float,
        episode_length: int,
        info: Dict[str, Any],
    ) -> None:
        """
        Log a complete episode summary. Called every episode.

        Args:
            episode: Episode number.
            episode_reward: Total undiscounted reward for the episode.
            episode_length: Number of steps in the episode.
            info: Physics metrics dict from the environment.
        """
        step = episode
        metrics = {
            "episode/reward": episode_reward,
            "episode/length": episode_length,
            "episode/reward_per_step": episode_reward / max(episode_length, 1),
        }

        # Cooling metrics
        if "mean_pue" in info:
            metrics["cooling/mean_pue"] = info["mean_pue"]
        if "peak_inlet_temp" in info:
            metrics["cooling/peak_inlet_temp_C"] = info["peak_inlet_temp"]
        if "peak_hotspot_temp" in info:
            metrics["cooling/peak_hotspot_temp_C"] = info["peak_hotspot_temp"]
        if "thermal_runaway_occurred" in info:
            metrics["cooling/thermal_runaway"] = float(info["thermal_runaway_occurred"])
        if "mean_fan_speed" in info:
            metrics["cooling/mean_fan_speed_pct"] = info["mean_fan_speed"]

        # Power metrics
        if "total_energy_cost_rs" in info:
            metrics["power/total_energy_cost_rs"] = info["total_energy_cost_rs"]
        if "mean_battery_soc" in info:
            metrics["power/mean_battery_soc_pct"] = info["mean_battery_soc"]
        if "min_battery_soc" in info:
            metrics["power/min_battery_soc_pct"] = info["min_battery_soc"]
        if "mean_power_factor" in info:
            metrics["power/mean_power_factor"] = info["mean_power_factor"]
        if "mean_carbon_intensity" in info:
            metrics["power/mean_carbon_gCO2_per_kWh"] = info["mean_carbon_intensity"]

        # Network metrics
        if "sla_compliance_pct" in info:
            metrics["network/sla_compliance_pct"] = info["sla_compliance_pct"]
        if "mean_latency_ms" in info:
            metrics["network/mean_latency_ms"] = info["mean_latency_ms"]
        if "mean_packet_loss_pct" in info:
            metrics["network/mean_packet_loss_pct"] = info["mean_packet_loss_pct"]
        if "mean_bandwidth_util_pct" in info:
            metrics["network/mean_bandwidth_util_pct"] = info["mean_bandwidth_util_pct"]

        self.log_scalars(metrics, step=step)

        # Console summary every 10 episodes
        if episode % 10 == 0:
            pue = info.get("mean_pue", float("nan"))
            temp = info.get("peak_inlet_temp", float("nan"))
            sla = info.get("sla_compliance_pct", float("nan"))
            cost = info.get("total_energy_cost_rs", float("nan"))
            logger.info(
                f"Episode {episode:4d} | Reward: {episode_reward:8.2f} | "
                f"PUE: {pue:.3f} | Peak Inlet: {temp:.1f}°C | "
                f"SLA: {sla:.1f}% | Cost: ₹{cost:.2f}"
            )

    def log_training_step(
        self,
        step: int,
        loss: float,
        epsilon: float,
        lr: float,
        buffer_size: int,
        mean_td_error: float,
    ) -> None:
        """Log agent training step metrics."""
        self._global_step = step
        self.log_scalars(
            {
                "train/loss": loss,
                "train/epsilon": epsilon,
                "train/learning_rate": lr,
                "train/replay_buffer_size": buffer_size,
                "train/mean_td_error": mean_td_error,
            },
            step=step,
        )

    def log_evaluation(
        self,
        episode: int,
        rl_metrics: Dict[str, float],
        pid_metrics: Dict[str, float],
        rule_metrics: Dict[str, float],
    ) -> None:
        """Log evaluation comparison between RL, PID, and rule-based controllers."""
        for key, val in rl_metrics.items():
            if isinstance(val, (int, float)) and np.isfinite(float(val)):
                self.log_scalar(f"eval/rl/{key}", float(val), step=episode)
        for key, val in pid_metrics.items():
            if isinstance(val, (int, float)) and np.isfinite(float(val)):
                self.log_scalar(f"eval/pid/{key}", float(val), step=episode)
        for key, val in rule_metrics.items():
            if isinstance(val, (int, float)) and np.isfinite(float(val)):
                self.log_scalar(f"eval/rule_based/{key}", float(val), step=episode)

        # Log relative improvement
        if "pue" in rl_metrics and "pue" in rule_metrics:
            rule_pue = rule_metrics["pue"]
            rl_pue = rl_metrics["pue"]
            if rule_pue > 0:
                pue_improvement = (rule_pue - rl_pue) / rule_pue * 100
                self.log_scalar("eval/pue_improvement_vs_rule_pct", pue_improvement, step=episode)

        if "energy_cost" in rl_metrics and "energy_cost" in rule_metrics:
            rule_cost = rule_metrics["energy_cost"]
            rl_cost = rl_metrics["energy_cost"]
            if rule_cost > 0:
                cost_saving = (rule_cost - rl_cost) / rule_cost * 100
                self.log_scalar("eval/energy_saving_vs_rule_pct", cost_saving, step=episode)

    def log_dtad_alert(
        self,
        step: int,
        sensor_group: str,
        anomaly_score: float,
        detection_time_s: float,
    ) -> None:
        """Log a DTAD anomaly detection event."""
        self.log_scalars(
            {
                f"dtad/anomaly_score/{sensor_group}": anomaly_score,
                "dtad/detection_time_seconds": detection_time_s,
            },
            step=step,
        )
        logger.warning(
            f"[DTAD ALERT] Step {step} | Sensor: {sensor_group} | "
            f"Score: {anomaly_score:.3f} | Detected in {detection_time_s:.1f}s"
        )

    def elapsed_time(self) -> float:
        """Return elapsed time since logger creation in seconds."""
        return time.time() - self._start_time

    def close(self) -> None:
        """Flush and close all logging backends."""
        if self._tb_writer:
            self._tb_writer.flush()
            self._tb_writer.close()
        if self._wandb:
            self._wandb.finish()
