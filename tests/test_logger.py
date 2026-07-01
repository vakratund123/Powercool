"""Unit tests for MetricsLogger, including the type-safety bugfix for log_evaluation."""
import sys
import os
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np

from datacenter_ci.utils.logger import MetricsLogger


@pytest.fixture
def logger(tmp_path):
    """Logger with TensorBoard disabled for unit testing."""
    return MetricsLogger(
        log_dir=str(tmp_path),
        use_tensorboard=False,
        use_wandb=False,
        run_name="test_run",
    )


class TestLogEvaluation:
    def test_log_evaluation_skips_string_agent_key(self, logger):
        """log_evaluation must not crash on the 'agent' string key in metrics dict."""
        rl_metrics = {
            "agent": "rl",           # This is a string — must be skipped
            "mean_reward": -5000.0,
            "pue": 1.4,
            "energy_cost": 500.0,
            "sla_compliance_pct": 99.5,
        }
        pid_metrics = {
            "agent": "pid",
            "mean_reward": -7000.0,
            "pue": 1.6,
            "energy_cost": 700.0,
            "sla_compliance_pct": 97.0,
        }
        rule_metrics = {
            "agent": "rule_based",
            "mean_reward": -9000.0,
            "pue": 1.9,
            "energy_cost": 1000.0,
            "sla_compliance_pct": 93.0,
        }
        # Must not raise
        logger.log_evaluation(episode=10, rl_metrics=rl_metrics,
                              pid_metrics=pid_metrics, rule_metrics=rule_metrics)

    def test_log_scalars_skips_nan_inf(self, logger):
        """log_scalars must silently skip NaN and Inf values."""
        metrics = {
            "valid": 1.0,
            "nan_val": float("nan"),
            "inf_val": float("inf"),
        }
        # Must not raise
        logger.log_scalars(metrics, step=0)

    def test_log_episode_no_crash_with_minimal_info(self, logger):
        """log_episode works with an empty info dict."""
        logger.log_episode(episode=0, episode_reward=-100.0,
                           episode_length=10, info={})

    def test_elapsed_time_positive(self, logger):
        """elapsed_time returns a positive float."""
        t = logger.elapsed_time()
        assert t >= 0.0

    def test_log_training_step_no_crash(self, logger):
        """log_training_step works without TensorBoard."""
        logger.log_training_step(
            step=100, loss=0.5, epsilon=0.9, lr=3e-4,
            buffer_size=1000, mean_td_error=1.2
        )

    def test_close_is_idempotent(self, logger):
        """close() can be called multiple times without error."""
        logger.close()
        logger.close()
