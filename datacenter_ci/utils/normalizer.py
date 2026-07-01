"""
Control Intelligence — Running Observation Normalizer
AI7 Private Limited

Implements Welford's online algorithm for computing running mean and variance
of observations. Normalizes to zero mean, unit variance (clamped to [-5, 5]).

Reference:
  Welford, B. P. (1962). "Note on a method for calculating corrected sums of
  squares and products." Technometrics, 4(3), 419–420.
  
  Also used in: OpenAI Baselines VecNormalize, SB3 RunningMeanStd
"""
from __future__ import annotations

import numpy as np
import pickle
from pathlib import Path
from typing import Optional, Tuple


class RunningMeanStd:
    """
    Welford's online algorithm for computing running mean and variance
    of a stream of vectors (or scalars).

    Thread-safety: NOT thread-safe. Use one instance per worker.

    Args:
        shape: Shape of the input vectors. () for scalar.
        epsilon: Small constant added to variance to prevent division by zero.
        clip_range: Clamp normalized output to [-clip_range, clip_range].
    """

    def __init__(
        self,
        shape: Tuple[int, ...] = (),
        epsilon: float = 1e-8,
        clip_range: float = 5.0,
    ):
        self.shape = shape
        self.epsilon = epsilon
        self.clip_range = clip_range

        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 0

    def update(self, x: np.ndarray) -> None:
        """
        Update statistics with a new batch of observations.

        Args:
            x: New observations of shape (batch_size, *shape) or (*shape,).
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == len(self.shape):
            # Single observation — add batch dimension
            x = x[np.newaxis, ...]

        batch_size = x.shape[0]
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)

        # Welford's parallel update formula
        # Ref: Chan et al. "Updating Formulae" (1979)
        self._update_from_moments(batch_mean, batch_var, batch_size)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        """Merge batch statistics into running statistics (Welford parallel)."""
        tot_count = self.count + batch_count

        delta = batch_mean - self.mean
        new_mean = self.mean + delta * batch_count / max(tot_count, 1)

        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.count * batch_count / max(tot_count, 1)

        new_var = M2 / max(tot_count - 1, 1)

        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """
        Normalize x using current running statistics.

        Returns:
            Normalized array clipped to [-clip_range, clip_range].
        """
        x = np.asarray(x, dtype=np.float32)
        norm = (x - self.mean.astype(np.float32)) / np.sqrt(
            self.var.astype(np.float32) + self.epsilon
        )
        return np.clip(norm, -self.clip_range, self.clip_range).astype(np.float32)

    def denormalize(self, x_norm: np.ndarray) -> np.ndarray:
        """Reverse normalization (useful for interpreting actions in original scale)."""
        x_norm = np.asarray(x_norm, dtype=np.float32)
        return (
            x_norm * np.sqrt(self.var.astype(np.float32) + self.epsilon)
            + self.mean.astype(np.float32)
        )

    def save(self, path: Path) -> None:
        """Persist running statistics to disk."""
        with open(path, "wb") as f:
            pickle.dump({"mean": self.mean, "var": self.var, "count": self.count}, f)

    def load(self, path: Path) -> None:
        """Load running statistics from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.mean = data["mean"]
        self.var = data["var"]
        self.count = data["count"]

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var + self.epsilon)


class ObservationNormalizer:
    """
    Full observation normalizer for the DataCenter environment.

    Wraps a flat observation vector with a RunningMeanStd tracker.
    Supports warm-start (bypass normalization until enough samples collected).

    Args:
        obs_dim: Dimensionality of flat observation vector.
        warmup_steps: Number of steps to collect before normalizing.
                      During warmup, raw observations are returned (clipped).
        clip_range: Post-normalization clamp range.
    """

    def __init__(
        self,
        obs_dim: int,
        warmup_steps: int = 1000,
        clip_range: float = 5.0,
    ):
        self.obs_dim = obs_dim
        self.warmup_steps = warmup_steps
        self.rms = RunningMeanStd(shape=(obs_dim,), clip_range=clip_range)
        self._step = 0

    @property
    def is_warmed_up(self) -> bool:
        return self._step >= self.warmup_steps

    def update_and_normalize(self, obs: np.ndarray) -> np.ndarray:
        """
        Update running stats with obs and return normalized version.

        Args:
            obs: Raw observation vector of shape (obs_dim,).
        Returns:
            Normalized observation of shape (obs_dim,) in approximately [-5, 5].
        """
        obs = np.asarray(obs, dtype=np.float32)
        self.rms.update(obs)
        self._step += 1

        if not self.is_warmed_up:
            # Return raw obs during warmup (still clipped to prevent exploding values)
            return np.clip(obs, -10.0, 10.0).astype(np.float32)

        return self.rms.normalize(obs)

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        """Normalize without updating running stats (use at eval time)."""
        if not self.is_warmed_up:
            return np.clip(obs, -10.0, 10.0).astype(np.float32)
        return self.rms.normalize(obs)

    def save(self, path: Path) -> None:
        self.rms.save(path)

    def load(self, path: Path) -> None:
        self.rms.load(path)
        self._step = self.warmup_steps  # Mark as warmed up after loading
