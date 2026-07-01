"""
Control Intelligence — Prioritized Experience Replay Buffer
AI7 Private Limited

Implements a Sum-Tree based Prioritized Experience Replay (PER) buffer.

PER improves sample efficiency by replaying transitions proportional to their
TD-error magnitude, so the agent learns more from surprising experiences.

Key parameters:
  α (alpha):   Priority exponent. α=0 → uniform sampling. α=1 → full PER.
  β (beta):    Importance-sampling correction exponent. Annealed 0.4 → 1.0.
  ε (epsilon): Small floor added to priorities to prevent zero-priority transitions.

References:
  [1] Schaul, T. et al., "Prioritized Experience Replay," ICLR 2016.
      https://arxiv.org/abs/1511.05952
  [2] Sum-tree implementation: PyPI segment_tree, DeepMind Acme.
  [3] IS weights: Eq. (1) and (2) in Schaul et al. 2016.
"""
from __future__ import annotations

import numpy as np
from typing import Tuple, NamedTuple


# ---------------------------------------------------------------------------
# Sum-Tree Data Structure
# ---------------------------------------------------------------------------

class SumTree:
    """
    Binary sum-tree for efficient O(log N) priority sampling.

    The leaf nodes store priorities p_i.
    Parent nodes store sum of their children.
    Root stores total priority sum.

    Sampling: Generate random value s ∈ [0, total_priority].
    Traverse tree left/right based on subtree sums to find leaf.
    This gives O(log N) sampling vs O(N) linear scan.

    Reference: Schaul et al. 2016, Appendix B.2.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.n_leaf = capacity
        # Tree size: 2×capacity - 1 nodes
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.write_idx = 0  # Next leaf to write to

    def _propagate(self, idx: int, delta: float) -> None:
        """Update sum-tree from leaf to root after priority change."""
        parent = (idx - 1) // 2
        self.tree[parent] += delta
        if parent > 0:
            self._propagate(parent, delta)

    def update(self, idx: int, priority: float) -> None:
        """
        Update priority at leaf index idx.

        Args:
            idx: Tree index (not leaf index; use leaf_to_tree_idx).
            priority: New priority value (must be > 0).
        """
        delta = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, delta)

    def add(self, priority: float) -> int:
        """
        Add a new leaf with given priority.

        Returns the tree index of the new leaf.
        Uses circular buffer: overwrites oldest entry when full.
        """
        tree_idx = self.write_idx + self.capacity - 1
        self.update(tree_idx, priority)
        self.write_idx = (self.write_idx + 1) % self.capacity
        return tree_idx

    def get(self, s: float) -> Tuple[int, float, int]:
        """
        Find the leaf responsible for priority sum value s.

        Reference: Schaul et al. 2016, Appendix B.2, Algorithm 1.

        Args:
            s: Random value ∈ [0, total_priority].
        Returns:
            (tree_idx, priority, leaf_data_idx)
        """
        idx = 0  # Start at root
        while idx < self.capacity - 1:  # While not a leaf
            left = 2 * idx + 1
            right = left + 1
            if s <= self.tree[left] or right >= len(self.tree):
                idx = left
            else:
                s -= self.tree[left]
                idx = right

        data_idx = idx - (self.capacity - 1)
        return idx, self.tree[idx], data_idx

    @property
    def total(self) -> float:
        """Total priority sum (root node)."""
        return float(self.tree[0])


# ---------------------------------------------------------------------------
# Transition namedtuple
# ---------------------------------------------------------------------------

class Transition(NamedTuple):
    obs: np.ndarray
    action: np.ndarray
    reward: float
    next_obs: np.ndarray
    done: bool


# ---------------------------------------------------------------------------
# Prioritized Experience Replay Buffer
# ---------------------------------------------------------------------------

class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay buffer using a sum-tree.

    Sampling probability:
      P(i) = p_i^α / Σ_j p_j^α

    Importance-sampling weight (for unbiased gradient updates):
      w_i = (1/N × 1/P(i))^β / max_j w_j

    β is annealed from β_start → 1.0 over training to correct
    the bias introduced by non-uniform sampling.

    Reference: Schaul et al., "Prioritized Experience Replay," ICLR 2016.

    Args:
        capacity: Maximum number of transitions to store.
        alpha: Priority exponent α ∈ [0, 1]. 0 = uniform, 1 = full PER.
        beta_start: Initial IS correction exponent β.
        beta_steps: Steps to anneal β from beta_start to 1.0.
        epsilon: Floor priority to prevent P(i)=0.
    """

    def __init__(
        self,
        capacity: int = 1_000_000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_steps: int = 1_000_000,
        epsilon: float = 1e-6,
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.epsilon = epsilon

        self.tree = SumTree(capacity)
        self._current_step = 0
        self._size = 0

        # Storage arrays (pre-allocated for speed)
        # We'll initialize them lazily on first add (to know obs/action shapes)
        self._obs = None
        self._actions = None
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._next_obs = None
        self._dones = np.zeros(capacity, dtype=np.bool_)
        self._write_ptr = 0
        self._initialized = False

        # Max priority (for new transitions — start with max to ensure they're sampled)
        self._max_priority = 1.0

    def _init_storage(self, obs: np.ndarray, action: np.ndarray) -> None:
        """Lazily initialize storage arrays based on first transition shapes."""
        self._obs = np.zeros((self.capacity, *obs.shape), dtype=np.float32)
        self._next_obs = np.zeros((self.capacity, *obs.shape), dtype=np.float32)
        self._actions = np.zeros((self.capacity, *action.shape), dtype=np.int64)
        self._initialized = True

    @property
    def beta(self) -> float:
        """Current IS weight exponent, linearly annealed from beta_start to 1.0."""
        fraction = min(self._current_step / max(self.beta_steps, 1), 1.0)
        return self.beta_start + fraction * (1.0 - self.beta_start)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """
        Add a transition with maximum priority (ensures it's sampled at least once).

        New transitions get max priority so they are sampled before being evaluated.
        After sampling, their priority is updated to |TD error| + ε.

        Reference: Schaul et al. 2016, Section 3.3.
        """
        if not self._initialized:
            self._init_storage(obs, action)

        idx = self._write_ptr
        self._obs[idx] = obs
        self._actions[idx] = action
        self._rewards[idx] = reward
        self._next_obs[idx] = next_obs
        self._dones[idx] = done

        # New transitions get maximum priority
        priority = self._max_priority ** self.alpha
        self.tree.add(priority)

        self._write_ptr = (self._write_ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray
    ]:
        """
        Sample a batch of transitions according to priority.

        Strategy: Divide total priority into batch_size equal segments.
        Sample one transition uniformly from each segment.
        This ensures diverse sampling while respecting priorities.

        Reference: Schaul et al. 2016, Section 3.3, "Stratified sampling."

        Returns:
            obs, actions, rewards, next_obs, dones, weights, tree_indices
            - weights: IS correction weights of shape (batch_size,)
            - tree_indices: For updating priorities after TD-error computation
        """
        assert self._size >= batch_size, (
            f"Buffer has only {self._size} transitions, need {batch_size}"
        )

        batch_obs = np.zeros((batch_size, *self._obs.shape[1:]), dtype=np.float32)
        batch_actions = np.zeros((batch_size, *self._actions.shape[1:]), dtype=np.int64)
        batch_rewards = np.zeros(batch_size, dtype=np.float32)
        batch_next_obs = np.zeros((batch_size, *self._obs.shape[1:]), dtype=np.float32)
        batch_dones = np.zeros(batch_size, dtype=np.bool_)
        batch_weights = np.zeros(batch_size, dtype=np.float32)
        batch_tree_indices = np.zeros(batch_size, dtype=np.int64)

        total = self.tree.total
        segment = total / batch_size
        beta = self.beta

        # Min probability for IS weight normalization
        min_prob = np.min(self.tree.tree[-self.tree.capacity:][
            self.tree.tree[-self.tree.capacity:] > 0
        ]) / total if total > 0 else 1e-8
        max_weight = (min_prob * self._size) ** (-beta)

        for i in range(batch_size):
            # Stratified sampling
            s = self.tree.total * (i + self._initialized * np.random.random()) / batch_size
            s = float(np.clip(s, 0, total - 1e-8))

            tree_idx, priority, data_idx = self.tree.get(s)

            # IS weight
            prob = priority / total
            weight = (prob * self._size + 1e-10) ** (-beta)
            weight = weight / (max_weight + 1e-10)

            batch_obs[i] = self._obs[data_idx]
            batch_actions[i] = self._actions[data_idx]
            batch_rewards[i] = self._rewards[data_idx]
            batch_next_obs[i] = self._next_obs[data_idx]
            batch_dones[i] = self._dones[data_idx]
            batch_weights[i] = weight
            batch_tree_indices[i] = tree_idx

        return (
            batch_obs,
            batch_actions,
            batch_rewards,
            batch_next_obs,
            batch_dones,
            batch_weights,
            batch_tree_indices,
        )

    def update_priorities(self, tree_indices: np.ndarray, td_errors: np.ndarray) -> None:
        """
        Update priorities based on new TD errors.

        Priority: p_i = (|δ_i| + ε)^α

        Args:
            tree_indices: Tree indices from last sample() call.
            td_errors: TD errors |r + γ × max Q(s') - Q(s,a)| per transition.
        """
        for idx, error in zip(tree_indices, td_errors):
            priority = (float(abs(error)) + self.epsilon) ** self.alpha
            self.tree.update(int(idx), priority)
            self._max_priority = max(self._max_priority, float(abs(error)) + self.epsilon)

        self._current_step += len(td_errors)

    def __len__(self) -> int:
        return self._size

    @property
    def is_ready(self) -> bool:
        return self._initialized and self._size > 0
