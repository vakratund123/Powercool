"""
Control Intelligence — Double DQN Agent
AI7 Private Limited

Implements Double DQN with:
  - Dueling architecture (Multi-Head for MultiDiscrete action space)
  - Prioritized Experience Replay
  - Soft target network updates (Polyak averaging)
  - Epsilon-greedy exploration with exponential decay
  - Adam optimizer with cosine annealing LR schedule
  - Gradient clipping (max norm = 1.0)

Double DQN:
  Target: y = r + γ × Q_target(s', argmax_a Q_online(s', a))
  (Online network selects action; target network evaluates it)
  This decouples selection from evaluation, reducing maximization bias.

References:
  [1] Van Hasselt, H. et al., "Deep Reinforcement Learning with Double Q-learning,"
      AAAI 2016. https://arxiv.org/abs/1509.06461
  [2] Wang, Z. et al., "Dueling Network Architectures," ICML 2016.
  [3] Schaul, T. et al., "Prioritized Experience Replay," ICLR 2016.
  [4] Mnih, V. et al., "Human-level control through deep RL (DQN)," Nature 2015.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .networks import MultiHeadDuelingDQN
from .replay_buffer import PrioritizedReplayBuffer
from ..utils.config import AgentConfig


class DoubleDQNAgent:
    """
    Double DQN agent for MultiDiscrete action spaces.

    Uses a Multi-Head Dueling DQN where each head controls one sub-action
    (fan speed, CRAC setpoint, coolant flow, load cap, UPS mode, etc.).

    Training:
      For each head h:
        a*_h = argmax_a Q_online_h(s', a)          # Online network selects
        y_h  = r + γ × Q_target_h(s', a*_h)        # Target network evaluates
        loss += w × Huber(Q_online_h(s, a_h) - y_h) # Weighted IS loss

      Total loss = mean over all heads
      Backprop through shared encoder + all heads jointly.

    Args:
        obs_dim: Observation dimension.
        action_dims: List of action counts per sub-action head.
        config: AgentConfig from default.yaml.
        device: Torch device ("cpu", "cuda", "mps").
    """

    def __init__(
        self,
        obs_dim: int,
        action_dims: list,
        config: AgentConfig,
        device: Optional[str] = None,
    ):
        self.obs_dim = obs_dim
        self.action_dims = action_dims
        self.n_heads = len(action_dims)
        self.cfg = config

        # Device selection
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        # Online and target networks
        self.online_net = MultiHeadDuelingDQN(
            obs_dim=obs_dim,
            action_dims=action_dims,
            hidden_dim=config.hidden_dim,
            encoder_dim=config.obs_encoding_dim,
            head_hidden=config.advantage_hidden_dim,
        ).to(self.device)

        self.target_net = MultiHeadDuelingDQN(
            obs_dim=obs_dim,
            action_dims=action_dims,
            hidden_dim=config.hidden_dim,
            encoder_dim=config.obs_encoding_dim,
            head_hidden=config.advantage_hidden_dim,
        ).to(self.device)

        # Initialize target = online
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(
            self.online_net.parameters(),
            lr=config.learning_rate,
        )

        # LR scheduler: cosine annealing
        # Ref: Loshchilov & Hutter, "SGDR: Stochastic Gradient Descent with Warm Restarts," 2017
        self.lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=1_000_000,  # Steps for full cosine cycle
            eta_min=config.lr_min,
        )

        # Prioritized replay buffer
        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=config.replay_buffer_size,
            alpha=config.replay_per_alpha,
            beta_start=config.replay_per_beta_start,
            beta_steps=config.replay_per_beta_steps,
            epsilon=config.replay_per_epsilon,
        )

        # Exploration
        self.epsilon = config.epsilon_start
        self.epsilon_start = config.epsilon_start
        self.epsilon_end = config.epsilon_end
        self.epsilon_decay_steps = config.epsilon_decay_steps

        # Training state
        self.total_steps = 0
        self.updates_done = 0

        # Loss function: Huber loss (smooth L1)
        # More robust to outlier TD errors than MSE
        self.loss_fn = nn.SmoothL1Loss(reduction="none")

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, obs: np.ndarray, eval_mode: bool = False) -> np.ndarray:
        """
        Select action using epsilon-greedy policy.

        Exploration: With probability ε, sample random MultiDiscrete action.
        Exploitation: With probability (1-ε), use greedy action from each head.

        Args:
            obs: Observation array of shape (obs_dim,).
            eval_mode: If True, use greedy policy (ε=0).
        Returns:
            action: Array of shape (n_heads,) with sub-action indices.
        """
        if not eval_mode and self.rng.random() < self.epsilon:
            # Random action (one per head)
            return np.array([self.rng.integers(0, n) for n in self.action_dims])

        obs_tensor = torch.FloatTensor(obs).to(self.device)
        action_indices = self.online_net.get_actions(obs_tensor)
        return np.array(action_indices)

    @property
    def rng(self):
        if not hasattr(self, "_rng"):
            self._rng = np.random.default_rng()
        return self._rng

    def _update_epsilon(self) -> None:
        """
        Exponential epsilon decay.

        ε(t) = ε_end + (ε_start - ε_end) × exp(-t / τ)
        where τ = epsilon_decay_steps / log((ε_start - ε_end) / 0.01)
        
        Simplified: linear decay clipped at ε_end.
        """
        fraction = min(self.total_steps / self.epsilon_decay_steps, 1.0)
        self.epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * (
            1.0 - fraction
        )

    # ------------------------------------------------------------------
    # Experience storage
    # ------------------------------------------------------------------

    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Store a transition in the prioritized replay buffer."""
        self.replay_buffer.add(obs, action, reward, next_obs, done)
        self.total_steps += 1
        self._update_epsilon()

    # ------------------------------------------------------------------
    # Training update
    # ------------------------------------------------------------------

    def update(self) -> Optional[Dict]:
        """
        Perform one Double DQN gradient update.

        Algorithm (for each sub-action head h):
          1. Sample batch from PER buffer
          2. Compute Double DQN targets:
               a*_h = argmax_a Q_online_h(s', a)         [online selects]
               y_h = r + γ(1-done) × Q_target_h(s', a*_h) [target evaluates]
          3. Compute Huber loss weighted by IS weights:
               L_h = Σ_i w_i × Huber(Q_online_h(s_i, a_i_h) - y_h_i)
          4. Backpropagate L = mean_h(L_h), clip gradients
          5. Update PER priorities: p_i = |TD_error| + ε
          6. Soft update target network: θ_t ← τθ + (1-τ)θ_t

        Returns:
            Dict with loss and TD error stats, or None if buffer not ready.
        """
        if len(self.replay_buffer) < self.cfg.learning_starts:
            return None
        if len(self.replay_buffer) < self.cfg.batch_size:
            return None

        (
            obs_batch,
            action_batch,
            reward_batch,
            next_obs_batch,
            done_batch,
            weights_batch,
            tree_indices,
        ) = self.replay_buffer.sample(self.cfg.batch_size)

        # Convert to tensors
        obs_t = torch.FloatTensor(obs_batch).to(self.device)
        next_obs_t = torch.FloatTensor(next_obs_batch).to(self.device)
        reward_t = torch.FloatTensor(reward_batch).to(self.device)
        done_t = torch.FloatTensor(done_batch.astype(np.float32)).to(self.device)
        weights_t = torch.FloatTensor(weights_batch).to(self.device)
        # action_batch shape: (batch, n_heads)
        action_t = torch.LongTensor(action_batch).to(self.device)

        # Forward pass: Q-values for all heads
        # online_q_per_head[h]: shape (batch, n_actions_h)
        online_q_per_head = self.online_net(obs_t)

        # Next state Q-values (for Double DQN target)
        with torch.no_grad():
            # Online network selects action
            next_online_q = self.online_net(next_obs_t)
            # Target network evaluates selected action
            next_target_q = self.target_net(next_obs_t)

        total_loss = torch.tensor(0.0, device=self.device)
        all_td_errors = np.zeros(self.cfg.batch_size)

        for h in range(self.n_heads):
            # Current Q-values for chosen actions at head h
            # action_t[:, h] shape: (batch,)
            q_current = online_q_per_head[h].gather(
                1, action_t[:, h].unsqueeze(1)
            ).squeeze(1)  # (batch,)

            # Double DQN target
            # Step 1: Online network selects best next action
            next_action_h = next_online_q[h].argmax(dim=1)  # (batch,)
            # Step 2: Target network evaluates that action
            next_q_h = next_target_q[h].gather(
                1, next_action_h.unsqueeze(1)
            ).squeeze(1)  # (batch,)

            # Bellman target: y = r + γ(1-done) × Q_target(s', a*)
            target_q = reward_t + self.cfg.gamma * (1.0 - done_t) * next_q_h
            target_q = target_q.detach()

            # TD error (for PER priority update)
            td_error = (target_q - q_current).detach().cpu().numpy()
            all_td_errors += np.abs(td_error)

            # Huber loss weighted by IS correction weights
            element_loss = self.loss_fn(q_current, target_q)  # (batch,)
            weighted_loss = (weights_t * element_loss).mean()
            total_loss += weighted_loss

        # Average loss across all heads
        total_loss = total_loss / self.n_heads

        # Backpropagation
        self.optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping (max norm)
        grad_norm = nn.utils.clip_grad_norm_(
            self.online_net.parameters(),
            self.cfg.gradient_clip_norm,
        )

        self.optimizer.step()
        self.lr_scheduler.step()

        # Update PER priorities (mean TD error across heads)
        mean_td_errors = all_td_errors / self.n_heads
        self.replay_buffer.update_priorities(tree_indices, mean_td_errors)

        # Soft target network update: θ_t ← τθ_online + (1-τ)θ_t
        if self.updates_done % self.cfg.target_update_freq == 0:
            self._soft_update_target()

        self.updates_done += 1

        return {
            "loss": float(total_loss.item()),
            "mean_td_error": float(mean_td_errors.mean()),
            "max_td_error": float(mean_td_errors.max()),
            "grad_norm": float(grad_norm),
            "epsilon": float(self.epsilon),
            "lr": float(self.lr_scheduler.get_last_lr()[0]),
            "buffer_size": len(self.replay_buffer),
            "beta": float(self.replay_buffer.beta),
        }

    def _soft_update_target(self) -> None:
        """
        Polyak averaging (soft update) of target network.

        θ_target ← τ × θ_online + (1 - τ) × θ_target

        Reference: Lillicrap et al., "DDPG," ICLR 2016. Eq. (1).
        τ = 0.005 is the standard value for DQN variants.
        """
        tau = self.cfg.tau
        for target_param, online_param in zip(
            self.target_net.parameters(), self.online_net.parameters()
        ):
            target_param.data.copy_(
                tau * online_param.data + (1.0 - tau) * target_param.data
            )

    # ------------------------------------------------------------------
    # Checkpoint management
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: Path, episode: int, extra: Optional[Dict] = None) -> None:
        """
        Save agent state to disk.

        Saves: online and target network weights, optimizer state,
        LR scheduler state, training counters, epsilon.

        Args:
            path: File path for checkpoint (.pt extension).
            episode: Current episode number (for metadata).
            extra: Optional extra metadata dict.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "episode": episode,
            "total_steps": self.total_steps,
            "updates_done": self.updates_done,
            "epsilon": self.epsilon,
            "online_state_dict": self.online_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "lr_scheduler_state_dict": self.lr_scheduler.state_dict(),
            "obs_dim": self.obs_dim,
            "action_dims": self.action_dims,
            "config": self.cfg,
        }
        if extra:
            checkpoint.update(extra)

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: Path) -> Dict:
        """
        Load agent state from checkpoint.

        Args:
            path: Path to .pt checkpoint file.
        Returns:
            Checkpoint metadata dict (episode, total_steps, etc.).
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.online_net.load_state_dict(checkpoint["online_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])
        self.total_steps = checkpoint.get("total_steps", 0)
        self.updates_done = checkpoint.get("updates_done", 0)
        self.epsilon = checkpoint.get("epsilon", self.epsilon_end)

        return checkpoint

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def eval_mode(self) -> None:
        """Switch to evaluation mode (no exploration, no gradient tracking)."""
        self.online_net.eval()

    def train_mode(self) -> None:
        """Switch back to training mode."""
        self.online_net.train()

    @property
    def n_parameters(self) -> int:
        """Total number of trainable parameters in online network."""
        return sum(p.numel() for p in self.online_net.parameters() if p.requires_grad)
