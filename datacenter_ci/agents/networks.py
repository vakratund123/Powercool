"""
Control Intelligence — Dueling DQN Neural Network Architecture
AI7 Private Limited

Implements the Dueling Double DQN architecture:

  Input → LayerNorm →
  Shared Encoder (obs_dim → 512 → 256) →
  Dueling Heads:
    Value stream:     256 → 128 → 1
    Advantage stream: 256 → 128 → |A|
  Q(s,a) = V(s) + A(s,a) - mean(A(s,a))

References:
  [1] Wang, Z. et al., "Dueling Network Architectures for Deep Reinforcement
      Learning," ICML 2016. https://arxiv.org/abs/1511.06581
  [2] Van Hasselt, H. et al., "Deep Reinforcement Learning with Double Q-learning,"
      AAAI 2016. https://arxiv.org/abs/1509.06461
  [3] He, K. et al., "Delving Deep into Rectifiers," ICCV 2015 (Kaiming init).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DuelingDQN(nn.Module):
    """
    Dueling DQN with shared encoder and separate value/advantage streams.

    Architecture:
      Input (obs_dim,)
        → LayerNorm
        → Linear(obs_dim, 512) → GELU → LayerNorm
        → Linear(512, 256) → GELU
        [Split into two streams]
        Value stream:
          → Linear(256, 128) → GELU → Linear(128, 1)
        Advantage stream:
          → Linear(256, 128) → GELU → Linear(128, action_dim)
        Q(s,a) = V(s) + A(s,a) - mean(A(s,a))

    Design rationale for activation choice (GELU over ReLU):
      - GELU (Gaussian Error Linear Unit) provides smoother gradients
      - Less prone to dead neuron problem than ReLU
      - Empirically better in RL settings (Ref: LLM literature, Hendrycks 2016)

    Args:
        obs_dim: Dimensionality of input observation.
        action_dim: Total number of discrete actions.
        hidden_dim: Size of shared encoder output (default: 256).
        encoder_dim: Size of first encoder layer (default: 512).
        value_hidden: Value stream hidden size (default: 128).
        adv_hidden: Advantage stream hidden size (default: 128).
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        encoder_dim: int = 512,
        value_hidden: int = 128,
        adv_hidden: int = 128,
    ):
        super().__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # Shared encoder
        self.encoder = nn.Sequential(
            nn.LayerNorm(obs_dim),
            nn.Linear(obs_dim, encoder_dim),
            nn.GELU(),
            nn.LayerNorm(encoder_dim),
            nn.Linear(encoder_dim, hidden_dim),
            nn.GELU(),
        )

        # Value stream: V(s) — scalar state value
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, value_hidden),
            nn.GELU(),
            nn.Linear(value_hidden, 1),
        )

        # Advantage stream: A(s,a) — advantage of each action
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, adv_hidden),
            nn.GELU(),
            nn.Linear(adv_hidden, action_dim),
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """
        Kaiming uniform initialization for linear layers.

        Reference: He et al., "Delving Deep into Rectifiers," ICCV 2015.
        LayerNorm initialized to identity (weight=1, bias=0) by default in PyTorch.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass computing Q-values for all actions.

        Dueling combination formula (Wang et al., 2016, Eq. 9):
          Q(s,a) = V(s) + (A(s,a) - (1/|A|) × Σ_a' A(s,a'))

        Subtracting the mean advantage (rather than max) improves numerical
        stability and reduces over-fitting to the advantage scale.

        Args:
            obs: Observation tensor of shape (..., obs_dim).
        Returns:
            Q-values tensor of shape (..., action_dim).
        """
        shared = self.encoder(obs)

        value = self.value_stream(shared)          # (..., 1)
        advantage = self.advantage_stream(shared)  # (..., action_dim)

        # Dueling aggregation: Q = V + A - mean(A)
        q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)
        return q_values

    def get_action(self, obs: torch.Tensor) -> int:
        """
        Greedy action selection (argmax Q).

        Args:
            obs: Single observation tensor of shape (obs_dim,).
        Returns:
            Action index (int).
        """
        with torch.no_grad():
            q_values = self.forward(obs.unsqueeze(0))
            return int(q_values.argmax(dim=-1).item())


class MultiHeadDuelingDQN(nn.Module):
    """
    Multi-head Dueling DQN for MultiDiscrete action spaces.

    Instead of a single advantage head over all joint actions,
    this model has one separate advantage head per sub-action dimension.
    This prevents exponential action space blowup while enabling
    independent optimization of each control variable.

    The shared encoder captures correlations between domains.
    Each head specializes in one control axis.

    Architecture:
      Input → SharedEncoder →
        Head_0: Value+Advantage for fan_speed (5 actions)
        Head_1: Value+Advantage for crac_setpoint (5 actions)
        Head_2: Value+Advantage for coolant_flow (3 actions)
        Head_3: Value+Advantage for load_cap (6 actions)
        Head_4: Value+Advantage for ups_mode (3 actions)
        Head_5: Value+Advantage for demand_response (2 actions)
        Head_6: Value+Advantage for ecmp_paths (4 actions)
        Head_7: Value+Advantage for qos_priority (3 actions)
        Head_8: Value+Advantage for bw_allocation (3 actions)

    Action selection: For each head, independently take argmax.
    Training: One Bellman update per head (shared encoder updated jointly).

    Args:
        obs_dim: Dimensionality of input observation.
        action_dims: List of action counts per sub-action dimension.
        hidden_dim: Shared encoder output size.
        encoder_dim: First encoder layer size.
        head_hidden: Hidden size per head.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dims: list,
        hidden_dim: int = 256,
        encoder_dim: int = 512,
        head_hidden: int = 128,
    ):
        super().__init__()

        self.obs_dim = obs_dim
        self.action_dims = action_dims
        self.n_heads = len(action_dims)
        self.hidden_dim = hidden_dim

        # Shared encoder (same as DuelingDQN)
        self.encoder = nn.Sequential(
            nn.LayerNorm(obs_dim),
            nn.Linear(obs_dim, encoder_dim),
            nn.GELU(),
            nn.LayerNorm(encoder_dim),
            nn.Linear(encoder_dim, hidden_dim),
            nn.GELU(),
        )

        # Per-head value and advantage streams
        self.value_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, head_hidden),
                nn.GELU(),
                nn.Linear(head_hidden, 1),
            )
            for _ in action_dims
        ])

        self.advantage_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, head_hidden),
                nn.GELU(),
                nn.Linear(head_hidden, n_actions),
            )
            for n_actions in action_dims
        ])

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, obs: torch.Tensor) -> list:
        """
        Forward pass computing Q-values for each sub-action head.

        Args:
            obs: Observation tensor of shape (..., obs_dim).
        Returns:
            List of Q-value tensors, one per head: [(..., n_actions_i), ...]
        """
        shared = self.encoder(obs)

        q_values_per_head = []
        for i in range(self.n_heads):
            V = self.value_heads[i](shared)          # (..., 1)
            A = self.advantage_heads[i](shared)      # (..., n_actions_i)
            Q = V + A - A.mean(dim=-1, keepdim=True)
            q_values_per_head.append(Q)

        return q_values_per_head

    def get_actions(self, obs: torch.Tensor) -> list:
        """
        Greedy action selection for all heads.

        Args:
            obs: Single observation of shape (obs_dim,).
        Returns:
            List of action indices, one per head.
        """
        with torch.no_grad():
            q_per_head = self.forward(obs.unsqueeze(0))
            return [int(q.argmax(dim=-1).item()) for q in q_per_head]
