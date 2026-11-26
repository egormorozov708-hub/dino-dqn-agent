"""DQN network for the Chrome Dino agent.

A small MLP that maps a normalized state vector to Q-values for each action.
Kept deliberately compact so it can learn from scratch inside a one-minute
budget on CPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DQN(nn.Module):
    """MLP: (state_dim) -> hidden -> hidden -> (num_actions).

    Architecture: Linear -> ReLU -> Linear -> ReLU -> Linear.
    Hidden layers use 128 units, which is plenty for the ~14-dim state space
    while staying fast on CPU.
    """

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_dim, num_actions),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, state_dim) -> (batch, num_actions)
        return self.net(x)
