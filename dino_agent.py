"""Double-DQN agent for the Chrome Dino environment.

Standard off-policy DQN ingredients:

* replay buffer with uniform sampling,
* a target network synced every ``target_sync`` steps,
* epsilon-greedy exploration with exponential decay,
* Huber (smooth L1) loss and gradient clipping.

The network and buffer live in-process; the environment runs inside the browser
tab at many thousands of frames per second, so a handful of gradient steps per
environment step is what actually paces the run.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dino_model import DQN


class ReplayBuffer:
    """Fixed-capacity circular buffer of transitions."""

    def __init__(self, capacity: int, state_dim: int) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.bootstraps = np.ones(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(
        self,
        state: list[float],
        action: int,
        reward: float,
        next_state: list[float],
        done: bool,
        bootstrap: float = 1.0,
    ) -> None:
        i = self.pos
        self.states[i] = state
        self.next_states[i] = next_state
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = 1.0 if done else 0.0
        self.bootstraps[i] = 0.0 if done else bootstrap
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def push_batch(self, batch: dict) -> None:
        """Vectorized insert of a rollout's transitions.

        The batch arrives contiguous from ``FastDinoEnv.rollout``; wrap-around
        is handled by splitting into at most two slices.
        """
        n = len(batch["states"])
        if n <= 0:
            return
        cap = self.capacity
        boots = batch.get("bootstraps")
        if boots is None:
            boots = np.ones(n, dtype=np.float32)
        idx = (np.arange(self.pos, self.pos + n) % cap)
        self.states[idx] = batch["states"][:n]
        self.next_states[idx] = batch["next_states"][:n]
        self.actions[idx] = batch["actions"][:n]
        self.rewards[idx] = batch["rewards"][:n]
        self.dones[idx] = batch["dones"][:n]
        self.bootstraps[idx] = boots[:n]
        self.pos = int((self.pos + n) % cap)
        self.size = min(self.size + n, cap)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.states[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_states[idx]),
            torch.from_numpy(self.dones[idx]),
            torch.from_numpy(self.bootstraps[idx]),
        )

    def __len__(self) -> int:
        return self.size

class DinoAgent:
    """Owns the online/target networks and the learning update."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        buffer_size: int = 150_000,
        batch_size: int = 128,
        target_sync: int = 1_500,
        device: str | None = None,
    ) -> None:
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync = target_sync

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.online = DQN(state_dim, num_actions).to(self.device)
        self.target = DQN(state_dim, num_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

        self.buffer = ReplayBuffer(buffer_size, state_dim)
        self.learn_steps = 0

    # -- action selection --------------------------------------------------
    def act(self, state: list[float], epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(self.num_actions)
        with torch.no_grad():
            x = torch.as_tensor(state, dtype=torch.float32, device=self.device)
            q = self.online(x.unsqueeze(0))
            return int(torch.argmax(q, dim=1).item())

    # -- learning ----------------------------------------------------------
    def maybe_learn(self, min_buffer: int) -> float | None:
        """Run one gradient step if enough data is buffered.

        Returns the loss value, or None when the buffer is still too small.
        """
        if len(self.buffer) < min_buffer:
            return None

        states, actions, rewards, next_states, _dones, bootstraps = (
            self.buffer.sample(self.batch_size)
        )
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        bootstraps = bootstraps.to(self.device)

        # Current Q-values for the chosen actions.
        q_values = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN target: online net picks the action, target net scores it.
        # `bootstraps` already carries gamma**n (0 when the n-step window hit a
        # terminal state), so the n-step return is exactly rewards + b * next_q.
        with torch.no_grad():
            next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + bootstraps * next_q

        loss = self.loss_fn(q_values, targets)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())

        return float(loss.item())

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online": self.online.state_dict(),
                "target": self.target.state_dict(),
                "state_dim": self.state_dim,
                "num_actions": self.num_actions,
                "learn_steps": self.learn_steps,
            },
            path,
        )

    def load(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.online.load_state_dict(checkpoint["online"])
        self.target.load_state_dict(checkpoint.get("target", checkpoint["online"]))
        self.learn_steps = checkpoint.get("learn_steps", 0)
        return True

    def load_state(self, checkpoint: dict) -> None:
        self.online.load_state_dict(checkpoint["online"])
        self.target.load_state_dict(checkpoint.get("target", checkpoint["online"]))
