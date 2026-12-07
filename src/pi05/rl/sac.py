"""
Soft Actor-Critic: a replay buffer and the SAC update. Generic: works with any actor and
critics that follow the interfaces described below.
"""

import copy
import math

import torch
from torch import nn

from pi05.rl.config import SACConfig


class ReplayBuffer:
    """
    Fixed-size store of transitions; when full, new ones overwrite the oldest.
    The caller names the fields and their shapes, so any algorithm can use it, e.g.
        {"state": (23,), "action": (23,), "reward": (), "next_state": (23,), "done": ()}
    """

    def __init__(self, capacity: int, fields: dict[str, tuple[int, ...]], device="cpu"):
        self.capacity = capacity
        self.device = torch.device(device)
        self.data = {
            name: torch.zeros((capacity, *shape), device=self.device)
            for name, shape in fields.items()
        }
        self.next_index = 0  # slot the next transition is written to
        self.size = 0  # transitions stored so far, at most capacity

    def __len__(self) -> int:
        return self.size

    def add(self, transitions: dict[str, torch.Tensor]) -> None:
        """
        Add N transitions at once (e.g. one per env); every field has leading dim N.
        """
        n = next(iter(transitions.values())).shape[0]
        index = (self.next_index + torch.arange(n, device=self.device)) % self.capacity
        for name, buffer in self.data.items():
            buffer[index] = transitions[name].to(self.device, buffer.dtype)
        self.next_index = (self.next_index + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        """
        Random batch, drawn uniformly from all stored transitions.
        """
        index = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {name: buffer[index] for name, buffer in self.data.items()}


class SAC:
    """
    SAC learner (equations in SACConfig). Works with any actor and critics that follow:
        actor(obs) -> (action, log_prob)   action sampled so gradients flow through it;
                                           log_prob = log pi(action|obs), shape (B,)
        critic(obs, action) -> q           shape (B,)
    obs is a dict of tensors; SAC only passes it on.
    done = 1 only when the task truly ends (success or failure). At the time limit done = 0,
    because the robot could still have succeeded, so y keeps the Q(s') term.
    """

    def __init__(self, actor, critics: nn.ModuleList, action_dim: int, config: SACConfig):
        self.actor = actor
        self.critics = critics
        self.target_critics = copy.deepcopy(critics).requires_grad_(False)
        self.config = config
        self.num_updates = 0  # calls to update(), decides when the actor learns
        device = next(actor.parameters()).device
        self.log_alpha = torch.tensor(
            math.log(config.init_alpha), device=device, requires_grad=True
        )
        self.target_entropy = (
            -float(action_dim) if config.target_entropy is None else config.target_entropy
        )
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(critics.parameters(), lr=config.critic_lr)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().detach()

    def update_critics(self, obs, action, reward, next_obs, done) -> float:
        """
        One gradient step on L_critic; returns the loss. B = batch size.
            obs, next_obs: dict of tensors, each (B, ...), e.g. state (B, 23)
            action:        (B, action_dim), the actor's output (PLD: the residual)
            reward, done:  (B,)
        """
        with torch.no_grad():
            next_action, next_log_prob = self.actor(next_obs)
            next_q = torch.stack([q(next_obs, next_action) for q in self.target_critics])
            next_q = next_q.min(dim=0).values  # minimum over critics, shape (B,)
            y = reward + self.config.gamma * (1 - done) * (next_q - self.alpha * next_log_prob)
        q = torch.stack([critic(obs, action) for critic in self.critics])  # (num_critics, B)
        loss = ((q - y) ** 2).sum(dim=0).mean()
        self.critic_optimizer.zero_grad()
        loss.backward()
        self.critic_optimizer.step()
        return loss.item()

    def update_actor_and_alpha(self, obs) -> tuple[float, float]:
        """
        One gradient step on L_actor, then one on L_alpha; returns both losses.
            obs: dict of tensors, each (B, ...)
        """
        action, log_prob = self.actor(obs)  # fresh action from the current actor
        q = torch.stack([critic(obs, action) for critic in self.critics]).min(dim=0).values
        actor_loss = (self.alpha * log_prob - q).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # log_prob detached: L_alpha changes only log_alpha, not the actor.
        alpha_loss = (-self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        return actor_loss.item(), alpha_loss.item()

    @torch.no_grad()
    def update_target_critics(self) -> None:
        """
        Q_target = (1 - tau) * Q_target + tau * Q, for every parameter.
        """
        tau = self.config.tau
        for target, source in zip(self.target_critics.parameters(), self.critics.parameters()):
            target.mul_(1 - tau).add_(tau * source)

    def update(self, obs, action, reward, next_obs, done) -> dict[str, float]:
        """
        One SAC update on one batch (shapes as in update_critics). The critics learn on every
        call, the actor and alpha on every critic_updates_per_actor_update-th call.
        Returns the losses computed this call, plus alpha, for logging.
        """
        losses = {"critic_loss": self.update_critics(obs, action, reward, next_obs, done)}
        self.update_target_critics()
        self.num_updates += 1
        if self.num_updates % self.config.critic_updates_per_actor_update == 0:
            losses["actor_loss"], losses["alpha_loss"] = self.update_actor_and_alpha(obs)
        losses["alpha"] = self.alpha.item()
        return losses