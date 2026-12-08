"""
PLD (residual RL): a small actor adds a bounded correction to a frozen base policy's action.
The actor and critics here are trained with SAC; the base policy is never updated.
"""

import random
from typing import Protocol

import torch
from torch import nn

from pi05.rl.config import PLDConfig


LOG_STD_MIN = -5.0  # smallest std ~0.007
LOG_STD_MAX = 2.0  # largest std ~7.4


def mlp(input_dim: int, output_dim: int, hidden_dim: int, num_layers: int) -> nn.Sequential:
    """
    num_layers hidden layers of Linear -> LayerNorm -> Tanh, then a Linear output layer.
    """
    layers = []
    for i in range(num_layers):
        layers += [
            nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        ]
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


class ResidualActor(nn.Module):
    """
    Outputs the residual in (-1, 1) per action dim; the policy scales it and adds it to a_base.
        x        = obs entries named in input_keys, joined: e.g. state, a_base, VLM summary
        mean, std = net(x)
        u        ~ Normal(mean, std)    random sample, any real number
        residual = tanh(u)              squeezed into (-1, 1)
    """

    def __init__(self, input_keys, input_dim, action_dim, hidden_dim, num_layers):
        super().__init__()
        self.input_keys = list(input_keys)
        self.net = mlp(input_dim, 2 * action_dim, hidden_dim, num_layers)
        # Output layer starts at zero: mean 0 (no correction on average), std 1.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs, deterministic=False):
        """
        obs: dict of tensors, each (B, ...).
        Returns residual: (B, action_dim), in (-1, 1), and log_prob: (B,);
        log_prob is None if deterministic.
        """

        # Join along the last dim; every entry is per step, e.g.
        # state (B, 23) + base_action (B, 23), one action of the chunk + summary (B, 2048)
        # -> x (B, 2094).
        x = torch.cat([obs[key] for key in self.input_keys], dim=-1)

        mean, log_std = self.net(x).chunk(2, dim=-1)
        if deterministic:
            return torch.tanh(mean), None
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        normal = torch.distributions.Normal(mean, log_std.exp())

        # rsample, not sample: both draw u from Normal(mean, std), but
        #     rsample: u = mean + std * eps,  eps ~ Normal(0, 1)   gradient flows to mean, std
        #     sample:  u = (mean + std * eps).detach()              no gradient link
        # The actor loss improves the actor through Q(obs, r(u)), so it needs rsample.
        u = normal.rsample()

        residual = torch.tanh(u)

        # log pi(r | obs), where r = residual = tanh(u).
        # Rule: when you transform a random number, its probability density changes by how
        # much the transform stretches or squeezes. If tanh squeezes a region of u into a
        # smaller region of r, the same probability gets packed tighter, so the density goes
        # up (and down where it stretches).
        #
        # Step 1, change of variables:   p(r) = p(u) / |dr/du|
        #         p(u) is the Gaussian density of u, computed by normal.log_prob(u) in log form
        # Step 2, slope of tanh:         dr/du = 1 - tanh(u)^2 = 1 - r^2
        # Step 3, take logs:             log p(r) = log p(u) - log(1 - r^2)
        #   e.g. u = 0: r = 0,    1 - r^2 = 1,    no change
        #        u = 2: r = 0.96, 1 - r^2 = 0.07, log p(r) rises by 2.6 (packed near the edge)
        # Step 4, all dims: dims are sampled independently, so the joint probability is the
        #         product over dims and its log is the sum: (B, action_dim) -> (B,).
        #
        # Without step 3, log_prob would describe u, not the r we return. Near r = +-1 the
        # actor would look random while really stuck, so alpha would not push it to explore.
        # 1e-6 avoids log(0) at r = +-1. (SAC paper, Haarnoja et al. 2018, appendix C.)
        log_prob = (normal.log_prob(u) - torch.log(1 - residual.pow(2) + 1e-6)).sum(dim=-1)

        return residual, log_prob


class Critic(nn.Module):
    """
    Q(obs, r): expected future reward if residual r is applied now and the policy acts after.
        x = obs entries named in input_keys, joined, then r appended
        q = net(x)
    """

    def __init__(self, input_keys, input_dim, action_dim, hidden_dim, num_layers):
        super().__init__()
        self.input_keys = list(input_keys)
        self.net = mlp(input_dim + action_dim, 1, hidden_dim, num_layers)

    def forward(self, obs, residual):
        """
        obs: dict of tensors, each (B, ...); residual: (B, action_dim), in (-1, 1).
        Returns q: (B,).
        """

        # Same joined obs as the actor (e.g. (B, 2094)), then the residual (B, 23)
        # -> x (B, 2117).
        x = torch.cat([obs[key] for key in self.input_keys] + [residual], dim=-1)

        return self.net(x).squeeze(-1)


class BasePolicy(Protocol):
    """
    What PLD needs from the frozen base policy. Values are on the model's normalized scale,
    so one residual_scale fits every joint.
    """

    action_dim: int  # A
    action_horizon: int  # H, actions per chunk
    state_dim: int  # S
    summary_dim: int  # D, size of the VLM summary vector

    def infer(self, obs) -> tuple[torch.Tensor, torch.Tensor]:
        """
        One env's raw obs -> normalized action chunk (H, A) and VLM summary (D,).
        """

    def normalize_state(self, obs) -> torch.Tensor:
        """
        One env's raw obs -> normalized state (S,). Called every step, so it must be cheap.
        """

    def unnormalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Normalized actions (..., A) -> robot units (..., A).
        """


class PLDPolicy:
    """
    Frozen base policy + residual actor. Per env step:
        every replan_steps steps: chunk, summary = base_policy.infer(obs)
        a_base = next action of the cached chunk
        r      = actor(state, a_base, summary)
        a      = a_base + residual_scale * r      then unnormalized and sent to the robot
    Only the actor and critics are trained (by SAC); the base policy is never updated.

    Used by the trainer (act() each step: action to the env, actor_obs and residual to the
    replay buffer) and by the policy server for eval (act(explore=False), action only).
    SAC never calls act(); it trains self.actor and self.critics directly.

    Env obs vs actor obs: the env gives raw obs (images, proprio); act() turns it into
    actor_obs = (state, a_base, summary). One SAC transition uses actor obs only:
        (actor_obs_t, residual_t, reward_t, done_t, actor_obs_t+1)
    """

    def __init__(self, base_policy: BasePolicy, config: PLDConfig, num_critics: int, device):
        assert config.replan_steps <= base_policy.action_horizon, "replan_steps > chunk length"

        self.base_policy = base_policy
        self.config = config
        self.device = torch.device(device)

        self.obs_dims = {"state": base_policy.state_dim, "base_action": base_policy.action_dim}
        if config.use_prefix_features:
            self.obs_dims["summary"] = base_policy.summary_dim
        self.input_keys = list(self.obs_dims)
        input_dim = sum(self.obs_dims.values())
        
        sizes = (input_dim, base_policy.action_dim, config.hidden_dim, config.num_layers)
        self.actor = ResidualActor(self.input_keys, *sizes).to(self.device)
        self.critics = nn.ModuleList(
            [Critic(self.input_keys, *sizes) for _ in range(num_critics)]
        ).to(self.device)

        # Per env_id: {"chunk": (H, A), "summary": (D,), "step": next index in chunk}.
        # Filled by act() at each replan, removed by reset().
        self.cache = {}

    def reset(self, env_id) -> None:
        """
        Call when env_id starts a new episode. Drops its cached chunk, so the next act()
        replans from the new scene instead of finishing the old episode's chunk.
        """
        self.cache.pop(env_id, None)  # None: no error if env_id has no entry yet

    @torch.no_grad()
    def act(self, env_id, obs, explore=True, use_residual=True):
        """
        One env step for env_id. 
        obs         : that env's raw observation.
        explore     : True = sample the residual (training), False = use its mean (eval).
        use_residual: False = residual forced to 0, base policy alone (warmup).
        
        Returns:
            action:    (A,) robot units, sent to the env
            actor_obs: {"state": (S,), "base_action": (A,), "summary": (D,) if enabled}
            residual:  (A,) in (-1, 1), the actor's output
        """
        entry = self.cache.get(env_id)
        if entry is None or entry["step"] == self.config.replan_steps:
            chunk, summary = self.base_policy.infer(obs)  # frozen pi05, once per replan
            entry = {
                "chunk": chunk.to(self.device, torch.float32),
                "summary": summary.to(self.device, torch.float32),
                "step": 0,
            }
            self.cache[env_id] = entry
        a_base = entry["chunk"][entry["step"]]
        entry["step"] += 1

        state = self.base_policy.normalize_state(obs).to(self.device, torch.float32)
        actor_obs = {"state": state, "base_action": a_base}
        if self.config.use_prefix_features:
            actor_obs["summary"] = entry["summary"]

        if use_residual:
            # The actor expects a batch: add B = 1, then remove it.
            batch = {key: value.unsqueeze(0) for key, value in actor_obs.items()}
            residual, _ = self.actor(batch, deterministic=not explore)
            residual = residual.squeeze(0)
        else:
            residual = torch.zeros_like(a_base)

        action = a_base + self.config.residual_scale * residual
        return self.base_policy.unnormalize_actions(action), actor_obs, residual


class ProbePolicy:
    """
    PLD Probe stage: per episode, the base policy acts alone for a random number of steps,
    then base + residual until the end. Same act() / reset() as PLDPolicy, so the policy
    server serves it the same way (no training).
    """

    def __init__(self, policy: PLDPolicy, max_handover_steps: int, seed: int = 0):
        self.policy = policy
        self.max_handover_steps = max_handover_steps
        self.rng = random.Random(seed)
        self.episodes = {}  # env_id -> {"handover": step the residual turns on, "step": n}

    def act(self, env_id, obs, explore=False):
        episode = self.episodes.setdefault(
            env_id, {"handover": self.rng.randint(0, self.max_handover_steps), "step": 0}
        )
        use_residual = episode["step"] >= episode["handover"]
        episode["step"] += 1
        return self.policy.act(env_id, obs, explore=explore, use_residual=use_residual)

    def reset(self, env_id) -> None:
        """
        New episode in env_id: a new handover step on its next act().
        """
        self.episodes.pop(env_id, None)
        self.policy.reset(env_id)