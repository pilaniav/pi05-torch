"""
Unit tests for RL fine-tuning (rl/): replay buffer, SAC, PLD policy, trainer, RL server.
"""

import math
import numpy as np
import types

import torch

from pi05.rl.config import SACConfig, get_rl_config
from pi05.rl.pld import Critic, PLDPolicy, ResidualActor
from pi05.rl.sac import SAC, ReplayBuffer
from pi05.rl.trainer import OnlineTrainer
from pi05.serving.websocket_server import RLPolicyServer


# Sizes for the fake base policy; actions use the real 23 dims so the reward's base_dims and
# arm_dims (R1Pro layout) are valid.
ACTION_DIM, HORIZON, STATE_DIM, SUMMARY_DIM = 23, 12, 5, 7


class FakeBasePolicy:
    """
    Stands in for frozen pi0.5 (meets BasePolicy): random chunk and summary, no model.
    """

    action_dim, action_horizon, state_dim, summary_dim = ACTION_DIM, HORIZON, STATE_DIM, SUMMARY_DIM

    def __init__(self):
        self.infer_calls = 0  # lets tests check replanning

    def infer(self, obs):
        self.infer_calls += 1
        return torch.rand(HORIZON, ACTION_DIM) * 2 - 1, torch.randn(SUMMARY_DIM)

    def normalize_state(self, obs):
        return torch.as_tensor(obs["state"], dtype=torch.float32)

    def unnormalize_actions(self, actions):
        return actions  # identity: robot units = normalized, enough for tests


class FakeTrainer:
    """Records what the RL server passes in; returns an action, or None at episode end."""

    def __init__(self):
        self.calls, self.resets, self.finished, self.env_steps = [], [], False, 0

    def step(self, env_id, obs, success, terminated, truncated):
        self.calls.append((env_id, dict(obs), success, terminated, truncated))
        return None if terminated or truncated else torch.ones(ACTION_DIM)

    def reset(self, env_id):
        self.resets.append(env_id)


def test_replay_buffer():
    buffer = ReplayBuffer(capacity=5, fields={"state": (3,), "reward": ()})

    # Add 7 transitions (as 4 + 3) into 5 slots: the 2 oldest are overwritten.
    for start, n in [(0, 4), (4, 3)]:
        ids = torch.arange(start, start + n, dtype=torch.float32)
        buffer.add({"state": ids[:, None].expand(n, 3), "reward": ids})
    assert len(buffer) == 5
    assert sorted(buffer.data["reward"].tolist()) == [2, 3, 4, 5, 6]

    # Sampling is with replacement, so a batch can be larger than the buffer.
    batch = buffer.sample(8)
    assert batch["state"].shape == (8, 3) and batch["reward"].shape == (8,)
    # Rows stay together: a sampled state matches its own reward.
    assert torch.equal(batch["state"][:, 0], batch["reward"])


def test_sac_update():
    torch.manual_seed(0)
    keys, obs_dim, action_dim, batch_size = ["state"], 4, 3, 8
    actor = ResidualActor(keys, obs_dim, action_dim, hidden_dim=16, num_layers=2)
    critics = torch.nn.ModuleList([Critic(keys, obs_dim, action_dim, 16, 2) for _ in range(2)])
    sac = SAC(actor, critics, action_dim, SACConfig(critic_updates_per_actor_update=2))

    batch = {
        "obs": {"state": torch.randn(batch_size, obs_dim)},
        "action": torch.rand(batch_size, action_dim) * 2 - 1,  # residuals in (-1, 1)
        "reward": torch.randn(batch_size),
        "next_obs": {"state": torch.randn(batch_size, obs_dim)},
        "done": torch.zeros(batch_size),
    }
    actor_before = [p.clone() for p in actor.parameters()]
    targets_before = [p.clone() for p in sac.target_critics.parameters()]

    # Call 1: critics only; the actor must not change yet.
    losses = sac.update(**batch)
    assert set(losses) == {"critic_loss", "alpha"}
    assert all(torch.equal(a, b) for a, b in zip(actor_before, actor.parameters()))

    # Call 2: critics, then actor and alpha.
    losses = sac.update(**batch)
    assert set(losses) == {"critic_loss", "actor_loss", "alpha_loss", "alpha"}
    assert all(math.isfinite(value) for value in losses.values())
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, actor.parameters()))
    assert losses["alpha"] != SACConfig().init_alpha

    # Target critics moved (tau blend), and never take gradients.
    after = list(sac.target_critics.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(targets_before, after))
    assert not any(p.requires_grad for p in after)


def test_trainer_episodes(tmp_path):
    torch.manual_seed(0)
    config = get_rl_config("pld_debug")
    config.trainer_config.warmup_steps = 5
    config.trainer_config.save_interval = 10
    config.trainer_config.output_dir = tmp_path
    base = FakeBasePolicy()
    policy = PLDPolicy(base, config.policy_config, config.learner_config.num_critics, "cpu")
    trainer = OnlineTrainer(policy, config, "cpu")

    def obs():
        return {"state": torch.randn(STATE_DIM)}

    # Two envs, messages interleaved, 10 actions each (one chunk: replan_steps = 10).
    for env_id in (0, 1):
        assert trainer.step(env_id, obs()).shape == (ACTION_DIM,)
    for _ in range(9):
        for env_id in (0, 1):
            assert trainer.step(env_id, obs()).shape == (ACTION_DIM,)
    # Env 0 succeeds (terminated), env 1 hits the time limit (truncated).
    assert trainer.step(0, obs(), success=True, terminated=True) is None
    assert trainer.step(1, obs(), truncated=True) is None

    # Transitions: env 0 keeps all 10 (the last holds the success), env 1 drops its last.
    assert trainer.env_steps == len(trainer.buffer) == 19
    data = {key: value[: len(trainer.buffer)] for key, value in trainer.buffer.data.items()}
    assert data["done"].sum() == 1  # only the terminated step
    assert data["reward"].max() > 0.5  # the +1 success, minus small penalties

    # Warmup: residual = 0 at first, used afterwards.
    assert torch.all(data["action"][0] == 0)
    assert data["action"].abs().sum() > 0

    # Episodes recorded in order; env memory and chunk caches cleared.
    assert trainer.num_episodes == 2
    assert list(trainer.recent_successes) == [1.0, 0.0]
    assert trainer.envs == {} and policy.cache == {}
    assert base.infer_calls == 2  # one chunk per env

    # Learning ran after warmup, and a checkpoint was saved and loads safely.
    assert "critic_loss" in trainer.last_losses
    checkpoint = torch.load(tmp_path / "step_10.pt")
    assert set(checkpoint["actor"]) == set(policy.actor.state_dict())


def test_rl_server_routes():
    # Train mode: flags are taken out of the obs and passed to the trainer, per client.
    trainer = FakeTrainer()
    server = RLPolicyServer(trainer, train=True, host="localhost", port=0)
    reply = server._act(3, {"state": [0.0]})
    assert reply.shape == (1, ACTION_DIM) and reply.dtype == np.float32
    assert server._act(3, {"state": [0.0], "success": True, "terminated": True}) is None
    env_id, obs, success, terminated, truncated = trainer.calls[-1]
    assert env_id == 3 and obs == {"state": [0.0]}
    assert success and terminated and not truncated
    server._reset(3)
    assert trainer.resets == [3]

    # Training finished: the server closes itself.
    closed = []
    server._server = types.SimpleNamespace(close=lambda: closed.append(True))
    trainer.finished = True
    server._act(4, {"state": [0.0]})
    assert closed == [True]

    # Eval mode: a real PLDPolicy acts per client; reset drops that client's chunk.
    policy = PLDPolicy(FakeBasePolicy(), get_rl_config("pld_debug").policy_config, 2, "cpu")
    server = RLPolicyServer(policy, train=False, host="localhost", port=0)
    assert server._act(0, {"state": torch.randn(STATE_DIM)}).shape == (1, ACTION_DIM)
    assert 0 in policy.cache
    server._reset(0)
    assert 0 not in policy.cache