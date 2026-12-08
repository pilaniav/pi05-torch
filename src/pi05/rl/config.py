"""
Configs for online RL fine-tuning of a frozen base policy (e.g. PLD: residual RL),
trained with SAC.
"""

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class SACConfig:
    """
    Soft Actor-Critic settings. s = state, a = action, r = reward, s' = next state,
    a' ~ pi(.|s') = a fresh action from the current actor.

    Critic target (one value y per transition, shared by both critics):
        y = r + gamma * (1 - done)
              * ( min(Q1_target(s', a'), Q2_target(s', a')) - alpha * log pi(a'|s') )
    Critic loss:
        L_critic = ( (Q1(s, a) - y)^2 + (Q2(s, a) - y)^2 ).mean()
    Actor loss (high Q, while staying random enough):
        L_actor = ( alpha * log pi(a|s) - min(Q1(s, a), Q2(s, a)) ).mean()
    Automatic alpha (log_alpha is learned with its own Adam optimizer, lr = alpha_lr):
        L_alpha = ( -log_alpha * (log pi(a|s) + target_entropy) ).mean()
        Policy too certain (entropy -log pi below target_entropy) -> alpha goes up,
        too random -> down.

        This is "SAC with automatic temperature", the version most libraries use (SB3, CleanRL).
        Original SAC used a fixed alpha.
    Target critics (slow copies, updated after each critic update):
        Q_target = (1 - tau) * Q_target + tau * Q
    """

    gamma: float = 0.999  # discount: a reward k steps ahead counts gamma^k
    tau: float = 0.005  # target critic update rate: Q_target = (1 - tau) * Q_target + tau * Q
    actor_lr: float = 3e-4  # Adam learning rate for the actor
    critic_lr: float = 3e-4  # Adam learning rate for the critics
    alpha_lr: float = 3e-4  # Adam learning rate for log_alpha (L_alpha above)
    init_alpha: float = 0.1  # starting alpha: weight of the entropy term in y and the actor loss
    target_entropy: float | None = None  # target for L_alpha. None = usual SAC choice, -action_dim
    batch_size: int = 256  # transitions sampled from the replay buffer per update (batch B)
    num_critics: int = 2  # twin critics: y and the actor loss use their minimum
    critic_updates_per_actor_update: int = 2  # critics take this many updates per actor update


@dataclass
class PLDConfig:
    """
    Residual policy settings (PLD Learn stage). The frozen base policy gives a_base;
    the residual actor adds a small bounded correction at every env step:
        a = a_base + residual_scale * tanh(u),   u ~ actor(state, a_base, features)
    Actor and critics are MLPs (Linear -> LayerNorm -> Tanh per hidden layer).
    """

    residual_scale: float = 0.1  # largest change to each action, added before unnormalizing
    hidden_dim: int = 256  # width of each hidden layer (actor and critics)
    num_layers: int = 3  # hidden layers per MLP
    replan_steps: int = 10  # chunk steps executed before the base policy is called again
    use_prefix_features: bool = True  # also feed the base model's VLM summary to the MLPs

    # Probe stage (collects data to distill into the base policy): each episode, the base
    # policy acts alone for a random number of steps in [0, probe_max_handover_steps], then
    # base + residual until the end.
    # Why: the data then starts from states the base policy really reaches, small mistakes
    # included, and shows the residual recovering from them; this is what the distilled
    # policy will face when it runs alone.
    probe_max_handover_steps: int = 500


@dataclass
class RewardConfig:
    """
    Reward per env step = sum of weight * term. Weights carry the sign (negative = penalty).
    Arm and torso terms use joint targets; base terms use base velocity commands.
        jerk:     arm: (a_t - 2 a_{t-1} + a_{t-2})^2 summed over joints; base: (v_t - v_{t-1})^2
        distance: arm: |a_t - a_{t-1}| summed over joints;               base: |v_t|
    Distance terms stay off until the success rate reaches distance_start_success, then ramp
    in, so early exploration is not punished for moving:
        weight = full_weight * min(1, steps_since_start / distance_ramp_steps)
    """

    success: float = 1.0  # given once, when the task is completed
    step: float = -0.001  # every step, so faster completion scores higher
    arm_jerk: float = -0.01  # starting guess, tune after first runs
    base_jerk: float = -0.01  # starting guess, tune after first runs
    arm_distance: float = -0.001  # starting guess, tune after first runs
    base_distance: float = -0.001  # starting guess, tune after first runs
    distance_start_success: float = 0.02  # success rate that turns distance terms on
    distance_ramp_steps: int = 50_000  # env steps after the start to reach full distance weight

    # Action dims per group (R1Pro layout: base 3, torso 4, arm L 7, grip L 1, arm R 7, grip R 1).
    base_dims: tuple[int, ...] = (0, 1, 2)
    # Torso and both arms. Grippers are left out: open/close is a jump by design, not jerk.
    arm_dims: tuple[int, ...] = tuple(range(3, 14)) + tuple(range(15, 22))

    # TODO: collision penalty. BEHAVIOR reports no collisions; needs contact checks in sim.


@dataclass
class TrainerConfig:
    """Online training loop: N sim processes collect transitions, SAC learns from the buffer."""

    num_envs: int = 1  # sim processes running in parallel, each with its own episode
    total_env_steps: int = 1_000_000  # transitions collected over the whole run, all envs
    buffer_size: int = 200_000  # transitions kept in the replay buffer; oldest dropped first
    warmup_steps: int = 5_000  # transitions from the base policy alone before updates start
    updates_per_env_step: int = 1  # SAC updates per collected transition
    success_window: int = 100  # Success rate = successes in the last N finished episodes
    log_interval: int = 1_000  # env steps between log lines
    save_interval: int = 50_000  # env steps between checkpoints
    seed: int = 0
    output_dir: Path = Path("rl_results")


@dataclass
class RLConfig:
    """Everything one RL run needs: the frozen base policy, the task, and the four parts above."""

    base_config_name: str = "pi05_b1k"  # model config of the frozen base policy
    base_checkpoint_dir: Path | None = None  # trained base weights; required for a real run
    policy_config: PLDConfig = field(default_factory=PLDConfig)
    learner_config: SACConfig = field(default_factory=SACConfig)
    reward_config: RewardConfig = field(default_factory=RewardConfig)
    trainer_config: TrainerConfig = field(default_factory=TrainerConfig)


RL_CONFIGS = {
    # Full run on BEHAVIOR.
    "pld_b1k": RLConfig(),
    # Tiny run for CPU tests: small nets, few steps, no real sim.
    "pld_debug": RLConfig(
        base_config_name="pi05_dev",
        policy_config=PLDConfig(hidden_dim=32, num_layers=2),
        learner_config=SACConfig(batch_size=8),
        trainer_config=TrainerConfig(
            total_env_steps=200, buffer_size=1_000, warmup_steps=20, save_interval=100
        ),
    ),
}


def get_rl_config(name: str) -> RLConfig:
    """
    Return a named RL config (a fresh copy, so callers can change it safely).
    """
    if name not in RL_CONFIGS:
        raise ValueError(f"Unknown RL config {name!r}. Options: {sorted(RL_CONFIGS)}")
    return copy.deepcopy(RL_CONFIGS[name])


def config_to_dict(config) -> dict:
    """
    Dataclass config -> nested dict of basic types (Path -> str), safe for torch.load.
    """
    return asdict(
        config,
        dict_factory=lambda items: {
            key: str(value) if isinstance(value, Path) else value for key, value in items
        },
    )