"""
Online RL with a frozen base policy: envs send observations, the trainer answers with actions,
stores transitions, and runs SAC updates.
"""

import logging
from collections import deque

import torch

from pi05.rl.config import RLConfig, config_to_dict
from pi05.rl.pld import PLDPolicy
from pi05.rl.sac import SAC, ReplayBuffer


logger = logging.getLogger(__name__)


class OnlineTrainer:
    """
    Driven by env messages. Current design:
        - Each env message calls step() once; messages are handled one at a time.
        - step() acts (next action), stores the env's previous transition, runs SAC
          update(s), then returns the action.
        - Reward: BEHAVIOR's env.step returns its own reward, plus terminated, truncated and
          success (in info). We ignore its reward and build our own: +1 on success, plus
          penalties: step cost, arm and base jerk, and (once scheduled) arm and base distance.

    Cost (rough): an env step takes ~150 ms (sim + pi05 every 10 steps), a SAC update ~3-5 ms.
        8 envs:  ~50 transitions/s -> updates take ~15-25% of server time; fine.
        32 envs: ~200 transitions/s -> updates take ~60-100%; envs wait on SAC.

    TODO (to scale): actor-learner split. One thread answers envs and stores transitions; a
    second thread runs SAC updates in a loop (buffer shared, with a lock). Envs never wait
    on updates, and the update ratio then floats instead of being exactly 1.
    """

    def __init__(self, policy: PLDPolicy, config: RLConfig, device):
        self.policy = policy
        self.config = config
        self.device = torch.device(device)

        config.trainer_config.output_dir.mkdir(parents=True, exist_ok=True)

        action_dim = policy.base_policy.action_dim

        # Replay buffer fields: actor obs at t and t+1, the residual as "action", reward, done.
        fields = {}
        for key, dim in policy.obs_dims.items():
            fields[key] = (dim,)
            fields[f"next_{key}"] = (dim,)
        fields.update({"action": (action_dim,), "reward": (), "done": ()})
        self.buffer = ReplayBuffer(config.trainer_config.buffer_size, fields)  # on CPU

        self.sac = SAC(policy.actor, policy.critics, action_dim, config.learner_config)

        # Per env_id (dict key), the env's memory between its own steps:
        #     "pending":      (actor_obs_t, residual_t), completed by the env's next message
        #     "prev_actions": its last three actions sent (newest first), for jerk and distance
        # Messages from N envs arrive interleaved, so each env keeps its own entry.
        self.envs = {}

        # Run progress.
        # Transitions from all envs so far; drives warmup, logging, saving, stopping, ramp.
        self.env_steps = 0

        # 1 (success) or 0 per finished episode, last success_window episodes only.
        # Its mean is the success rate, for logs and for turning on distance terms.
        self.recent_successes = deque(maxlen=config.trainer_config.success_window)

        # None until the success rate first reaches distance_start_success, then the
        # env_steps of that moment, never changed again (a later dip keeps them on).
        self.distance_start_step = None

        # Losses of the latest SAC update, for logging (empty until learning starts).
        self.last_losses = {}

        # Episodes finished so far, all envs.
        self.num_episodes = 0

    @property
    def finished(self) -> bool:
        return self.env_steps >= self.config.trainer_config.total_env_steps

    def step(self, env_id, obs, success=False, terminated=False, truncated=False):
        """
        One message from env_id. 
        obs: its raw obs after the last action (or after reset).
        success, terminated, truncated: outcome of the last action (all False at episode
        start). 
        terminated = the task truly ended (success or failure); 
        truncated = time limit.
        Returns the next action (A,) in robot units, or None when the episode has ended.
        """
        env = self.envs.setdefault(env_id, {"pending": None, "prev_actions": []})

        # Complete the transition of the last action, now that its outcome is known.
        if env["pending"] is not None:
            reward = self._reward(env, success)
            if terminated or truncated:
                # terminated: keep it (it holds the success reward) with done = 1; next_obs is
                # unused, so the pending obs is a placeholder.
                # truncated: drop it (no next_obs, nothing special lost).
                if terminated:
                    self._store(env["pending"], reward, 1.0, env["pending"][0])
                self._end_episode(env_id, success)
                return None

        # Act. Warmup: base policy alone (residual = 0).
        use_residual = self.env_steps >= self.config.trainer_config.warmup_steps
        action, actor_obs, residual = self.policy.act(env_id, obs, use_residual=use_residual)

        if env["pending"] is not None:
            self._store(env["pending"], reward, 0.0, actor_obs)
            self._learn()
        env["pending"] = (actor_obs, residual)
        env["prev_actions"] = [action] + env["prev_actions"][:2]  # newest first, keep 3
        return action

    def reset(self, env_id) -> None:
        """
        Env restarted mid-episode (reset or disconnect): drop its unfinished episode.
        """
        self.envs.pop(env_id, None)
        self.policy.reset(env_id)
    
    def _end_episode(self, env_id, success) -> None:
        """
        Record the episode result and forget env_id's state; its next message starts fresh.
        """
        self.num_episodes += 1
        
        self.recent_successes.append(1.0 if success else 0.0)
        del self.envs[env_id]
        self.policy.reset(env_id)

        # Turn on distance terms once (the rate only changes when an episode ends). Wait for a
        # full window, so one lucky early episode (1 of 1 = 100%) does not trigger it.
        window = self.recent_successes
        if (
            self.distance_start_step is None
            and len(window) == window.maxlen
            and sum(window) / len(window) >= self.config.reward_config.distance_start_success
        ):
            self.distance_start_step = self.env_steps

    def _store(self, pending, reward, done, next_obs) -> None:
        """
        Add one transition (actor_obs_t, residual_t, reward_t, done_t, actor_obs_t+1) to the
        replay buffer. pending = (actor_obs_t, residual_t); next_obs = actor_obs_t+1.
        """
        obs, residual = pending
        transition = {
            "action": residual,
            "reward": torch.tensor(reward),
            "done": torch.tensor(done),
        }
        for key in obs:
            transition[key] = obs[key]  # e.g. "state"
            transition[f"next_{key}"] = next_obs[key]  # e.g. "next_state"

        # The buffer adds N transitions at once; here N = 1.
        self.buffer.add({key: value.unsqueeze(0) for key, value in transition.items()})
        self.env_steps += 1

        self._log_and_save()

    def _reward(self, env, success) -> float:
        """
        Reward of the last action a_t, from the terms in RewardConfig.
        """
        cfg = self.config.reward_config
        a = env["prev_actions"]  # robot units, newest first: a[0] = a_t, a[1] = a_t-1, ...
        base, arm = list(cfg.base_dims), list(cfg.arm_dims)

        reward = cfg.step + (cfg.success if success else 0.0)

        # Jerk: always on. Needs 2 actions for the base, 3 for the arm.
        if len(a) >= 2:
            reward += cfg.base_jerk * ((a[0][base] - a[1][base]) ** 2).sum()
        if len(a) >= 3:
            reward += cfg.arm_jerk * ((a[0][arm] - 2 * a[1][arm] + a[2][arm]) ** 2).sum()

        # Distance: scaled by the schedule (0 until turned on, then ramps to 1).
        scale = self._distance_scale()
        if scale > 0:
            reward += scale * cfg.base_distance * a[0][base].abs().sum()
            if len(a) >= 2:
                reward += scale * cfg.arm_distance * (a[0][arm] - a[1][arm]).abs().sum()

        return float(reward)

    def _distance_scale(self) -> float:
        """
        0 before distance terms turn on, then grows linearly to 1 over distance_ramp_steps.
        """
        if self.distance_start_step is None:
            return 0.0
        steps = self.env_steps - self.distance_start_step
        return min(1.0, steps / self.config.reward_config.distance_ramp_steps)

    def _learn(self) -> None:
        """
        After warmup: updates_per_env_step SAC updates, each on a fresh random batch.
        """
        trainer_cfg = self.config.trainer_config
        if self.env_steps <= trainer_cfg.warmup_steps:
            return
        for _ in range(trainer_cfg.updates_per_env_step):
            batch = self.buffer.sample(self.config.learner_config.batch_size)
            batch = {key: value.to(self.device) for key, value in batch.items()}

            # Flat buffer fields -> the dicts SAC passes to actor and critics.
            obs = {key: batch[key] for key in self.policy.obs_dims}
            next_obs = {key: batch[f"next_{key}"] for key in self.policy.obs_dims}

            self.last_losses = self.sac.update(
                obs, batch["action"], batch["reward"], next_obs, batch["done"]
            )

    def _log_and_save(self) -> None:
        """
        Log progress every log_interval env steps; save a checkpoint every save_interval.
        """
        trainer_cfg = self.config.trainer_config

        if self.env_steps % trainer_cfg.log_interval == 0:
            window = self.recent_successes
            success_rate = sum(window) / len(window) if window else 0.0
            losses = "  ".join(f"{name} {value:.4f}" for name, value in self.last_losses.items())
            logger.info(
                "env_step %d  episodes %d  success_rate %.3f (last %d)  distance_scale %.2f  %s",
                self.env_steps, self.num_episodes, success_rate, len(window),
                self._distance_scale(), losses,
            )

        if self.env_steps % trainer_cfg.save_interval == 0:
            path = trainer_cfg.output_dir / f"step_{self.env_steps}.pt"

            # Enough to run the policy (actor + config), inspect it (critics, alpha) and resume
            # training (optimizers, counters). Not saved: the replay buffer (several GB), so a
            # resumed run refills it before learning on full data again.
            torch.save(
                {
                    "config": config_to_dict(self.config),
                    "actor": self.policy.actor.state_dict(),
                    "critics": self.policy.critics.state_dict(),
                    "target_critics": self.sac.target_critics.state_dict(),
                    "log_alpha": self.sac.log_alpha.detach().cpu(),
                    "optimizers": {
                        "actor": self.sac.actor_optimizer.state_dict(),
                        "critic": self.sac.critic_optimizer.state_dict(),
                        "alpha": self.sac.alpha_optimizer.state_dict(),
                    },
                    "env_steps": self.env_steps,
                    "num_updates": self.sac.num_updates,
                    "num_episodes": self.num_episodes,
                    "recent_successes": list(self.recent_successes),
                    "distance_start_step": self.distance_start_step,
                },
                path,
            )

            # TODO: keep only the last N checkpoints (each ~30 MB; all are kept for now).

            logger.info("saved %s", path)