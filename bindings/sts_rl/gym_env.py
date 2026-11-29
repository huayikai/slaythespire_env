"""Single-run gymnasium env, for libraries that want one (sb3-contrib MaskablePPO, CleanRL scripts, ...).
StsVecEnv is the fast path; this one steps one run per Python call.

    import gymnasium as gym
    import sts_rl.gym_env                    # registers the id
    env = gym.make("sts_rl/SlayTheSpire-v0", ascension=0, max_steps=20000, character="silent")
    obs, info = env.reset(seed=123)          # info["action_mask"]; env.action_masks() for sb3-contrib
    obs, r, term, trunc, info = env.step(a)  # at the end: info["episode_log"] (the run dict: seed, actions, deck, ...)
"""
from typing import Optional

import gymnasium as gym
import numpy as np

from . import native
from .rewards import RewardConfig
from .seeds import run_seed


class StsGymEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, ascension: int = 0, max_steps: int = 0, reward: Optional[RewardConfig] = None,
                 final_act: bool = True, record: bool = True, render_mode: Optional[str] = None,
                 invalid_action: str = "raise", character="ironclad"):
        if not 0 <= ascension <= 20:
            raise ValueError("ascension 0 to 20")
        self.ascension, self.max_steps, self.final_act = ascension, max_steps, final_act
        self.character = character
        self.reward_config = reward or RewardConfig()
        self.render_mode = render_mode
        self.invalid_action = invalid_action   # "raise" or "noop" (state unchanged, reward 0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(native.OBS_SIZE,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(native.N_ACTIONS)
        self.e = native.Env()
        self.e.record = record
        self._runs = 0
        self._base = None
        self._obs = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if options and "run_seed" in options:      # an exact game seed (to replay or study one run)
            s = int(options["run_seed"])
        else:
            if seed is not None or self._base is None:
                self._base = seed if seed is not None else int(self.np_random.integers(2 ** 62))
                self._runs = 0
            s = run_seed(self._base, self._runs)
            self._runs += 1
        self.e.reset(s, self.ascension, self.final_act, self.character)
        self._obs = self.e.observe()
        return self._obs, {"action_mask": self.e.mask(), "seed": s}

    def action_masks(self) -> np.ndarray:
        return self.e.mask().astype(bool)

    def step(self, action):
        before = self._obs
        if not self.e.step(int(action)):
            if self.invalid_action == "raise":
                raise ValueError(f"action {action} is not valid (check the mask)")
            return before, 0.0, False, False, {"action_mask": self.e.mask(), "invalid": True}
        self._obs = self.e.observe()
        term = bool(self.e.done)
        trunc = not term and self.max_steps > 0 and self.e.steps >= self.max_steps
        r = float(self.reward_config.compute(before[None], self._obs[None], np.array([self.e.won]),
                                             np.array([self.e.lost]), np.array([action]))[0])
        info = {"action_mask": self.e.mask()}
        if term or trunc:
            ep = self.e.episode()
            ep["truncated"] = trunc
            info["episode_log"] = ep
        return self._obs, r, term, trunc, info

    def render(self):
        from .obs import render
        return render(self._obs, self.e.mask())


gym.register(id="sts_rl/SlayTheSpire-v0", entry_point=StsGymEnv)
