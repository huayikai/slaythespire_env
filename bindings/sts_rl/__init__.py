"""sts_rl: the friendly Python layer over the native ``sts_env`` module (docs/env.md).

    from sts_rl import StsVecEnv, RewardConfig, RunStats, RunArchive
    env = StsVecEnv(n=256, ascension=0, threads=16, max_steps=5000)
    obs, info = env.reset(seed=0)                     # info["mask"]: uint8 [n, N_ACTIONS]
    obs, rew, term, trunc, info = env.step(actions)   # info["episodes"]: finished runs (dicts), info["final_obs"]

Everything about the game happens in C++; this package only wraps, names and summarises.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

_REPO = Path(__file__).resolve().parents[2]
_BUILD = Path(os.environ.get("STS_ENV_BUILD", _REPO / "build" / "core" / "Release"))
if str(_BUILD) not in sys.path:
    sys.path.insert(0, str(_BUILD))
import sts_env as native  # noqa: E402  (build: python scripts/build.py)

from .seeds import seed_string, run_seed  # noqa: E402
from .rewards import RewardConfig  # noqa: E402
from .vec import StsVecEnv  # noqa: E402
from .obs import decode, describe_action, render  # noqa: E402
from .stats import RunStats  # noqa: E402
from .archive import RunArchive  # noqa: E402

N_ACTIONS = native.N_ACTIONS
OBS_SIZE = native.OBS_SIZE

__all__ = ["native", "StsVecEnv", "RewardConfig", "RunStats", "RunArchive", "decode", "describe_action", "render",
           "seed_string", "run_seed", "N_ACTIONS", "OBS_SIZE"]
