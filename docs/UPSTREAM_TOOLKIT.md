# sts-lightspeed-toolkit

Reinforcement learning tools for Slay the Spire (desktop V2.3.4): a Python environment, a trained example model, and a
tool that plays any simulated run back in the real game so you can watch it and compare every step.

The simulator is [our fork of sts_lightspeed](https://github.com/bpblakely/sts_lightspeed); `scripts/build.py` fetches and builds it into `sim/`.

This is an unofficial fan project, not affiliated with or endorsed by Mega Crit. It contains no game files. You need
your own copy of the game only to watch runs in it; the simulator and the model run without it.

- Ironclad, Silent, Defect and Watcher, ascension 0 to 20 (A1 to A19 are best effort).
- The same seed and actions aim to give the same run, including RNG state.
- Observations hold only what a player can see (`sim/docs/env.md`).

## Quick start

Tested on Windows 11 with Visual Studio 2022 and Python 3.10. Other platforms are not tested. You need git, CMake 3.19+
and a C++17 compiler.

    git clone https://github.com/bpblakely/sts-lightspeed-toolkit.git
    cd sts-lightspeed-toolkit
    pip install numpy
    python scripts/build.py
    python -m sts_rl.check_env

Your first agent:

```python
import numpy as np
from sts_rl import StsVecEnv
from sts_rl.vec import random_actions

env = StsVecEnv(n=256, ascension=0, characters="defect")
obs, info = env.reset(seed=0)
rng = np.random.default_rng(0)
for _ in range(1000):
    obs, reward, terminated, truncated, info = env.step(random_actions(info["mask"], rng))
```

- `info["mask"]` lists the legal actions. Finished runs reset on their own and appear in `info["episodes"]`.
- `examples/random_policy.py` is a full loop with stats, a run archive and an HTML report.
- `examples/custom_rewards.py` shows custom reward terms.
- `sim/docs/env.md` is the full reference.

Gymnasium, one run per env (`pip install gymnasium`):

```python
import gymnasium as gym
import numpy as np
import sts_rl.gym_env  # registers the id

env = gym.make("sts_rl/SlayTheSpire-v0", ascension=0, character="defect")
obs, info = env.reset(seed=0)
terminated = truncated = False
while not (terminated or truncated):
    # Most actions are illegal on any given step, and an illegal one raises ValueError. Always use the mask.
    action = env.action_space.sample(mask=info["action_mask"].astype(np.int8))
    obs, reward, terminated, truncated, info = env.step(action)
```

## Example model

`examples/defect_a20/` holds a PPO model for Defect at A20, with the settings it was trained with in `config.json`:

    pip install torch
    python examples/defect_a20/play.py --runs 200

Trained for 144M agent steps. Over 1,000 simulated runs (A20 Defect, sampled actions) it reached floor 19.6 on average
(standard deviation 9.1, best 50) and won none, so treat it as a starting point, not a strong player.

The training script is not included. The model's code is in `examples/defect_a20/agent.py`.

## Watch a run in the real game

You need Slay the Spire on Steam (build V2.3.4), and the Workshop items ModTheSpire and BaseMod. Steam must be running.
Your saves and Workshop mods are not touched.

1. Copy `sts.config.example.json` to `sts.config.json` and set your paths:
   - `steam_game_dir`: the game install. It is only read.
   - `steam_workshop_dir`: Steam's `workshop/content/646570` folder. It is only read.
   - `truth_dir`: a new folder for a private copy of the game, about 520 MB.
2. Run the setup once. It downloads the pinned CommunicationMod and ECJ, copies your game, and builds the playback mod.
   It refuses any file whose hash differs from `TARGET.json`.

       python scripts/setup_game.py

3. Play a kept run (`RunArchive` writes these under `<out>/runs/`). The game opens and every step prints `ok` or `DIFF`
   against the simulator:

       python -m sts_rl.replay <run.json> --game --delay 0.6

A run replays exactly only on the simulator version that made it; `sts_rl.replay` checks that first. The repo path and
the Python path must not contain spaces. A `DIFF` line means the simulator and the game disagree: please report it.


## Rewards

`RewardConfig` sums its terms between the observation before and after each step. The defaults are `win=1.0`,
`heart=1.0` and `floor=0.01`; every other term is 0. Three examples:

```python
from sts_rl import RewardConfig

# 1. Clearing a floor: 0.01 per floor climbed, nothing else.
floors = RewardConfig(win=0.0, heart=0.0, floor=0.01)

# 2. Clearing an act: 0.25 each time the act number goes up (act 1 -> 2, 2 -> 3, 3 -> 4).
acts = RewardConfig(win=0.0, heart=0.0, floor=0.0, act=0.25)

# 3. Getting a key: 0.2 per key picked up (ruby, emerald, sapphire).
keys = RewardConfig(win=0.0, heart=0.0, floor=0.0, key=0.2)

# Combined:
combo = RewardConfig(win=1.0, heart=1.0, floor=0.01, act=0.25, key=0.2)

env = StsVecEnv(n=256, reward=combo)
```

Other terms: `combat`, `elite`, `boss` (per fight won), `hp`, `max_hp`, `gold`, `loss`, `step`, `act4`.

Custom rewards: `examples/custom_rewards.py` has runnable examples of each kind:

- `HealthyClimb`: a `RewardConfig` subclass that overrides `compute` (global block only: hp, gold, floor, act, keys).
- `ObsReward`: a wrapper that adds terms computed from the full observation, with two terms:
  - `damage_dealt`: monster hp lost.
  - `deck_synergy(POISON)` / `deck_synergy(STRENGTH)`: pays per matching card added to the deck.

Run `python examples/custom_rewards.py` to try them all with a random policy.
