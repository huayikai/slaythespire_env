# RL environment (`core/include/env/Env.h`, Python module `sts_env`)

One `env::Env` is one run of any character (Ironclad,
Silent, Defect, Watcher), stepped one player decision at a time. The Python module is a thin pybind11 layer (`bindings/sts_env.cpp`); no game logic lives in Python.

Build: `python scripts/build.py`. The module lands in `build/core/Release/`.

## API

Any ascension from 0 to 20 is accepted; A1 to A19 are best effort.

Most users want the Python package `bindings/sts_rl` (below). The native module underneath:

- `Env.reset(seed, ascension, final_act=True, character="ironclad")` (a name, case-free, `THE_SILENT` too, or an
  index into `CHARACTERS`), `character`, `step(a) -> bool` (False: the action is not valid; nothing changes),
  `observe() -> float32[OBS_SIZE]`, `mask() -> uint8[N_ACTIONS]`, `clone()`, `episode()` (the run so far, see
  "Episode log"), `record` (keep the episode log; default on), `done`, `won`, `lost`, `floor`, `seed`, `steps`.
- `VecEnv(n, ascension, threads=1, max_steps=0, final_act=True, record=True, characters=None)`: `characters` is
  None (Ironclad), one character for every slot, or a list of n (any mix; a slot keeps its character across its
  resets; numpy `character` holds the index per slot). A mixed batch gives each slot exactly what it gives alone
  (`sts_rl.check_env`). `reset(seeds)`,
  `step(actions) -> invalid count`, `pop_episodes()` (finished runs as dicts, each with `slot`), `env(i)` (a copy of
  slot i), `episode(i)`; numpy arrays `obs`, `final_obs`, `mask`, `terminated`, `truncated`, `won`, `floor`, `seed`.
  A slot that ends (game over: `terminated`; `max_steps` env steps without an end: `truncated`) keeps its last
  observation in `final_obs` and is reset at once with its next seed (`seed_i + k*n`); `obs` then holds the new run's
  first observation. Results do not depend on `threads` (OpenMP, one thread per slot per call).
- `CARD_FACTS` [upgraded, raw card id, fact] and `CARD_FACT_NAMES`: what each card's text says (damage, cost, block, draw, powers, ...), fixed, not part of the observation. Effects inside a card-specific action show only as `special`. `RELIC_FACTS` / `POTION_FACTS` [raw id, fact] with `RELIC_FACT_NAMES` / `POTION_FACT_NAMES` do the same for relics (tier, when they fire, what they do) and potions.
- Name tables (`CARD_NAMES`, `RELIC_NAMES`, `POTION_NAMES`, `MONSTER_NAMES`, `ENCOUNTER_NAMES`, `EVENT_NAMES`,
  `ROOM_NAMES`, `INTENT_NAMES`, `PLAYER_STATUS_NAMES`, `MONSTER_STATUS_NAMES`, `SCREEN_NAMES`, `CHOICE_KINDS`) are
  indexed by raw enum value; the observation stores value + 1. `OBS_LAYOUT`: block name -> (offset, rows, row width).
- No turn or step limit inside. The caller truncates and reports truncation, not a loss.
- An `Env` is a plain value: copies are independent. `GameContext::map` is a shared pointer, so the core now replaces
  the map object instead of writing it in place (copy-on-write: act change, burning elite cleared).

## Python package `sts_rl` (`bindings/sts_rl`)

Put `bindings/` on `sys.path` (or `PYTHONPATH=bindings`); it finds the module in `build/core/Release` (override with
`STS_ENV_BUILD`). Everything game-related stays in C++; the package wraps, names and summarises.

```python
from sts_rl import StsVecEnv, RewardConfig, RunStats, RunArchive
stats, archive = RunStats(), RunArchive("runs/rl/exp1", keep_top=20)
env = StsVecEnv(n=256, ascension=0, threads=16, max_steps=20000,
                reward=RewardConfig(win=1.0, floor=0.01), stats=stats, archive=archive)
obs, info = env.reset(seed=0)                   # info["mask"]: uint8 [n, 146]; env.action_masks() too
obs, rew, term, trunc, info = env.step(actions)  # info["final_obs"], info["episodes"] (finished runs)
logger.log(stats.to_scalars())                  # win_rate, floor_mean, death_floor_mean, cards_picked_mean, ...
```

- `StsVecEnv(..., start_share=0.5, start_max=6)`: training option, not the real game (off by default). That share of runs starts with one random rare and two random uncommons of the class in the deck, plus random class cards up to `start_max` in all, chosen from the seed without using the game's RNG. The run records `start_cards`, `sts_rl.replay` reproduces it, and the archive does not keep it, since it cannot be played back.
- `StsVecEnv(..., thin_share=0.12)`: training option, not the real game (off by default). A further share of runs, apart from `start_share`, starts with two Strikes and two Defends removed. The run records `start_thin`, `sts_rl.replay` reproduces it, and the archive does not keep it.
- `StsVecEnv(..., characters="ironclad")`: gymnasium-style vector API over `VecEnv`. Rewards come from
  `RewardConfig` (observation deltas: win, act 4, Heart, per key, loss, per floor, per act, per fight won (`combat`,
  `elite`, `boss`: the battle flag goes 1 -> 0 with the player alive; the room column picks the weight), hp, max hp,
  gold, gold earned (gains only), per step; the trainer owns the weights). `win` is paid for beating the act 3 boss whether the run ends there or goes on to
  act 4, so taking the keys never costs it; `act4` is extra on entering act 4 and `heart` replaces a second `win` for
  the Heart. `RunStats` splits by character (`by_character`, per-character scalars once there are two); the archive
  and report name the character. Returns and lengths are tracked
  per run and added to each finished run's dict (`return`, `length`). Run seeds: slot i starts with `run_seed(seed, i)`
  (sha256 of the base seed and i, never picked by result) and continues `+n` per finished run.
- `StsGymEnv` (`sts_rl.gym_env`): one run per env for libraries that want a `gymnasium.Env` (`Discrete(146)`,
  `info["action_mask"]`, `action_masks()` for sb3-contrib MaskablePPO; `reset(options={"run_seed": s})` starts an exact
  game seed). Passes `gymnasium.utils.env_checker` (with `invalid_action="noop"`; the default raises).
- `decode(obs)`, `render(obs, mask)`, `describe_action(obs, a)` (`sts_rl.obs`): the observation as names and numbers,
  a text screen, and an action as text ("play Bash -> JAW_WORM[0]", "choose 2: card Inflame").
- `examples/random_policy.py`: the shape of a training loop with stats, archive and report.
- Speed with a GPU policy: importing `sts_rl` sets `OMP_WAIT_POLICY=PASSIVE` (unless set), because spinning OpenMP
  threads after `VecEnv.step` slowed a 4096-env policy forward from 3 ms to 49 ms. Use `copy=False` and copy obs / mask
  into pinned buffers for the upload; with both, a 4096-env PPO rollout runs at 564k agent steps/s (16 env threads), and the PPO update becomes the limit.

## Episode log and observability

With `record` on (default) each run keeps a log in C++ (`Env.h` `Episode`), cheap enough to leave on (~8% of raw
C++ throughput; Python-side throughput is unchanged). A finished run's dict has: `seed`, `ascension`, `final_act`,
`won` / `lost` / `truncated`, `steps`, `floor`, `act`, `hp`, `max_hp`, `gold`, `potions_used`, the final `deck` and
`relics`, `cards_added` / `cards_removed` / `upgrades` (each with floor, act, card, source: neow, event, reward, shop,
rest, combat, boss_chest, treasure; and the event), `card_offers` (cards shown and the one `picked`, or None for a skip),
`relics_gained`, `path` (each floor: room, event, encounter, hp before / after, turns), `death` (floor, act, room,
encounter or event), `quality` (play quality counters, below), and `actions` (every env action index). The log is built from deck / relic diffs around each
step, so every source counts, including events and Neow.

- Play quality (`quality`; diagnostics only, never in the observation; estimates). Counted at each END_TURN in a
  normal battle state: `end_turns`; `end_turn_with_plays` (a card was still playable); `missed_kill` (one playable
  attack would have killed some monster: the card's base damage through `calculateCardDamage`, one hit, its other
  effects ignored); `missed_lethal` (one monster left and the playable attacks, greedy by damage per energy within the
  energy left, would have killed it). Per card play: `vuln_after_attack` (a monster hit by an attack this turn while
  not Vulnerable got Vulnerable later in the same turn: the Vulnerable card should have gone first). Multi-hit cards
  count one hit (missed counts are lower bounds there); Artifact, Intangible and damage caps are not modelled (upper
  bounds there).
- `RunStats`: win rate; floor mean / std / max; floor-reached and death-floor histograms; death rate per act; death
  causes; per-encounter fights, mean hp lost, turns and death rate; card picks per run and pick rate (taken / shown in
  card rewards), least picked cards, skip rate; upgrades per card and per source; cards added per source; removals;
  relic frequency and win rate with each relic; final deck composition (all runs and won runs); play quality rates
  (`quality_rates()`: per end turn and per run); card pick diversity (`pick_entropy_bits`: Shannon entropy of the
  picks; `trend_row()` for an over-time table). `to_scalars()` for
  TensorBoard / wandb, `summary()` for a console, `report_markdown()`, `report_html()`, `save` / `load` / `merge`.
- `RunArchive(root)`: `episodes.jsonl` gets every finished run's summary (no actions); `runs/` keeps the full,
  replayable record (summary + actions) of every win (up to `keep_wins`), the top-K returns, the top-K floors and an
  optional random sample (`sample_rate`). Files are named `<index>_<win|fNN>_<seed string>.json`.
- `python -m sts_rl.report <root>`: static HTML report (`<root>/report.html`) with the numbers above, the play
  quality rates, an over-time table (the run history in ten windows: mean floor, skip rate, pick diversity, top picks;
  a trainer without `episodes.jsonl` passes its own rows as `html_report(..., trend=rows)`), and the kept runs (wins
  first) with their seeds, replay commands and a floor-by-floor timeline (fights with hp, every card reward with what
  was offered and what was picked or SKIP, relics, upgrades, removals, quality counters); `--text` prints Markdown.

## Watching a run

A run is `(seed, ascension, final_act, actions)`; the sim is deterministic, so the same inputs give the same run.

- `python -m sts_rl.replay <run.json>`: re-simulates the run, checks it reproduces the recorded end state, and prints a
  summary (result, death, deck, relics, picks, upgrades, removals, path with fights and hp lost). `--log` prints every
  step (act, floor, screen, hp, the action as text); `--render` adds the full screen before each step.
- The seed string (`seed_string`, the game's `SeedHelper.getString`) is what the game's custom-seed box takes, so a run
  can be started by hand in the real game and followed next to the `--log` output.
- `python -m sts_rl.replay <run.json> --game`: converts the run and plays it in the real game (setup: `README.md`).
- A run replays exactly only on the core it was recorded with (a core fix can change legal moves or RNG use).
  `RunArchive` stamps `core` (git commit, `+dirty` with local core changes) into `meta.json` and every run; the replay
  names both versions on a mismatch.

## Action space (146)

| Index | Meaning |
|---|---|
| 0-49 | combat: play hand card `h` on monster slot `t`: `5*h + t`. Untargeted cards use `t = 0` only |
| 50-74 | drink potion slot `s` on slot `t`: `50 + 5*s + t` (untargeted and out of combat: `t = 0`) |
| 75-79 | discard potion slot `s` |
| 80 | end turn |
| 81-144 | choice `i` of the current screen or card select (`81 + i`) |
| 145 | confirm a many-card select (Purity-style exhaust, Gambling Chip, discard of exactly N, Well-Laid Plans retain of up to N, Scry of any number, Meditate of exactly N) |

Choice `i` per screen: rewards = the reward list in screen order (gold, cards per reward, relics, key, potions, skip, then with Singing Bowl one +2 max hp per card reward);
shop = 7 cards, 3 relics, 3 potions, card removal (13), leave (14); map = next node x (boss: 0); event = option i;
Neow = option i; rest = rest / smith / recall / lift / toke / dig / none; boss chest = relic 0-2, skip 3; treasure =
open / leave; deck grids = the grid card i (one pick per step, as the sim applies them); combat card selects = the
card as the game lists it (hand index; pile index for Exhume / Headbutt / Hologram / Liquid Memories / Meditate; grid
position for Secret Weapon / Technique / Seek / Omniscience; Scry grid 0 = the draw pile top; Discovery / Codex /
Foreign Influence 0-2, 3 = skip; Wish 0-2 = Become Almighty, Fame and Fortune, Live Forever, shown as those cards;
Stance Potion 0 = Wrath, 1 = Calm, shown as `EVENT_OPTION` with value stance + 1).

Selections that take several clicks in the game are env state, not sim state: many-card selects (hand, Scry grid,
Meditate discard pile) collect picks (picking again un-picks; at most 10) until confirm, then apply them in pick order; Match and Keep takes one card per step, shows
the first card face up, then flips the pair.

## Observation (2,511 floats, `OBS_VERSION` 4)

Ids are raw enum values + 1 (0 = empty). Offsets are constants in `Env.h` (`OBS_*`).

| Block | Content |
|---|---|
| global (32) | hp, max hp, gold, floor, act, ascension, screen, in battle, room, event, map x/y, keys, act boss, potion slots and ids, deck size, relic count, burning elite position, select task / count / picks, Match and Keep first pick, chest size, outcome |
| relics (40 x 2) | relic ids in pickup order; the number shown on the relic + 1, 0 when none |
| map (105 x 2) | room symbol per node, edge bits (x-1, x, x+1) |
| choices (64 x 13) | kind, 4 context values, valid; then advertised gold / current HP / max HP change, offered card ID / upgraded, offered potion ID, offered relic ID for supported event options. Context value 4 stores card instance misc where applicable. |
| deck (96 x 3) | card ID, upgraded, persistent misc in deck order |
| player (12 + 87) | hp, max hp, block, energy, turn, hand size, draw pile size, input state, base energy per turn, cards played, attacks played, cards discarded; every power's amount (1 for flag powers) |
| monsters (5 x 52) | id, hp, max hp, block, gone, half dead, targetable, intent, shown damage, hits; powers |
| hand (10 x 7) | card id, upgraded, cost this turn, playable, needs target, picked, instance misc |
| draw / discard / exhaust (64 x 3 each) | card ID, upgraded, instance misc; draw **sorted** by all three fields; discard and exhaust in pile order |
| class (64) | v2: [0] character + 1 (also out of combat), [1] stance (NEUTRAL, CALM, WRATH, DIVINITY), [2] orb slots, [3..32] 10 orbs x (type + 1 with 1 = empty slot, passive, evoke) in slot order (`ORB_NAMES`; only the first [2] slots are filled), [33..42] retain flag per hand card, [43] Well-Laid Plans retain amount, [44..55] the first 4 Nightmare copies due next turn (4 x: card id + 1, upgraded, count; the sim keeps any number), [56..61] Defect: Storm, Heatsinks, Machine Learning, Self Repair amounts, Lightning and Frost orbs channeled this combat (Thunder Strike, Blizzard), [62..63] Watcher: Mental Fortress, Rushdown amounts (Mantra, Devotion, Battle Hymn, Foresight, Like Water, Establishment, Deva Form, Fasting, Master Reality, Wave of the Hand, Omega, Blasphemy are PlayerStatus columns in the player block) |

Hidden and kept out: RNG streams, draw pile order, upcoming encounters / events / relic, card and potion pools, the
A20 second boss before it shows, chest gold before opening, face-down Match and Keep cards the player has not flipped,
monster move ids (the observation has the intent the game draws, `core/include/constants/MonsterIntents.h`), and every intent under
Runic Dome.

Secret Weapon / Technique: the game shows the draw pile's matching cards in a random order
(cardRandomRng). The core used draw pile positions, which would leak the draw order; it now
keeps the rng state from before the grid and rebuilds the shown order (`BattleContext::drawGridOrder`).

Card misc holds instance-dependent values such as Claw's damage bonus, Genetic Algorithm's block, or
Searing Blow's upgrade count. Event amounts describe advertised effects before modifiers, caps, and random outcomes.
Unsupported event offers have zero payload. Some visible relic counters and the shown order of monsters when it
differs from sim slots are still omitted.

## Training-only critic inputs

`VecEnv.enable_critic_training()` enables `critic_inputs()`. These arrays are separate from
`observe()`, the action mask and public previews. Layout version 3 exposes a fixed-width int16
row with block widths in `CRITIC_INPUT_LAYOUT`: true draw order (ID and upgrade), next monster
move IDs by combat slot, remaining normal and elite encounter queues plus the act's bosses,
three remaining event pools, and five ordered relic pools. Zero means absent. Move IDs are
indexed by `CRITIC_MOVE_NAMES`; all other IDs are raw enum value + 1.

The move block is a conditional result of ending the current turn on a disposable battle
copy. Slots are empty if the current decision cannot end the turn, the next turn has not been
reached, or the enemy is no longer present. Event pools are unordered eligibility candidates
and future acts' encounter queues are generated only on entering those acts.
Relic pools are in stored order. For example, elite rewards and boss chests draw from the
front, while shops request items from the back.
`critic_inputs(final=True)` returns rows for time-limit truncations before auto-reset.

## Checks (`build/core/Release/sts_env_check.exe`, `python -m sts_rl.check_env`)

Random uniform policy over the mask, fixed seed lists.

- `sts_env_check check 200 <asc>`: determinism and slot reuse (a reused env equals a fresh env over whole games),
  thread parity (8 threads), clone (copies every 7th step continue identically; a diverging copy leaves the original
  unchanged), hidden-state perturbation (every RNG stream re-seeded, relic / event / monster lists and the draw pile
  shuffled: observation and mask must not change).
- `sts_env_check control 20`: planted leaks (draw pile in pile order; cardRng counter in the observation) must be
  caught. Both caught.
- `python -m sts_rl.check_env`: VecEnv 1 thread == 8 threads (observations and finished runs), VecEnv slot == scalar
  Env (observation, done flag, `final_obs`, `won`, seed and the finished run's actions, incl. auto-reset with the next
  seed), clone from Python. OK at A0 and A20. (The per-slot flag comparison was added after a pybind bug gave the 1-D
  arrays stride 0, so every slot shared one `terminated` / `won` / `seed` cell; fixed 2026-11-01.)

Limits: the random policy reaches floor ~5 (A0) / ~3 (A20) on average, so deep-act screens get few checked states.
The perturbation check compares one frame; it does not catch hidden state that becomes visible later by design.

## Throughput (16-core desktop, random policy)

| Setup | A0 | A20 |
|---|---|---|
| C++ `sts_env_check bench 1 5` | 625k agent steps/s | 602k |
| C++ `sts_env_check bench 16 5` | 6.40M | 6.24M |
| Python `VecEnv` n=64, 1 thread (numpy policy included) | 439k | |
| Python `VecEnv` n=256, 8 / 16 threads (`record=False`) | 1.02M / 1.23M | |
| C++ `sts_env_check bench 16 5`, episode log on (default) | 6.29M | |
| Python `StsVecEnv` n=128 with rewards, `RunStats`, `RunArchive` (`examples/random_policy.py`) | 364k | |

One agent step = observe + mask + step; resets are counted in time, not as steps. The older `sts_bench` (1.9M/s) built
a smaller observation and an incomplete mask (no multi-select, no out-of-combat potions).

In-game playback is `verify/env_replay.py` (env actions to game commands) and `verify/playback.py` (plays them, compares
every step with the sim).
