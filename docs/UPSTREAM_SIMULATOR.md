# sts_lightspeed: all characters, all ascensions, RL environment

A fork of [gamerpuppy/sts_lightspeed](https://github.com/gamerpuppy/sts_lightspeed), a fast C++ simulator of Slay the
Spire (desktop V2.3.4). It is unofficial, not affiliated with or endorsed by Mega Crit, and contains no game files.

What this fork adds:

- Silent, Defect and Watcher, next to Ironclad.
- Ascensions 0 to 20. A0 and A20 were checked most closely; A1 to A19 are best effort.
- Corrections found by comparing runs with the real game. The same seed and actions aim to give the same run, RNG included.
- `env::Env` and the Python module `sts_env`: one decision per step, an action mask, and observations that hold only what a
  player can see. Reference: `docs/env.md`.

Known gap: one recorded Silent case still differs from the game. The recorded runs are not public, so these results
cannot be checked from this repo alone. To compare a run with your own copy of the game, use
[sts-lightspeed-toolkit](https://github.com/bpblakely/sts-lightspeed-toolkit), which also has the Python layer, in-game playback and a trained example model.

## Build

Tested on Windows 11 with Visual Studio 2022 and Python 3.10. Other platforms are not tested. Upstream's console apps are
off by default (`-DSTS_UPSTREAM_APPS=ON`).

    git clone --recurse-submodules https://github.com/bpblakely/sts_lightspeed.git
    cd sts_lightspeed
    cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DSTS_PYTHON=ON -DPYTHON_EXECUTABLE=<python>
    cmake --build build --config Release --parallel

Checks and speed:

    build/Release/sts_env_check.exe check 200 20
    build/Release/sts_env_check.exe control 20
    build/Release/sts_env_check.exe bench 16 5


## Original sts_lightspeed README

For tree search and simulation of the popular rogue-like deckbuilder game Slay The Spire

**Features**
* c++ 17 compiled with gcc
* Standalone
* Designed to be 100% RNG accurate*
* Playable in console
* Speed: 1M random playouts in 5s with 16 threads
* Loading from save files (loading into combat currently only supported)
* Tree Search (best result, knowing the state of the game's rng)

**Planned Features**
* Tree search of possible game outcomes (not given the state of rng)

**Implementation Progress**
* All enemies
* All relics
* All Ironclad cards
* All colorless cards
* Everything outside of combat / all acts

**Getting Started**
* The project was built with Clion2021 and the [mingw64 toolchain](https://www.msys2.org/) on Windows 10
* The main target creates a simulator of the game that can be played in console.
* The test target creates a program with various commands that can be run, including random simulation
* Click the star button at the top of the repo :)

**Build tips**
* If your build fails with an error about not-return-only `constexpr` methods, ensure your compiler supports c++17.
* If CLion shows an error about not finding python libs when loading the cmake project, try opening CLion from the msys2 shell.
