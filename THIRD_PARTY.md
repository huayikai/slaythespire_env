# Sources and local adaptations

The simulator and its environment bindings are from bpblakely/sts_lightspeed, based on gamerpuppy/sts_lightspeed.
The Python environment, statistics, archive, recorder and comparison tools are from bpblakely/sts-lightspeed-toolkit.
Exact source revisions are recorded in SOURCES.json. Their MIT license notices are retained at LICENSE and sim/LICENSE.md.
Vendored nlohmann/json and pybind11 retain their own license files.

This integration vendors the environment sources and the build-time dependencies, updates pybind11 for Python 3.12,
adds Linux position-independent linking and OpenMP discovery, and provides unified build, verification and benchmark scripts.
The local truth launcher escapes non-ASCII paths when writing Java Properties.
The comparison extension checks per-card playability, end-turn availability and RNG diagnostics on recorded traces.
Command conversion uses an explicit simulator final-act setting, allowing checks on servers without a game installation.
Python path registration is ASCII-escaped for Windows locales, and MSVC builds resolve Python headers and libraries through the active virtual environment.
The original toolkit's example model weights are available in its upstream repository.

Live comparison uses the user's separately installed game and interface mods.
