"""Set up in-game playback, from the paths in sts.config.json. Safe to run again: done steps are skipped.

    python scripts/setup_game.py

Needs Slay the Spire from Steam (build V2.3.4) and the Workshop items ModTheSpire (1605060445) and BaseMod (1605833019).
The Steam folders are only read. Steps: download the pinned CommunicationMod and ECJ into vendor/dl; copy the game
to <truth_dir>/game with the pinned mods; build the recorder mod; write the unlocked and unlocked_act4 profiles; check every hash in
TARGET.json.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from oracle import build_recorder, config, launch, make_profile  # noqa: E402

DOWNLOADS = {
    "CommunicationMod": ("CommunicationMod.jar",
                         "https://github.com/ForgottenArbiter/CommunicationMod/releases/download/v1.2.1/CommunicationMod.jar"),
    "ecj": ("ecj-3.26.0.jar", "https://repo1.maven.org/maven2/org/eclipse/jdt/ecj/3.26.0/ecj-3.26.0.jar"),
}
WORKSHOP = {"ModTheSpire": ("1605060445", "ModTheSpire.jar", "ModTheSpire.jar"),
            "BaseMod": ("1605833019", "BaseMod.jar", "mods/BaseMod.jar")}
SKIP_COPY = ("saves", "preferences", "betaPreferences", "mods", "sendToDevs", "runs")   # the player's data stays behind


def pinned(key: str) -> str:
    return launch.load_target()["files"][key]["sha256"]


def check(path: Path, key: str, hint: str = "") -> None:
    if not path.is_file():
        raise SystemExit(f"missing: {path}. {hint}")
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if h != pinned(key):
        raise SystemExit(f"{path}: sha256 {h} is not the pinned {key} (TARGET.json). {hint}")


def check_paths() -> None:
    # CommunicationMod splits its command on whitespace, without quoting (oracle/launch.py).
    for p in (Path(sys.executable), REPO):
        if " " in p.as_posix():
            raise SystemExit(f"this path must not contain spaces: {p}")


def download() -> None:
    dl = REPO / "vendor" / "dl"
    dl.mkdir(parents=True, exist_ok=True)
    for key, (name, url) in DOWNLOADS.items():
        path = dl / name
        if not path.is_file():
            print(f"downloading {url}", flush=True)
            with urllib.request.urlopen(url) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f)
        check(path, key, "Delete it and run this again.")


def copy_game(cfg: dict) -> None:
    steam, workshop = Path(cfg["steam_game_dir"]), Path(cfg["steam_workshop_dir"])
    check(steam / "desktop-1.0.jar", "desktop-1.0.jar",
          f"Check steam_game_dir in {config.config_path()}; playback needs the pinned game build V2.3.4.")
    for key, (item, name, _) in WORKSHOP.items():
        check(workshop / item / name, key, f"Subscribe to Workshop item {item} and check steam_workshop_dir; "
                                           "the pinned version is required.")
    game = launch.GAME_DIR
    if not (game / "desktop-1.0.jar").is_file():
        print(f"copying {steam} -> {game}", flush=True)
        game.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(steam, game, ignore=lambda d, names: [n for n in names if Path(d) == steam and n in SKIP_COPY],
                        dirs_exist_ok=True)
    (game / "mods").mkdir(exist_ok=True)
    for key, (item, name, dst) in WORKSHOP.items():
        if not (game / dst).is_file():
            shutil.copy2(workshop / item / name, game / dst)
        check(game / dst, key)
    if not (game / "mods" / "CommunicationMod.jar").is_file():
        shutil.copy2(REPO / "vendor" / "dl" / "CommunicationMod.jar", game / "mods")


def main() -> int:
    check_paths()
    cfg = config.load()
    download()
    copy_game(cfg)
    print("recorder", build_recorder.build(), flush=True)
    launch.install_recorder()
    for name, extra in (("unlocked", []), ("unlocked_act4", ["--act4"])):
        if not (launch.PROFILES_DIR / name).is_dir():
            make_profile.main(["--name", name, *extra])
    verified = launch.verify_target()
    print(json.dumps({k: v["sha256"][:12] for k, v in verified.items()}, indent=1))
    print("setup ok. Watch a run: python -m sts_rl.replay <run.json> --game")
    return 0


if __name__ == "__main__":
    sys.exit(main())
