"""Launch the pinned truth game (ModTheSpire + BaseMod + CommunicationMod) under controlled conditions.

What this module does, in order (every step refuses loudly on a problem):

1. ``verify_target()``: sha256 + size of every file listed in ``TARGET.json`` (and of the truth-copy mod jars) must
   match.  The truth copy's ``mods/`` folder must contain exactly BaseMod.jar and CommunicationMod.jar.
2. ``restore_profile(name)``: wipe the game's ``preferences/``, ``saves/``, ``betaPreferences/``, logs and
   ``info.displayconfig`` in the truth copy and copy the pinned snapshot ``<truth_dir>/profiles/<name>/`` in.
3. Write the CommunicationMod config (``command=`` is our relay, ``runAtGameStart=true``) into a private
   ``LOCALAPPDATA`` and start ``jre/bin/java.exe -jar ModTheSpire.jar --skip-launcher --skip-intro --mods ...``.
4. Read the ModTheSpire log and check that exactly the pinned mods loaded (ids and versions taken from the pinned jars'
   ``ModTheSpire.json``).  ModTheSpire also scans the user's Steam Workshop items; a Workshop copy of ``basemod`` or
   ``CommunicationMod`` with a *greater* version would silently replace the truth-copy jar, so the logged versions must equal the pinned ones.  Any other mod in the list is fatal.

Where ModTheSpire / the game write:

* ``SpireConfig``/``ConfigUtils``: ``%LOCALAPPDATA%/ModTheSpire/...`` (falls back to ``%APPDATA%``).  CommunicationMod's
  config is ``%LOCALAPPDATA%/ModTheSpire/CommunicationMod/config.properties``.  We set ``LOCALAPPDATA``, ``APPDATA``,
  ``TEMP``, ``TMP`` (``java.io.tmpdir``: ModTheSpire unpacks kotlin jars, libgdx unpacks natives, hsperfdata),
  ``USERPROFILE`` and ``HOME`` for the child process only, all under ``<truth_dir>/appdata``.
* The game itself writes ``preferences/``, ``saves/``, ``betaPreferences/``, ``sendToDevs/logs/`` and
  ``info.displayconfig`` relative to its cwd (``<truth_dir>/game``), plus ``communication_mod_errors.log`` (stderr of
  the relay).
* Not controllable from here: the Steam client itself (the game and ModTheSpire's Workshop scan talk to the running
  Steam client through steam_api; steam_appid.txt in the truth copy).

The CommunicationMod ``command`` value is split on whitespace without quoting, and the file is read as Java
``Properties`` (backslash is an escape), so all paths in it use forward slashes and must not contain spaces.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from . import config

REPO = Path(__file__).resolve().parents[1]
TRUTH_ROOT = config.truth_root()
GAME_DIR = TRUTH_ROOT / "game"           # instance 0
PROFILES_DIR = TRUTH_ROOT / "profiles"   # shared by all instances
APPDATA_DIR = TRUTH_ROOT / "appdata"     # instance 0
JAVA = GAME_DIR / "jre" / "bin" / "java.exe"


MAX_GAMES = 16
_tls = threading.local()


def current_instance() -> int:
    return getattr(_tls, "instance", 0)


@contextmanager
def instance_scope(instance: int) -> Iterator[int]:
    old = current_instance()
    _tls.instance = _check_instance(instance)
    try:
        yield instance
    finally:
        _tls.instance = old


def _check_instance(instance: Optional[int]) -> int:
    if instance is None:
        return current_instance()
    if not isinstance(instance, int) or isinstance(instance, bool) or instance < 0:
        raise LaunchError(f"bad instance {instance!r}")
    if instance >= MAX_GAMES:
        raise LaunchError(f"instance {instance} refused: at most {MAX_GAMES} games (instances 0 .. {MAX_GAMES - 1})")
    return instance


def game_dir(instance: Optional[int] = None) -> Path:
    k = _check_instance(instance)
    return GAME_DIR if k == 0 else TRUTH_ROOT / f"game-{k}"


def appdata_dir(instance: Optional[int] = None) -> Path:
    k = _check_instance(instance)
    return APPDATA_DIR if k == 0 else TRUTH_ROOT / f"appdata-{k}"


def java_exe(instance: Optional[int] = None) -> Path:
    return game_dir(instance) / "jre" / "bin" / "java.exe"
PYTHON = Path(sys.executable)

# Files/dirs of the game's cwd that make up a "profile" (what the game persists).
PROFILE_DIRS = ("preferences", "saves", "betaPreferences")
PROFILE_FILES = ("info.displayconfig",)
# Other things the game/mod wrote into its cwd during a run; removed before every launch.
RUN_DEBRIS = ("communication_mod_errors.log", "sendToDevs/logs", "sendToDevs/mts_process_launch.log",
              "sendToDevs/mts_launcher.log", "runs")
EXPECTED_MOD_JARS = ("BaseMod.jar", "CommunicationMod.jar", "stsrecorder.jar")
# jars (by TARGET.json key) that must be the ones in use; each maps to its pinned mod id for ModTheSpire's --mods.
MOD_JARS = {"BaseMod": "BaseMod.jar", "CommunicationMod": "CommunicationMod.jar"}


def mod_keys(instance: Optional[int] = None) -> Dict[str, Path]:
    return {k: game_dir(instance) / "mods" / v for k, v in MOD_JARS.items()}

RECORDER_BUILD = REPO / "build" / "recorder" / "stsrecorder.jar"
RECORDER_JAR = GAME_DIR / "mods" / "stsrecorder.jar"   # instance 0; see recorder_jar()
RECORDER_SRC = REPO / "oracle" / "recorder" / "src"


def recorder_jar(instance: Optional[int] = None) -> Path:
    return game_dir(instance) / "mods" / "stsrecorder.jar"
RECORDER_SITES = REPO / "oracle" / "recorder" / "unseeded_sites.txt"


class LaunchError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------------
# TARGET.json verification
# ---------------------------------------------------------------------------------------------------------------------

def _main_checkout() -> Path:
    return REPO


def resolve_target_path(p: str) -> Path:
    path = Path(p.replace("{truth}", TRUTH_ROOT.as_posix()))
    if path.is_absolute():
        return path
    for base in (REPO, _main_checkout()):
        if (base / path).exists():
            return base / path
    return REPO / path


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_target() -> dict:
    return json.loads((REPO / "TARGET.json").read_text(encoding="utf-8"))


def instance_target_path(p: str, instance: Optional[int] = None) -> Path:
    """TARGET.json paths under the instance-0 game dir are mapped into the instance's own copy."""
    path = resolve_target_path(p)
    k = _check_instance(instance)
    if k:
        try:
            return game_dir(k) / path.relative_to(GAME_DIR)
        except ValueError:
            pass
    return path


def verify_target(instance: Optional[int] = None) -> Dict[str, dict]:
    """Verify every file in TARGET.json plus the truth-copy mod jars of ``instance``.  Returns {name: {path, sha256,
    bytes}}.  Files inside the game dir (desktop-1.0.jar, ModTheSpire, mods, JRE) are hashed in the instance's own copy.

    Raises LaunchError on any mismatch or on unexpected jars in the truth copy's mods/ folder.
    """
    instance = _check_instance(instance)
    target = load_target()
    out: Dict[str, dict] = {}
    for name, spec in target["files"].items():
        path = instance_target_path(spec["path"], instance)
        if not path.is_file():
            raise LaunchError(f"TARGET.json file '{name}' missing: {path}")
        size = path.stat().st_size
        if size != spec["bytes"]:
            raise LaunchError(f"{name}: size {size} != pinned {spec['bytes']} ({path})")
        digest = sha256_file(path)
        if digest != spec["sha256"]:
            raise LaunchError(f"{name}: sha256 {digest} != pinned {spec['sha256']} ({path})")
        out[name] = {"path": str(path), "sha256": digest, "bytes": size}
    for key, jar in mod_keys(instance).items():
        if not jar.is_file():
            raise LaunchError(f"mod jar missing in truth copy: {jar}")
        digest = sha256_file(jar)
        if digest != target["files"][key]["sha256"]:
            raise LaunchError(f"{jar}: sha256 {digest} != pinned {target['files'][key]['sha256']}")
        out[key + "@truth"] = {"path": str(jar), "sha256": digest, "bytes": jar.stat().st_size}
    install_recorder(instance)
    rjar = recorder_jar(instance)
    digest = sha256_file(rjar)
    out["stsrecorder@truth"] = {"path": str(rjar), "sha256": digest, "bytes": rjar.stat().st_size}
    out["recorder_sites"] = {"path": str(RECORDER_SITES), "sha256": sha256_file(RECORDER_SITES),
                             "bytes": RECORDER_SITES.stat().st_size}
    mods = sorted(p.name for p in (game_dir(instance) / "mods").iterdir())
    if mods != sorted(EXPECTED_MOD_JARS):
        raise LaunchError(f"truth copy mods/ must contain exactly {EXPECTED_MOD_JARS}, found {mods}")
    if not java_exe(instance).is_file():
        raise LaunchError(f"bundled java missing: {java_exe(instance)}")
    return out


def install_recorder(instance: Optional[int] = None) -> None:
    """Copy the freshly built recorder jar into the truth copy's mods/ (refuses when it was never built)."""
    if not RECORDER_BUILD.is_file():
        raise LaunchError(f"recorder jar not built: run python -m oracle.build_recorder ({RECORDER_BUILD})")
    jar = recorder_jar(instance)
    if not jar.is_file() or sha256_file(jar) != sha256_file(RECORDER_BUILD):
        shutil.copy2(RECORDER_BUILD, jar)


def _git_head() -> Optional[str]:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True, timeout=20)
        h = r.stdout.strip()
        return h if r.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", h) else None
    except (OSError, subprocess.SubprocessError):
        return None


def oracle_code_hash() -> Dict[str, Optional[str]]:
    """{oracle_code_sha256, git_head}: sha256 over (relative path, content) of sorted oracle/*.py and
    oracle/recorder/src/**/*.java.  ``git rev-parse HEAD`` is recorded for information only: it is not part of the
    hash, so a docs-only commit does not change it."""
    head = _git_head()
    h = hashlib.sha256()
    files = sorted((REPO / "oracle").glob("*.py")) + sorted(RECORDER_SRC.rglob("*.java"))
    for p in files:
        h.update(p.relative_to(REPO).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return {"oracle_code_sha256": h.hexdigest(), "git_head": head}


def provenance(verified: Dict[str, dict]) -> Dict[str, Optional[str]]:
    """Hashes every trace header carries besides the TARGET hashes: recorder jar, recorder sites, oracle
    code (+ git HEAD)."""
    out = {"recorder_jar_sha256": verified["stsrecorder@truth"]["sha256"],
           "recorder_sites_sha256": verified["recorder_sites"]["sha256"]}
    out.update(oracle_code_hash())
    return out


def target_hashes(verified: Dict[str, dict]) -> Dict[str, str]:
    return {k: v["sha256"] for k, v in sorted(verified.items())}


def mod_infos(instance: Optional[int] = None) -> Dict[str, dict]:
    """{modid: {version, name, jar}} read from the pinned jars' ModTheSpire.json."""
    infos = {}
    for jar in list(mod_keys(instance).values()) + [recorder_jar(instance)]:
        with zipfile.ZipFile(jar) as z:
            j = json.loads(z.read("ModTheSpire.json").decode("utf-8"))
        infos[j["modid"]] = {"version": j["version"], "name": j["name"], "jar": str(jar)}
    return infos


# ---------------------------------------------------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------------------------------------------------

def profile_dir(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not name.strip("."):
        raise LaunchError(f"bad profile name {name!r}")
    if (PROFILES_DIR / name).resolve().parent != PROFILES_DIR.resolve():
        raise LaunchError(f"profile {name!r} resolves outside {PROFILES_DIR}")
    return PROFILES_DIR / name


def profile_hash(name: str) -> str:
    """sha256 over sorted (relative path, content) of the snapshot; identifies the starting profile exactly."""
    root = profile_dir(name)
    if not root.is_dir():
        raise LaunchError(f"profile snapshot missing: {root}")
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def _safe_remove(path: Path, instance: Optional[int] = None) -> None:
    rp = path.resolve()
    if game_dir(instance).resolve() not in rp.parents:
        raise LaunchError(f"refusing to delete outside the truth game dir: {rp}")
    if rp.is_dir():
        shutil.rmtree(rp)
    elif rp.exists():
        rp.unlink()


def restore_profile(name: str, instance: Optional[int] = None) -> str:
    """Make the game cwd's persisted state identical to the snapshot.  Returns the profile hash."""
    gd = game_dir(instance)
    src = profile_dir(name)
    phash = profile_hash(name)
    for d in PROFILE_DIRS:
        _safe_remove(gd / d, instance)
        (gd / d).mkdir()
        if (src / d).is_dir():
            shutil.copytree(src / d, gd / d, dirs_exist_ok=True)
    for f in PROFILE_FILES:
        _safe_remove(gd / f, instance)
        if (src / f).is_file():
            shutil.copy2(src / f, gd / f)
    for d in RUN_DEBRIS:
        _safe_remove(gd / d, instance)
    return phash


def snapshot_profile_from_game(name: str, overwrite: bool = False, instance: Optional[int] = None) -> Path:
    """Save the game cwd's current persisted state as a new pinned snapshot (used when building profiles)."""
    dst = profile_dir(name)
    if dst.exists():
        if not overwrite:
            raise LaunchError(f"profile {dst} exists")
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    gd = game_dir(instance)
    for d in PROFILE_DIRS:
        if (gd / d).is_dir():
            shutil.copytree(gd / d, dst / d)
    for f in PROFILE_FILES:
        if (gd / f).is_file():
            shutil.copy2(gd / f, dst / f)
    return dst


# ---------------------------------------------------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------------------------------------------------

# JVM option / classpath injection that would change what the child JVM loads or how it behaves.
_STRIPPED_ENV = ("JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS", "JDK_JAVA_OPTIONS", "CLASSPATH")


def child_env(instance: Optional[int] = None) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() not in _STRIPPED_ENV}
    ad = appdata_dir(instance)
    local = ad / "local"
    roaming = ad / "roaming"
    tmp = ad / "temp"
    home = ad / "home"
    for d in (local, roaming, tmp, home):
        d.mkdir(parents=True, exist_ok=True)
    env.update(LOCALAPPDATA=str(local), APPDATA=str(roaming), TEMP=str(tmp), TMP=str(tmp),
               USERPROFILE=str(home), HOME=str(home), STS_RECORDER_SITES=str(RECORDER_SITES))
    return env


TRUTH_FPS = 240


def write_display_config(instance: Optional[int] = None) -> Path:
    path = game_dir(instance) / "info.displayconfig"
    path.write_text(f"1280\n720\n{TRUTH_FPS}\nfalse\nfalse\nfalse\n", encoding="ascii")
    return path


def write_communication_mod_config(relay_args: List[str], init_timeout_s: int = 120,
                                   instance: Optional[int] = None) -> Path:
    """Fresh ModTheSpire config dir with our CommunicationMod config.  Returns the config.properties path."""
    mts_dir = appdata_dir(instance) / "local" / "ModTheSpire"
    if mts_dir.exists():
        shutil.rmtree(mts_dir)
    cfg = mts_dir / "CommunicationMod" / "config.properties"
    cfg.parent.mkdir(parents=True)
    basemod_cfg = mts_dir / "BaseMod" / "basemod-config.properties"
    basemod_cfg.parent.mkdir(parents=True)
    basemod_cfg.write_text("basemod-fixes=false\nconsole-enabled=false\n", encoding="ascii")
    write_display_config(instance)
    cmd = " ".join([PYTHON.as_posix(), "-I", "-u", (REPO / "oracle" / "relay.py").as_posix()] + relay_args)
    if "  " in cmd or any(" " in a for a in [PYTHON.as_posix(), (REPO / "oracle" / "relay.py").as_posix()] + relay_args):
        raise LaunchError(f"CommunicationMod command cannot contain spaces in arguments: {cmd}")
    cfg.write_text(
        "command=" + cmd.encode("ascii", "backslashreplace").decode("ascii") + "\n"
        "runAtGameStart=true\n"
        f"maxInitializationTimeout={init_timeout_s}\n"
        "verbose=false\n",  # false = do not log every message into the game log
        encoding="ascii")
    return cfg


@dataclass
class GameProcess:
    popen: subprocess.Popen
    log_path: Path
    mods_loaded: Dict[str, str] = field(default_factory=dict)  # modid -> version, as logged by ModTheSpire
    workshop_items: Optional[int] = None
    log_file: Optional[object] = None

    @property
    def pid(self) -> int:
        return self.popen.pid

    def close_log(self) -> None:
        f, self.log_file = self.log_file, None
        if f is not None:
            try:
                f.close()
            except OSError:
                pass

    def alive(self) -> bool:
        if self.popen.poll() is None:
            return True
        self.close_log()
        return False

    def stop(self, grace_s: float = 20.0) -> int:
        """Close the game window politely, then force-kill the process tree.  Only touches the PID we started."""
        if self.alive():
            subprocess.run(["taskkill", "/PID", str(self.pid)], capture_output=True)  # WM_CLOSE to its windows
            deadline = time.time() + grace_s
            while self.alive() and time.time() < deadline:
                time.sleep(0.25)
        if self.alive():
            subprocess.run(["taskkill", "/PID", str(self.pid), "/T", "/F"], capture_output=True)
            try:
                self.popen.wait(10)
            except subprocess.TimeoutExpired:
                pass
        rc = self.popen.poll()
        if rc is not None:
            self.close_log()
        return -1 if rc is None else rc


_MOD_LINE = re.compile(r"^ - (\S+?)(?: \((\S+)\))?\s*$")


def parse_mod_list(log_text: str) -> Optional[Dict[str, Optional[str]]]:
    """Parse ModTheSpire's 'Mod list:' block; None if not printed yet or not terminated yet."""
    m = re.search(r"^Mod list:\r?\n((?: - .*\r?\n)+)\r?\n", log_text, re.M)
    if not m:
        return None
    mods: Dict[str, Optional[str]] = {}
    for line in m.group(1).splitlines():
        mm = _MOD_LINE.match(line)
        if not mm:
            raise LaunchError(f"unparseable mod list line: {line!r}")
        mods[mm.group(1)] = mm.group(2)
    return mods


def verify_loaded_mods(log_text: str, instance: Optional[int] = None) -> Dict[str, str]:
    mods = parse_mod_list(log_text)
    if mods is None:
        raise LaunchError("ModTheSpire mod list not found in log")
    expected = {k: v["version"] for k, v in mod_infos(instance).items()}
    if sorted(mods) != sorted(expected):
        raise LaunchError(f"loaded mods {sorted(mods)} != pinned {sorted(expected)}")
    for mid, ver in mods.items():
        if ver != expected[mid]:
            raise LaunchError(f"mod {mid}: loaded version {ver} != pinned {expected[mid]} "
                              "(a Workshop copy may have replaced the truth-copy jar)")
    return {k: str(v) for k, v in mods.items()}


def launch_game(profile: str, relay_args: List[str], log_path: Path, verified: Optional[Dict[str, dict]] = None,
                mods_timeout_s: float = 180.0, instance: Optional[int] = None) -> GameProcess:
    """Verify, restore profile, write config, start the game, and confirm the loaded mods.  Returns once the mod list
    has been checked (the game is then still starting; CommunicationMod will contact the relay when it is ready)."""
    instance = _check_instance(instance)
    gd = game_dir(instance)
    if not gd.is_dir():
        raise LaunchError(f"truth copy for instance {instance} missing: {gd} (python -m oracle.launch clone)")
    if verified is None:
        verified = verify_target(instance)
    if not log_path.parent.exists():
        log_path.parent.mkdir(parents=True)
    restore_profile(profile, instance)
    write_communication_mod_config(relay_args, instance=instance)
    ids = ",".join(mod_infos(instance).keys())  # basemod first is irrelevant: ModTheSpire orders by dependencies
    argv = [str(java_exe(instance)), "-Xmx1G", "-Dsun.java2d.dpiaware=true", "-jar", "ModTheSpire.jar",
            "--skip-launcher", "--skip-intro", "--mods", ids]
    logf = open(log_path, "wb")
    try:
        popen = subprocess.Popen(argv, cwd=str(gd), env=child_env(instance), stdin=subprocess.DEVNULL, stdout=logf,
                                 stderr=subprocess.STDOUT)
    except BaseException:
        logf.close()
        raise
    gp = GameProcess(popen=popen, log_path=log_path, log_file=logf)
    try:
        deadline = time.time() + mods_timeout_s
        while True:
            if not gp.alive():
                raise LaunchError(f"game process exited early (rc={popen.returncode}); see {log_path}")
            text = log_path.read_text(encoding="utf-8", errors="replace")
            if parse_mod_list(text) is not None:
                gp.mods_loaded = verify_loaded_mods(text, instance)
                m = re.search(r"^Got (\d+) workshop items", text, re.M)
                gp.workshop_items = int(m.group(1)) if m else None
                return gp
            if time.time() > deadline:
                raise LaunchError(f"timed out waiting for ModTheSpire mod list; see {log_path}")
            time.sleep(0.5)
    except BaseException:
        gp.stop(grace_s=2.0)
        gp.close_log()
        raise


def clone_instances(n: int) -> List[Path]:
    """Create the missing truth copies game-1 .. game-(n-1) (instance 0 is the original) as plain copies of the
    instance-0 game folder, then verify each.  Existing copies are left alone (never overwritten)."""
    if n < 1:
        raise LaunchError("--instances must be >= 1")
    if n > MAX_GAMES:
        raise LaunchError(f"--instances {n} refused: at most {MAX_GAMES} games")
    made = []
    for k in range(1, n):
        dst = game_dir(k)
        if not dst.exists():
            tmp = dst.with_name(dst.name + ".partial")
            if tmp.exists():
                raise LaunchError(f"leftover partial copy {tmp}: remove it by hand and retry")
            print(f"copying {GAME_DIR} -> {dst} ...", flush=True)
            shutil.copytree(GAME_DIR, tmp)
            tmp.rename(dst)
            made.append(dst)
        else:
            print(f"{dst} exists, kept", flush=True)
        verify_target(k)
        print(f"instance {k}: verified", flush=True)
    return made


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="oracle.launch")
    sub = ap.add_subparsers(dest="mode")
    sub.add_parser("verify")
    c = sub.add_parser("clone", help="create missing parallel truth copies game-1 .. game-(N-1)")
    c.add_argument("--instances", type=int, required=True, help="total number of instances including instance 0")
    a = ap.parse_args(argv)
    try:
        if a.mode == "clone":
            clone_instances(a.instances)
            return 0
        print(json.dumps(target_hashes(verify_target()), indent=1))
        return 0
    except LaunchError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
