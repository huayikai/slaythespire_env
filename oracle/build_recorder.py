"""Build the recorder mod with the pinned ECJ on the game's bundled Java 8: build/recorder/stsrecorder.jar

    python -m oracle.build_recorder
"""
from __future__ import annotations

import os
import shutil
import subprocess
import zipfile

from . import launch

OUT = launch.REPO / "build" / "recorder"
ECJ = launch.REPO / "vendor" / "dl" / "ecj-3.26.0.jar"


def build() -> str:
    g = launch.GAME_DIR
    classes = OUT / "classes"
    if classes.exists():
        shutil.rmtree(classes)
    classes.mkdir(parents=True)
    cp = ";".join(str(p) for p in (g / "desktop-1.0.jar", g / "ModTheSpire.jar", g / "mods" / "BaseMod.jar",
                                   g / "mods" / "CommunicationMod.jar"))
    sources = sorted(str(p) for p in launch.RECORDER_SRC.rglob("*.java"))
    subprocess.run([str(launch.JAVA), "-jar", str(ECJ), "-8", "-nowarn", "-encoding", "UTF-8", "-cp", cp,
                    "-d", str(classes), *sources], check=True)
    shutil.copy2(launch.REPO / "oracle" / "recorder" / "ModTheSpire.json", classes)
    # The JRE has no jar tool; zip with fixed timestamps so the jar hash depends only on the sources.
    with zipfile.ZipFile(launch.RECORDER_BUILD, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in sorted(os.walk(classes)):
            for f in sorted(files):
                full = os.path.join(root, f)
                info = zipfile.ZipInfo(os.path.relpath(full, classes).replace(os.sep, "/"),
                                       date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                with open(full, "rb") as src:
                    z.writestr(info, src.read())
    return launch.sha256_file(launch.RECORDER_BUILD)


if __name__ == "__main__":
    print(launch.RECORDER_BUILD, build())
