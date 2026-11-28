"""Build bundled sources for the active Python and register the Python packages."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "core"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmake", default=shutil.which("cmake"))
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--direct-msvc", action="store_true",
                        help="Windows fallback, run inside an x64 VS Developer Command Prompt")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.direct_msvc:
        if platform.system() != "Windows":
            parser.error("--direct-msvc requires Windows")
        subprocess.run([sys.executable, str(ROOT / "scripts/build_msvc.py")], check=True)
    else:
        if not args.cmake:
            parser.error("Install CMake or pass --cmake /path/to/cmake")
        output = (BUILD / "Release").as_posix()
        generator = ["-G", "Visual Studio 17 2022", "-A", "x64"] if platform.system() == "Windows" else []
        subprocess.run([args.cmake, "-S", str(ROOT / "sim"), "-B", str(BUILD), *generator,
                        "-DCMAKE_BUILD_TYPE=Release", "-DSTS_PYTHON=ON",
                        f"-DPYTHON_EXECUTABLE={sys.executable}",
                        f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={output}",
                        f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={output}"], check=True)
        subprocess.run([args.cmake, "--build", str(BUILD), "--config", "Release",
                        "--parallel", str(args.jobs)], check=True)
    pth = Path(sysconfig.get_paths()["purelib"]) / "slaythespire_env.pth"
    paths = json.dumps([str(ROOT / "bindings"), str(ROOT)], ensure_ascii=True)
    pth.write_text(f"import sys; sys.path[:0] = {paths}\n", encoding="ascii")
    print(f"Built for {sys.executable}. Registered {pth}")
    print("Next: python scripts/verify.py")


if __name__ == "__main__":
    main()
