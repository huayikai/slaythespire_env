"""Direct MSVC build from an x64 Developer Command Prompt."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import sysconfig

repo = Path(__file__).resolve().parents[1]
root = repo / "sim"
out = repo / "build" / "core" / "Release"
out.mkdir(parents=True, exist_ok=True)
flags = ["cl.exe", "/nologo", "/O2", "/MD", "/std:c++17", "/EHsc", "/bigobj",
         "/Zc:__cplusplus", "/DNOMINMAX", "/D_CRT_SECURE_NO_WARNINGS",
         f"/I{root / 'include'}", f"/I{root / 'json/single_include'}"]


def run(command):
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)


def compile_core(source):
    obj = out / ("_".join(source.relative_to(root).parts) + ".obj")
    run(flags + ["/c", str(source), f"/Fo{obj}"])
    print(source.name, flush=True)
    return obj


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        objects = list(pool.map(compile_core, sorted((root / "src").rglob("*.cpp"))))
    library = out / "sts_core.lib"
    run(["lib.exe", "/nologo", f"/OUT:{library}"] + list(map(str, objects)))
    for app in ("env_check", "replay", "bench"):
        run(flags + [str(root / f"apps/{app}.cpp"), str(library),
                     f"/Fo{out / (app + '.obj')}", f"/Fe{out / ('sts_' + app + '.exe')}"])
    run(flags + ["/LD", "/openmp", f"/I{root / 'pybind11/include'}", f"/I{sysconfig.get_path('include')}",
                 str(root / "bindings/sts_env.cpp"), str(library),
                 str(Path(sys.base_prefix) / f"libs/python{sys.version_info.major}{sys.version_info.minor}.lib"),
                 f"/Fo{out / 'sts_env.obj'}", f"/Fe{out / 'sts_env.pyd'}"])
    print(f"Built {out}", flush=True)
