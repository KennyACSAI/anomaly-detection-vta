import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "3rdparty" / "onnxruntime"
BUILD = ROOT / "build" / "onnxruntime"
CONFIGS = ["Debug", "Release", "RelWithDebInfo", "MinSizeRel"]


def run(command, cwd=None):
    command = [str(part) for part in command]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def find_tool(name):
    found = shutil.which(name, path=sysconfig.get_path("scripts")) or shutil.which(name)
    if found is None:
        sys.exit(f"{name} not found, run pip install -r requirements-build.txt")
    return found


def find_wheel(build_dir, config):
    wheels = sorted((build_dir / config).glob("**/dist/onnxruntime-*.whl"), key=lambda path: path.stat().st_mtime)
    if not wheels:
        sys.exit(f"no onnxruntime wheel found under {build_dir / config}")
    return wheels[-1]


def build(build_dir, config, parallel):
    run(
        [
            sys.executable,
            SOURCE / "tools" / "ci_build" / "build.py",
            "--build_dir",
            build_dir,
            "--config",
            config,
            "--parallel",
            parallel,
            "--build_wheel",
            "--skip_tests",
            "--skip_submodule_sync",
            "--compile_no_warning_as_error",
            "--cmake_path",
            find_tool("cmake"),
            "--ctest_path",
            find_tool("ctest"),
            "--cmake_extra_defines",
            "onnxruntime_BUILD_UNIT_TESTS=OFF",
        ],
        cwd=SOURCE,
    )


def install(wheel):
    run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", wheel])
    run([sys.executable, "-m", "pip", "install", wheel])
    run([sys.executable, "-c", "import onnxruntime; print(onnxruntime.__version__, onnxruntime.__file__)"])


def main():
    parser = argparse.ArgumentParser(description="build onnxruntime from 3rdparty and install its wheel")
    parser.add_argument("--config", default="Release", choices=CONFIGS)
    parser.add_argument("--parallel", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--build-dir", type=Path, default=BUILD)
    parser.add_argument("--install-only", action="store_true")
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        sys.exit("run this with the python of a virtual environment")
    if not (SOURCE / "tools" / "ci_build" / "build.py").exists():
        sys.exit("onnxruntime source missing, run git submodule update --init 3rdparty/onnxruntime")
    build_dir = args.build_dir.resolve()
    if not args.install_only:
        build(build_dir, args.config, args.parallel)
    install(find_wheel(build_dir, args.config))


if __name__ == "__main__":
    main()
