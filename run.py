"""Reproducible CPU quickstart. If needed, install dependencies in a private venv."""
import argparse
import importlib.util
from pathlib import Path
import os
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def call(python, *args):
    subprocess.run([str(python), "-B", "-u", *args], cwd=ROOT, check=True)


def bootstrap():
    if sys.version_info[:2] not in ((3,11), (3,12), (3,13), (3,14)):
        raise SystemExit("For automatic setup use 64-bit Python 3.11-3.14 or install PyTorch manually.")
    if platform.system() == "Windows" and platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("Use the manual PyTorch setup on this Windows architecture.")
    name = f"p{sys.version_info.major}{sys.version_info.minor}-213"
    default = Path.home()/".mse3"/name if os.name=="nt" else ROOT/".venv"
    folder = Path(os.environ.get("MACKEY_VENV", default)).expanduser().resolve()
    exe = folder / ("Scripts/python.exe" if os.name=="nt" else "bin/python")
    if not (folder/"pyvenv.cfg").is_file():
        if folder.exists() and any(folder.iterdir()):
            raise SystemExit("MACKEY_VENV must point to an empty directory or a virtual environment.")
        call(sys.executable, "-m", "venv", str(folder))
    print("Using", exe, flush=True)
    if subprocess.run([str(exe), "-B", "-c", "import torch, numpy"], cwd=ROOT,
                      stderr=subprocess.DEVNULL).returncode:
        options = ["-m", "pip", "install", "--disable-pip-version-check", "--only-binary=:all:"]
        call(exe, *options, "numpy>=1.26", "setuptools>=77.0.3")
        index = [] if sys.platform=="darwin" else ["--index-url","https://download.pytorch.org/whl/cpu"]
        call(exe, *options, "torch==2.13.0", *index)
    return exe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline",action="store_true",help="never access package indexes")
    p.add_argument("--check-only",action="store_true",help="test without training")
    p.add_argument("--steps",type=int,default=160)
    opts = p.parse_args()
    if sys.version_info < (3,10):
        raise SystemExit("Python 3.10+ required. The Windows portable ZIP includes Python.")
    call(sys.executable,"demo.py")
    exe = sys.executable
    if importlib.util.find_spec("torch") is None:
        if opts.offline:
            raise SystemExit("Install PyTorch first or use the portable ZIP. The scalar demo passed.")
        print("Installing CPU PyTorch in a dedicated environment. First run needs internet.",flush=True)
        exe = bootstrap()
    call(exe,"-m","unittest","discover","-s","tests","-v")
    if not opts.check_only:
        call(exe,"-m","examples.train","--steps",str(opts.steps))
        call(exe,"-m","examples.replay")
    print("All requested checks passed.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Stopped at {exc.cmd}. See README.md for manual setup.") from exc
