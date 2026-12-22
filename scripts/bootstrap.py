"""One-time setup: virtual environment, packages, models, self-test.

Run it with any Python 3.10 or newer (setup.bat / setup.sh do this for you):

    python scripts/bootstrap.py

Safe to run again; finished steps are skipped.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def step(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def run(command: list) -> None:
    done = subprocess.run([str(c) for c in command], cwd=str(ROOT))
    if done.returncode != 0:
        print(f"\nSetup stopped: this step failed:\n  {' '.join(str(c) for c in command)}")
        sys.exit(done.returncode)


def main() -> int:
    if sys.version_info < (3, 10):
        print(f"Python 3.10 or newer is needed; this is {sys.version.split()[0]}.")
        return 1

    step(f"1/4  Virtual environment (Python {sys.version.split()[0]})")
    if VENV_PYTHON.exists():
        print("  .venv already exists")
    else:
        run([sys.executable, "-m", "venv", VENV])

    step("2/4  Installing packages")
    run([VENV_PYTHON, "-m", "pip", "install", "--upgrade", "pip", "--quiet"])
    run([VENV_PYTHON, "-m", "pip", "install", "-r", ROOT / "requirements.txt"])

    step("3/4  Downloading models (about 235 MB the first time)")
    run([VENV_PYTHON, ROOT / "scripts" / "download_models.py"] + sys.argv[1:])

    step("4/4  Self-test")
    run([VENV_PYTHON, ROOT / "scripts" / "selftest.py"])

    start = "run.bat" if os.name == "nt" else "sh run.sh"
    print(f"\nSetup complete. Start the lock with:  {start}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
