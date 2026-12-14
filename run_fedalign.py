"""Set up or start FedAlign Research Studio from a clone or extracted ZIP."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DASHBOARD = ROOT / "dashboard"
MEMBER2 = ROOT / "member2_llm"
VENV_PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"


def run(*command, cwd):
    subprocess.run(command, cwd=cwd, check=True)


def create_environment(directory):
    python = directory / VENV_PYTHON
    if not python.is_file():
        run(sys.executable, "-m", "venv", directory, cwd=ROOT)
    return python


def setup(install_ml):
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm or not shutil.which("git"):
        raise RuntimeError("Install Node.js 22 or 24 and Git, then rerun setup.")
    python = create_environment(DASHBOARD / ".venv")
    run(python, "-m", "pip", "install", "-r", "requirements.lock", cwd=DASHBOARD)
    run(python, "-B", "-m", "api.setup_sources", cwd=DASHBOARD)
    run(npm, "ci", cwd=DASHBOARD)
    run(npm, "run", "build", cwd=DASHBOARD)
    if install_ml:
        python = create_environment(MEMBER2 / "venv")
        if sys.platform in {"win32", "linux"}:
            run(python, "-m", "pip", "install", "--index-url",
                "https://download.pytorch.org/whl/cpu", "torch==2.13.0", cwd=MEMBER2)
        run(python, "-m", "pip", "install", "-r", "requirements.txt", cwd=MEMBER2)
    print("Setup complete. Run this script with start to open the studio.")


def start():
    python = DASHBOARD / ".venv" / VENV_PYTHON
    if not python.is_file() or not (DASHBOARD / "dist/index.html").is_file():
        raise RuntimeError("Run this script with setup before starting the studio.")
    run(python, "-B", "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8765",
        cwd=DASHBOARD)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup_parser = commands.add_parser("setup", help="Install dependencies, fetch pinned sources, and build")
    setup_parser.add_argument("--ml", action="store_true", help="Also install the CPU execution environment")
    commands.add_parser("start", help="Serve the UI and API at http://127.0.0.1:8765/")
    args = parser.parse_args()

    try:
        if args.command == "setup":
            if sys.version_info[:2] not in {(3, 11), (3, 12)}:
                raise RuntimeError("Use Python 3.11 or 3.12 to set up FedAlign.")
            setup(args.ml)
        else:
            start()
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f"FedAlign {args.command} failed. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
