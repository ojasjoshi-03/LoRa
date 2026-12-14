"""Fetch and verify the exact upstream sources needed by the local workbenches."""

import os
import subprocess
import sys

from .execution_profiles import MEMBER1, load_member1_management, load_member1_telemetry
from .mechanisms import open_module
from experiments.replay_m6c2 import MEMBER1_REPOSITORY, MEMBER1_REVISION


def prepare(repo, url, revision, verify):
    depth = []
    if (repo / ".git").exists():
        try:
            verify(repo)
        except ValueError:
            pass
        else:
            print(f"Verified {repo.name} at {revision}.")
            return
    else:
        if repo.exists() and any(repo.iterdir()):
            raise ValueError(f"{repo} already contains files and is not a Git checkout.")
        subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
        depth = ["--depth=1"]

    subprocess.run(
        ["git", "-C", str(repo), "fetch", "--no-tags", *depth, url,
         f"{revision}:refs/fedalign/pinned"],
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        check=True,
        timeout=120,
    )
    verify(repo)
    print(f"Verified {repo.name} at {revision}.")


def verify_member1(repo):
    load_member1_management(repo)
    load_member1_telemetry(repo)


def main():
    privacy = open_module("member3_source")
    try:
        prepare(MEMBER1, MEMBER1_REPOSITORY + ".git", MEMBER1_REVISION, verify_member1)
        prepare(privacy.DEFAULT_REPO, privacy.REPOSITORY, privacy.REVISION, privacy.load_member3_source)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Could not prepare the pinned FedAlign sources. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
