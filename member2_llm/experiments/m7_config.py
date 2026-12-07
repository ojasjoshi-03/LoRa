"""Bounded execution profiles and pinned Member 1 configuration helpers."""

import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Union

from experiments.replay_m6c2 import MEMBER1_REVISION


GIB = 2**30
ROSTER = ("client_0", "client_1")
SFT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DPO_MODEL = "sshleifer/tiny-gpt2"
SFT_FILE_SHA256 = "ba77b41e54efa962878d61c17bf0a50cad5ae4ec3b94f895b567d3d1bf05eb6d"
DPO_INITIAL_SHA256 = "ae4e900ac08c6b04db0b6f6e041432c9ba528a25d1730fff8648201be852521d"
DPO_REFERENCE_SHA256 = "4d92db9e7dfee0db1a0fdb1b193294b88fb893558435ffb04102e9d071a2932b"
DPO_DATA_SHA256 = "f0d4d2e8289ecbff6a5c2d9b4520cf296cba435689322dc24b3aed8e418d5872"
PINNED_FILES = {
    "experiments/config.py": "d23d3f18bdcf8b61ba91a6ba2310e0d74063a7c882ccb527c2a12311116ba3d7",
    "experiments/runner.py": "6cf3b3148166e298306df5d3132bcd36e464dde4063cb2ed2d3b692a651f02e3",
}


def load_member1_management(repo: Path):
    def read(name):
        result = subprocess.run(
            ["git", "-C", str(repo), "show", f"{MEMBER1_REVISION}:{name}"],
            capture_output=True, check=False,
        )
        if result.returncode or hashlib.sha256(result.stdout).hexdigest() != PINNED_FILES[name]:
            raise ValueError(f"Required Member 1 Git blob is unavailable: {name} at {MEMBER1_REVISION}.")
        return result.stdout

    config = ModuleType("_m7_member1_config")
    exec(compile(read("experiments/config.py"), "Member1:experiments/config.py", "exec"), config.__dict__)
    runner = ast.parse(read("experiments/runner.py"))
    prepare, = [
        node for node in runner.body
        if isinstance(node, ast.FunctionDef) and node.name == "prepare_experiment_dir"
    ]
    # Reuse the exact pinned function without importing Member 1's launcher or generic packages.
    namespace = {"Path": Path, "Union": Union}
    exec(compile(ast.Module(body=[prepare], type_ignores=[]), "Member1:prepare_experiment_dir", "exec"), namespace)
    return config.ExperimentConfig, namespace["prepare_experiment_dir"]


def profile(method, *, run_id, output_dir, transport="fp32"):
    if method not in ("sft", "dpo"):
        raise ValueError("Training method must be sft or dpo.")
    dpo = method == "dpo"
    assigned = dict(zip(ROSTER, (8, 12) if dpo else (5, 5)))
    return {
        "run_id": run_id, "output_dir": str(output_dir), "training_method": method,
        "model": DPO_MODEL if dpo else SFT_MODEL,
        "model_revision": "5f91d94bd9cd7190a9f3216ff93cd1dd95f2c7be" if dpo else "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
        "initial_adapter": {
            "kind": "ordered_tensor_sha256" if dpo else "safetensors_sha256",
            "sha256": DPO_INITIAL_SHA256 if dpo else SFT_FILE_SHA256,
        },
        "dataset": "Anthropic/hh-rlhf" if dpo else "tatsu-lab/alpaca",
        "dataset_revision": "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa" if dpo else "dce01c9b08f87459cf36a430d809084718273017",
        "partition": "m6c1-official-train-40-60-test-5" if dpo else "alpaca-train-0-9-holdout-100-103",
        "schema_version": 1, "num_clients": 2, "expected_roster": list(ROSTER),
        "rounds": 2 if dpo else 1, "assigned_examples": assigned,
        "aggregation_weights": dict(assigned), "optimizer_steps_per_client_round": 1,
        "examples_per_local_step": 1, "learning_rate": 0.001 if dpo else 0.0002, "seed": 42,
        "beta": 0.1 if dpo else None, "reference_sha256": DPO_REFERENCE_SHA256 if dpo else None,
        "max_sequence_length": 128, "transport": transport, "device": "cpu",
        "resources": {
            "min_free_ram_bytes": 2 * GIB if dpo else 8_695_160_832,
            "min_free_disk_bytes": GIB, "max_memory_load_pct": 85,
        },
        "dp_enabled": False, "masking_enabled": False,
    }


def validate_config(config, member1_config, *, cloud_profile_name=None):
    if not isinstance(config, dict) or not isinstance(config.get("output_dir"), str):
        raise ValueError("A JSON-object config with an explicit output directory is required.")
    if config.get("transport") not in ("fp32", "adaptive_bundle"):
        raise ValueError("Unsupported payload type.")
    if not isinstance(config.get("run_id"), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", config["run_id"]):
        raise ValueError("Invalid run identity.")
    if cloud_profile_name is None:
        expected = profile(config.get("training_method"), run_id=config.get("run_id"),
                           output_dir=config["output_dir"], transport=config["transport"])
    else:
        from cloud.m7_profiles import cloud_profile

        expected = cloud_profile(cloud_profile_name, run_id=config["run_id"], output_dir=config["output_dir"])
    if set(config) != set(expected):
        raise ValueError("The execution config fields must match a supported profile.")
    for field in expected.keys() - {"resources", "run_id", "output_dir"}:
        if json.dumps(config[field], sort_keys=True) != json.dumps(expected[field], sort_keys=True):
            raise ValueError(f"Unsupported {field} for the bounded profile.")
    limits = config["resources"]
    floor = expected["resources"]
    if (
        not isinstance(limits, dict) or set(limits) != set(floor)
        or any(type(value) is not int or value <= 0 for value in limits.values())
        or limits["min_free_ram_bytes"] < floor["min_free_ram_bytes"]
        or limits["min_free_disk_bytes"] < floor["min_free_disk_bytes"]
        or limits["max_memory_load_pct"] > floor["max_memory_load_pct"]
    ):
        raise ValueError("Resource limits may tighten the profile's safety gates.")
    member1_config(
        experiment_id=config["run_id"], output_dir=config["output_dir"],
        num_clients=config["num_clients"], num_rounds=config["rounds"], seed=config["seed"],
        client_dataset_sizes=tuple(config["assigned_examples"][cid] for cid in ROSTER),
        learning_rate=config["learning_rate"],
    )
    # Use a JSON snapshot so callers cannot mutate nested config while the backend runs.
    return json.loads(json.dumps(config, allow_nan=False))
