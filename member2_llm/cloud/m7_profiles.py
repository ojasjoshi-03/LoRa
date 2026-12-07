"""Exact public configurations and pinned source inputs for the M7 cloud run."""

from pathlib import Path

from experiments.m7_config import DPO_DATA_SHA256, SFT_FILE_SHA256, profile
from experiments.replay_m6c2 import MEMBER1_REPOSITORY, MEMBER1_REVISION, MEMBER1_TELEMETRY_SHA256
from experiments.m7_config import PINNED_FILES
from federated.member3_source import REVISION as MEMBER3_REVISION, SOURCE_HASHES


PROFILES = {"sft-fp32": ("sft", "fp32"), "dpo-fp32": ("dpo", "fp32"), "dpo-adaptive": ("dpo", "adaptive_bundle")}
DISABLED_PROFILE = "trusted-sft-noise"
ALPACA_FILE = "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"
ALPACA_SHA256 = "06391b656a06fd3fb9d213160ef2398796c3b7f3dc75ef1e3ced30d461517073"
GIB = 2**30
MODEL_BYTES = 4 * 1_100_048_384
HOST_WORKSPACE = 5 * GIB // 2
VRAM_WORKSPACE = 9 * GIB // 4
DISK = 5 * GIB
VRAM = MODEL_BYTES + VRAM_WORKSPACE + GIB
HOST_MIN = MODEL_BYTES + HOST_WORKSPACE + 2 * GIB
MODEL_DIR = Path("outputs/cloud_assets/tinyllama")
ALPACA_PATH = Path("outputs/cloud_assets/alpaca") / ALPACA_FILE
SOURCE_STORE = Path("outputs/cloud_assets/sources")
ADAPTER_PATH = Path("outputs/adapters/m2_sft_adapter")
PREFERENCE_PATH = Path("data/preferences/m6b2_hh_rlhf_subset.json")
ASSET_HASHES = {ADAPTER_PATH / "adapter_model.safetensors": SFT_FILE_SHA256, PREFERENCE_PATH: DPO_DATA_SHA256}
SOURCES = {
    "member1": {
        "repository": MEMBER1_REPOSITORY + ".git", "revision": MEMBER1_REVISION,
        "files": {**PINNED_FILES, "experiments/telemetry.py": MEMBER1_TELEMETRY_SHA256},
    },
    "member3": {
        "repository": "https://github.com/techlead2028/privacy-preservation-model.git", "revision": MEMBER3_REVISION,
        "files": {f"privacy/{name}.py": value for name, value in SOURCE_HASHES.items()},
    },
}


def cloud_profile(name, *, run_id, output_dir):
    if name not in PROFILES:
        raise ValueError("Unknown or disabled Colab profile.")
    method, transport = PROFILES[name]
    config = profile(method, run_id=run_id, output_dir=output_dir, transport=transport)
    sft = profile("sft", run_id=run_id, output_dir=output_dir)
    for key in ("model", "model_revision", "initial_adapter"):
        config[key] = sft[key]
    config.update(rounds=1, device="cuda:0", resources={
        "min_free_ram_bytes": HOST_MIN, "min_free_disk_bytes": DISK, "max_memory_load_pct": 85,
    })
    if method == "dpo":
        config["reference_sha256"] = SFT_FILE_SHA256
    return config
