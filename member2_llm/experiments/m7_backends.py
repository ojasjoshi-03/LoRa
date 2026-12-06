"""Lazy adapters to the verified SFT and DPO execution entry points."""

import hashlib
import os
import shutil
from importlib.metadata import version
from pathlib import Path

from experiments.m7_config import DPO_DATA_SHA256
from experiments.replay_m6c2 import ROOT


RUNTIME_PINS = {
    "torch": "2.13.0", "flwr": "1.37.0", "transformers": "5.15.0",
    "peft": "0.20.0", "accelerate": "1.14.0", "datasets": "5.0.1",
    "safetensors": "0.8.0", "huggingface-hub": "1.27.0",
}


def preflight_runtime(config, run_dir):
    from sys import platform

    if platform == "win32":
        from experiments.capture_m6b4_metrics import system_resources

        observed = system_resources()
    elif platform.startswith("linux"):
        from cloud.colab_runner import linux_resources

        observed = linux_resources(run_dir)
    else:
        raise RuntimeError("The bounded execution profiles support Windows and Linux only.")
    limits = config["resources"]
    if (
        observed["available_ram_bytes"] < limits["min_free_ram_bytes"]
        or observed["memory_load_pct"] >= limits["max_memory_load_pct"]
        or shutil.disk_usage(run_dir).free < limits["min_free_disk_bytes"]
    ):
        raise RuntimeError("The configured host resource gate did not pass.")
    for package, expected in RUNTIME_PINS.items():
        if version(package).split("+", 1)[0] != expected:
            raise RuntimeError(f"The bounded runtime requires {package}=={expected}.")
    return observed


def configure_offline_runtime(config):
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])


def _require_hash(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("The pinned local artifact failed its identity check.")


def execute_sft(config, on_event, *, experimental_noise=None):
    adapter = ROOT / "outputs/adapters/m2_sft_adapter"
    _require_hash(adapter / "adapter_model.safetensors", config["initial_adapter"]["sha256"])
    configure_offline_runtime(config)
    from federated.simulation import run_federated_simulation

    return run_federated_simulation(
        adapter_path=str(adapter), use_real_sft=True, num_clients=2, num_rounds=config["rounds"],
        client_sample_counts=[config["aggregation_weights"][cid] for cid in config["expected_roster"]],
        seed=config["seed"], learning_rate=config["learning_rate"], model_revision=config["model_revision"],
        dataset_revision=config["dataset_revision"], validation_examples=4, evaluation_batch_size=1,
        use_adaptive_compression=config["transport"] == "adaptive_bundle",
        run_id=config["run_id"], on_event=on_event, require_full_participation=True,
        experimental_noise=experimental_noise,
    )


def execute_dpo(config, on_event):
    _require_hash(ROOT / "data/preferences/m6b2_hh_rlhf_subset.json", DPO_DATA_SHA256)
    configure_offline_runtime(config)
    from experiments.capture_m6c1_metrics import capture

    return capture(
        transports=(config["transport"] == "adaptive_bundle",), on_event=on_event,
        model_revision=config["model_revision"], expected_initial_sha256=config["initial_adapter"]["sha256"],
        expected_reference_sha256=config["reference_sha256"],
    )
