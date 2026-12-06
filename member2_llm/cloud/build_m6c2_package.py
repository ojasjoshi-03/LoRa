"""Build the private, reproducible M6-C2 Colab archive from a fixed allowlist."""

import argparse
import hashlib
from pathlib import Path

from cloud.build_colab_package import PACKAGE_INITS, ROOT, build


DEFAULT_OUTPUT = ROOT / "outputs/cloud/M6C2_TinyLlama_Federated_DPO_Colab.zip"
INPUTS = (
    "EDI_TinyLlama_Federated_DPO.ipynb",
    "cloud/colab_runner.py", "cloud/federated_colab_runner.py",
    "cloud/requirements-colab.txt", "cloud/requirements-m6c2.txt",
    "configs/tinyllama.yaml",
    "compression/adaptive_policy.py", "compression/pruning.py", "compression/quantization.py",
    "compression/serializer.py",
    "data/preference_dataset.py", "data/preferences/m6b2_hh_rlhf_subset.json",
    "experiments/capture_m6b4_metrics.py",
    "federated/adapter_schema.py", "federated/client.py", "federated/dpo_data.py",
    "federated/dpo_simulation.py", "federated/parameter_utils.py",
    "federated/privacy_processing.py", "federated/strategy.py",
    "outputs/adapters/m2_sft_adapter/adapter_config.json",
    "outputs/adapters/m2_sft_adapter/adapter_model.safetensors",
    "results/M6C2_TINYLLAMA_FEDERATED_DPO_PREPARATION.md",
    "training/dpo_objective.py", "training/local_dpo.py",
)
ISOLATED_INITS = {
    **PACKAGE_INITS, "compression/__init__.py": b'"""Adaptive codec for the isolated cloud package."""\n',
}


def build_package(output: Path) -> None:
    build(output, inputs=INPUTS, package_inits=ISOLATED_INITS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build_package(args.output)
    print(f"{args.output.resolve()} ({args.output.stat().st_size} bytes)")
    print(f"SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
