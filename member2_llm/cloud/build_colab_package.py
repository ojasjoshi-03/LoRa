"""Create the private Colab ZIP from an exact allowlist."""

import argparse
import hashlib
import stat
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs/cloud/M6B4_TinyLlama_DPO_Colab_v2.zip"
INPUTS = (
    "EDI_TinyLlama_DPO_Training.ipynb",
    "cloud/README.md",
    "cloud/colab_runner.py",
    "cloud/requirements-colab.txt",
    "configs/tinyllama.yaml",
    "data/preference_dataset.py",
    "data/preferences/m6b2_hh_rlhf_subset.json",
    "experiments/capture_m6b4_metrics.py",
    "federated/adapter_schema.py",
    "outputs/adapters/m2_sft_adapter/adapter_config.json",
    "outputs/adapters/m2_sft_adapter/adapter_model.safetensors",
    "training/dpo_objective.py",
    "training/local_dpo.py",
)
# The repository versions import SFT datasets and Flower eagerly.
PACKAGE_INITS = {
    "data/__init__.py": b'"""Preference data for the isolated cloud package."""\n',
    "federated/__init__.py": b'"""Adapter schema for the isolated cloud package."""\n',
}


def build(output: Path, *, inputs=INPUTS, package_inits=PACKAGE_INITS) -> None:
    payload = {**package_inits}
    for name in inputs:
        path = ROOT / name
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Required package file is missing or resolves elsewhere: {name}")
        if path.stat().st_size > 8 * 1024 ** 2:
            raise ValueError(f"Package input exceeds the expected size: {name}")
        payload[name] = path.read_bytes()
    if sum(map(len, payload.values())) > 16 * 1024 ** 2:
        raise ValueError("Cloud package inputs exceed the upload budget.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x") as bundle:
        for name, contents in sorted(payload.items()):
            entry = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            bundle.writestr(entry, contents, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.output)
    print(f"{args.output.resolve()} ({args.output.stat().st_size} bytes)")
    print(f"SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
