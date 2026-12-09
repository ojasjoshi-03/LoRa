"""Assemble the M7 Colab ZIP with the existing exact-allowlist writer."""

import argparse
import hashlib
import json
from pathlib import Path

from cloud.build_colab_package import PACKAGE_INITS, ROOT, build
from cloud.m7_archive import MANIFEST, MAX_FILE, checked_members
from cloud.m7_colab_runner import verify_source
from cloud.m7_profiles import ASSET_HASHES, DISABLED_PROFILE, PROFILES, SOURCES


DEFAULT_OUTPUT = ROOT / "outputs/cloud/M7_Integrated_Backend_Colab_v3.zip"
CAUSAL_LOSS_SHA256 = "a0d2e9f325e09bdad8cdb1b9c8cbefee62ef6ec79d9c789e4c3a6a00208a5e87"
INPUTS = (
    "EDI_M7_Integrated_Backend_v3.ipynb", "cloud/README_M7.md",
    "cloud/m7_archive.py", "cloud/m7_colab_runner.py", "cloud/m7_diagnostics.py", "cloud/m7_profiles.py",
    "cloud/colab_runner.py", "cloud/federated_colab_runner.py",
    "cloud/requirements-colab.txt", "cloud/requirements-m6c2.txt", "cloud/requirements-m7.txt",
    "compression/adaptive_policy.py", "compression/extractor.py", "compression/pruning.py",
    "compression/quantization.py", "compression/serializer.py",
    "configs/tinyllama.yaml",
    "data/dataset_manager.py", "data/formatters.py", "data/preference_dataset.py",
    "data/preferences/m6b2_hh_rlhf_subset.json", "evaluation/causal_lm.py",
    "experiments/capture_m6b4_metrics.py", "experiments/m7_config.py",
    "experiments/m7_backends.py", "experiments/replay_m6c2.py", "experiments/run_m7_experiment.py",
    "federated/adapter_schema.py", "federated/client.py", "federated/controlled_privacy.py",
    "federated/dpo_data.py", "federated/dpo_simulation.py", "federated/experimental_noise.py",
    "federated/gaussian_accounting.py", "federated/member3_source.py", "federated/parameter_utils.py",
    "federated/privacy_processing.py", "federated/simulation.py", "federated/strategy.py",
    "outputs/adapters/m2_sft_adapter/adapter_config.json",
    "outputs/adapters/m2_sft_adapter/adapter_model.safetensors",
    "training/dpo_objective.py", "training/local_dpo.py",
)
PACKAGE_METADATA = {
    **PACKAGE_INITS, "compression/__init__.py": b'"""Isolated adapter compression package."""\n',
}


def build_package(output, *, member1_repo, member3_repo):
    # Inspect the source at build time. The pinned upstream snapshots lack
    # explicit redistribution terms, so fetch them directly on Colab instead.
    for repo, key in ((member1_repo, "member1"), (member3_repo, "member3")):
        verify_source(repo, SOURCES[key])
    contents = {
        **PACKAGE_METADATA,
        "docs/PRIVACY_RELEASE_CONTRACT.md": (ROOT.parent / "docs/PRIVACY_RELEASE_CONTRACT.md").read_bytes(),
    }
    # Hash and write the same byte snapshot, including when a source file is
    # being edited during packaging.
    for name in INPUTS:
        path = ROOT / name
        if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT)
            or path.stat().st_size > MAX_FILE):
            raise ValueError(f"Unsafe or missing package input: {name}")
        contents[name] = path.read_bytes()
        if len(contents[name]) > MAX_FILE:
            raise ValueError(f"Package input exceeded its size bound: {name}")
    for path, expected in ASSET_HASHES.items():
        if hashlib.sha256(contents[path.as_posix()]).hexdigest() != expected:
            raise ValueError(f"Packaged asset failed its expected digest: {path}")
    loss_source = "evaluation/causal_lm.py"
    contents[loss_source] = contents[loss_source].replace(b"\r\n", b"\n")
    if hashlib.sha256(contents[loss_source]).hexdigest() != CAUSAL_LOSS_SHA256:
        raise ValueError("The packaged evaluator differs from the CUDA-verified correction.")
    manifest = {
        "schema_version": 1,
        "files": {name: hashlib.sha256(value).hexdigest() for name, value in sorted(contents.items())},
        "upstream_sources": SOURCES,
        "source_acquisition": "Fetch and verify the pinned Git objects directly from their upstreams on Colab.",
        "public_profiles": list(PROFILES),
        "disabled_profiles": [DISABLED_PROFILE],
    }
    contents[MANIFEST] = json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n"
    build(output, inputs=(), package_inits=contents)
    checked_members(output.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--member1-repo", type=Path, default=ROOT.parent / "federated-learning-engine")
    parser.add_argument("--member3-repo", type=Path, default=ROOT.parent / "privacy-preservation-model")
    args = parser.parse_args()
    build_package(args.output, member1_repo=args.member1_repo, member3_repo=args.member3_repo)
    print(f"{args.output.resolve()} ({args.output.stat().st_size} bytes)")
    print(f"SHA-256 {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
