"""Prepare and supervise one bounded TinyLlama profile through the unified runner."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

from cloud import colab_runner as cloud
from cloud.m7_diagnostics import Diagnostics
from cloud.m7_profiles import (
    ADAPTER_PATH, ALPACA_FILE, ALPACA_PATH, ALPACA_SHA256, ASSET_HASHES, DISABLED_PROFILE,
    GIB, MODEL_DIR, PROFILES, SOURCE_STORE, SOURCES, cloud_profile,
)
from experiments import capture_m6b4_metrics as local
from experiments.m7_config import load_member1_management, validate_config
from experiments.replay_m6c2 import ROOT
from experiments.run_m7_experiment import exclusive_run, run_experiment, suppress_experimental_output, write_json


RUNS = Path("outputs/m7_colab_runs")
CONTROL = Path("outputs/m7_colab_control")
EXPORT_FILES = (
    "resolved_config.json", "events.jsonl", "summary.json", "approved_metrics.json",
    "adapter/adapter_config.json", "adapter/adapter_model.safetensors",
)
DIAGNOSTIC_FILES = (
    "preflight.json", "preflight_failure.json", "attempt.started", "worker.started",
    "worker.json", "diagnostics.json",
)
APPROVED_METRICS = {
    "status", "plan", "profile", "environment", "preflight_resources", "max_abs_aggregation_error",
    "uplink_payload_bytes", "fp32_equivalent_payload_bytes", "peak_cuda_allocated_bytes",
    "frozen_base_sha256", "reference_sha256", "initial_adapter_tensor_sha256",
}
CLOUD_PINS = {
    "flwr": "1.37.0", "transformers": "5.15.0", "peft": "0.20.0", "accelerate": "1.14.0",
    "huggingface-hub": "1.27.0", "safetensors": "0.8.0", "datasets": "5.0.1",
    "tokenizers": "0.22.2", "PyYAML": "6.0.3",
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(repo, *args):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(repo), *args],
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1"},
        stderr=subprocess.PIPE,
    )


def verify_source(repo, spec):
    revision = spec["revision"]
    if git(repo, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip() != revision:
        raise ValueError("Upstream revision failed verification.")
    for name, expected in spec["files"].items():
        if hashlib.sha256(git(repo, "show", f"{revision}:{name}")).hexdigest() != expected:
            raise ValueError(f"Pinned upstream blob failed verification: {name}.")


def prepare_sources():
    for member, spec in SOURCES.items():
        store = SOURCE_STORE / member
        if not store.exists():
            store.mkdir(parents=True)
            git(store, "init", "--bare")
        try:
            verify_source(store, spec)
        except subprocess.CalledProcessError:
            git(store, "fetch", "--no-tags", "--depth=1", spec["repository"], spec["revision"])
            verify_source(store, spec)


def verify_assets(profile_name):
    selected = dict(ASSET_HASHES)
    if PROFILES[profile_name][0] == "sft":
        selected[ALPACA_PATH] = ALPACA_SHA256
    for path, expected in selected.items():
        if sha256(path) != expected:
            raise ValueError(f"Pinned input failed verification: {path.as_posix()}.")
    for filename in cloud.MODEL_FILES:
        if not (MODEL_DIR / filename).is_file():
            raise ValueError(f"The prepared model is missing {filename}.")


def prepare_assets():
    from huggingface_hub import hf_hub_download

    # Check the disk budget before checkpoint acquisition. Preflight checks RAM
    # and VRAM independently again before the worker can load model weights.
    if cloud.linux_resources(Path.cwd())["free_disk_bytes"] < 5 * GIB:
        raise RuntimeError("At least 5 GiB free disk is required before acquisition.")
    cloud.download_pinned_model(MODEL_DIR)
    config = cloud_profile("sft-fp32", run_id="asset-check", output_dir=RUNS)
    hf_hub_download(
        config["dataset"], ALPACA_FILE, repo_type="dataset", revision=config["dataset_revision"],
        local_dir=ALPACA_PATH.parents[1], token=False,
    )
    verify_assets("sft-fp32")


def check_resources(config):
    cloud.check_optional_torchao()
    for package, expected in CLOUD_PINS.items():
        if version(package) != expected:
            raise RuntimeError(f"The Colab profile requires {package}=={expected}.")
    decision, environment = cloud.checked_resources(
        Path.cwd(), "cuda:0", extra_host_bytes=GIB // 2, extra_vram_bytes=GIB // 4,
    )
    host = decision["host"]
    limits = config["resources"]
    if (host["available_ram_bytes"] < limits["min_free_ram_bytes"]
        or host["free_disk_bytes"] < limits["min_free_disk_bytes"]
        or host["memory_load_pct"] >= limits["max_memory_load_pct"]):
        raise RuntimeError("The configured host limits did not pass.")
    if decision["resource_blockers"]:
        raise RuntimeError(" ".join(decision["resource_blockers"]))
    return decision, environment


def prepare_plan(name, config):
    verify_assets(name)
    if config["training_method"] == "dpo":
        from cloud.federated_colab_runner import make_plan

        plan, partitions, held_out, pad_id, info = make_plan(MODEL_DIR, rounds=1)
        if len(held_out) != 5 or plan["aggregation_weights"] != config["aggregation_weights"]:
            raise ValueError("Prepared DPO partition differs from the pinned M7 profile.")
        # The public plan contains digests and fixed policy only.
        identity = {key: plan[key] for key in ("token_plan_sha256", "dataset_sha256", "initial_sft_sha256")}
        return identity, (partitions, held_out, pad_id, info)
    from data.dataset_manager import load_alpaca_holdout

    from transformers import AutoTokenizer

    clients, held_out, rows = load_alpaca_holdout(2, 4, parquet_path=ALPACA_PATH)
    if rows != list(range(100, 104)):
        raise ValueError("Prepared Alpaca holdout differs from the pinned M7 profile.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    actual_examples = [client[0] for client in clients] + held_out
    tokens = tokenizer(actual_examples, truncation=True, max_length=config["max_sequence_length"])["input_ids"]
    if tokenizer.eos_token_id is None or len(tokens) != 6 or any(len(row) < 2 for row in tokens):
        raise ValueError("An SFT training or evaluation example has no causal targets.")
    headers = local.tensor_headers(MODEL_DIR / "model.safetensors")
    if sum(math.prod(item["shape"]) for item in headers.values()) != cloud.BASE_PARAMETERS:
        raise ValueError("The prepared model does not match the resource budget.")
    return {
        "dataset_sha256": ALPACA_SHA256, "held_out_examples": len(rows),
        "token_plan_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }, {"model_revision": cloud.REVISION}


def execute_backend(name, config, on_event, control, diagnostics):
    with diagnostics.phase("worker_resource_check"):
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        decision, environment = check_resources(config)
    with diagnostics.phase("cuda_setup"):
        import torch

        cloud.configure_torch("cuda:0")
    with diagnostics.phase("worker_plan_verification"):
        plan, inputs = prepare_plan(name, config)
        preflight = json.loads((control / "preflight.json").read_text(encoding="utf-8"))
        if preflight["plan"] != plan or preflight["config"] != config:
            raise ValueError("Worker inputs differ from the approved preflight.")
    with diagnostics.phase("pre_load_resource_check"):
        check_resources(config)
        torch.cuda.reset_peak_memory_stats(0)
    info = inputs[-1] if config["training_method"] == "dpo" else inputs
    with diagnostics.phase("model_and_adapter_load"):
        model, schema, initial = local.load_sft_policy(info, model_source=MODEL_DIR, device="cuda:0")
        if len(schema.names) != 88 or schema.parameter_count != 1_126_400:
            raise ValueError("The model does not match TinyLlama schema v1.")

    def emit(event):
        with diagnostics.phase("evidence_" + event["event"]):
            on_event(event)

    with diagnostics.phase("flower_execution"):
        return run_loaded_backend(name, config, emit, model, schema, initial, inputs, plan, decision, environment,
                                  diagnostics, torch)


def run_loaded_backend(name, config, on_event, model, schema, initial, inputs, plan, decision, environment,
                       diagnostics, torch):
    def fit_failure(error):
        diagnostics.capture(error, "client_fit")

    if config["training_method"] == "sft":
        from federated.simulation import run_federated_simulation
        from transformers import AutoTokenizer

        with diagnostics.phase("sft_tokenizer_initialization"):
            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
        result = run_federated_simulation(
            adapter_path=str(ADAPTER_PATH), num_clients=2, num_rounds=1, client_sample_counts=[5, 5],
            use_real_sft=True, peft_model=model, tokenizer=tokenizer, validation_examples=4,
            evaluation_batch_size=1, run_id=config["run_id"], seed=config["seed"],
            learning_rate=config["learning_rate"], on_event=on_event, require_full_participation=True,
            device="cuda:0", alpaca_parquet=ALPACA_PATH, audit_fp32=True,
            diagnostic_phase=diagnostics.phase, on_fit_error=fit_failure,
        )
        final = result["final_lora_dict"]
        rounds = result["round_history"]
        integrity = {}
        if not math.isfinite(result["diff_norm"]) or result["diff_norm"] <= 0:
            raise RuntimeError("SFT did not produce a finite, nonzero global adapter update.")
    else:
        from federated.dpo_simulation import run_federated_dpo
        from peft import get_peft_model_state_dict
        from training.local_dpo import LocalDPOTrainer

        partitions, held_out, pad_id, _ = inputs
        with diagnostics.phase("dpo_reference_initialization"):
            base_before = local.frozen_base_digest(model)
            trainer = LocalDPOTrainer(model, [shard[0] for shard in partitions] + held_out,
                                      pad_token_id=pad_id, beta=config["beta"])
        on_event({"event": "prepared", "adapter_schema": schema.to_manifest()})
        result = run_federated_dpo(
            trainer, initial, partitions, held_out, use_adaptive_compression=(name == "dpo-adaptive"),
            num_rounds=1, on_event=on_event, on_fit_error=fit_failure,
        )
        base_after = local.frozen_base_digest(model)
        if base_after != base_before or result["reference_scores_unchanged"] is not True:
            raise RuntimeError("Frozen base parameters or reference scores changed.")
        final = {key: value.detach().cpu() for key, value in get_peft_model_state_dict(model).items()}
        rounds = result["rounds"]
        integrity = {
            "frozen_base_sha256": base_after, "reference_sha256": result["reference_sha256"],
            "initial_adapter_tensor_sha256": result["initial_adapter_sha256"],
        }
    if len(rounds) != 1:
        raise RuntimeError("Expected exactly one completed aggregated round.")
    row = rounds[0]
    return {
        "status": "PASS", "adapter": final, "plan": plan, "profile": name,
        "environment": environment, "preflight_resources": decision["memory_budget"],
        "max_abs_aggregation_error": row["reference_max_abs_error"], **integrity,
        "uplink_payload_bytes": row["uplink_payload_bytes"],
        "fp32_equivalent_payload_bytes": row.get("fp32_equivalent_payload_bytes", row["uplink_payload_bytes"]),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(0),
    }


def save_approved_result(name, directory, result, schema):
    from safetensors.torch import save_file

    if name not in PROFILES or name != result["profile"]:
        raise ValueError("Only the three public, privacy-disabled profiles may export results.")
    schema.validate_tensors(result["adapter"])
    adapter = directory / "adapter"
    adapter.mkdir()
    weights = adapter / "adapter_model.safetensors"
    save_file({name: value.detach().cpu().contiguous() for name, value in result["adapter"].items()},
              weights, metadata={"format": "pt"})
    config = json.loads((ADAPTER_PATH / "adapter_config.json").read_text(encoding="utf-8"))
    config.update(base_model_name_or_path=local.MODEL, revision=cloud.REVISION)
    write_json(adapter / "adapter_config.json", config)
    approved = {key: value for key, value in result.items() if key in APPROVED_METRICS}
    original, transmitted = result["fp32_equivalent_payload_bytes"], result["uplink_payload_bytes"]
    write_json(directory / "approved_metrics.json", {
        **approved, "adapter_sha256": sha256(weights), "compression_ratio": original / transmitted,
        "uplink_reduction_percent": 100 * (1 - transmitted / original),
        "schema": schema.to_manifest(), "dp_enabled": False, "masking_enabled": False,
    })


def attempt_name(name, attempt):
    if name not in PROFILES or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,23}", attempt):
        raise ValueError("Choose an approved profile and a lowercase attempt ID of up to 24 characters.")
    return name if attempt == "initial" else f"{name}--{attempt}"


def approved_export(name, results, output, *, attempt="initial"):
    if name not in PROFILES:
        raise ValueError("Exports are disabled for this profile.")
    config = json.loads((results / "resolved_config.json").read_text(encoding="utf-8"))
    public_profile = cloud_profile(name, run_id=attempt_name(name, attempt), output_dir=RUNS)
    if config != public_profile:
        raise ValueError("Result does not match a privacy-disabled Colab profile.")
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "completed":
        raise ValueError("Only completed, verified profiles may export.")
    paths = [results / filename for filename in EXPORT_FILES]
    if any(not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(results.resolve())
           for path in paths):
        raise ValueError("The approved result files are incomplete or unsafe.")
    metrics = json.loads((results / "approved_metrics.json").read_text(encoding="utf-8"))
    if (metrics.get("profile") != name or metrics.get("dp_enabled") is not False
        or metrics.get("masking_enabled") is not False or metrics.get("adapter_sha256") != sha256(paths[-1])):
        raise ValueError("Saved adapter provenance did not pass.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for filename, path in zip(EXPORT_FILES, paths):
            bundle.write(path, filename)


def export_diagnostics(name, control, results, output, *, attempt="initial"):
    run_id = attempt_name(name, attempt)
    if control.name != run_id or results.name != run_id:
        raise ValueError("Diagnostics can only export files from the selected public attempt.")
    if (results / "resolved_config.json").is_file():
        config = json.loads((results / "resolved_config.json").read_text(encoding="utf-8"))
        if config != cloud_profile(name, run_id=run_id, output_dir=RUNS):
            raise ValueError("Diagnostics require an approved privacy-disabled run.")
    approved = {}
    for root, prefix, filenames in (
        (control, "control", DIAGNOSTIC_FILES),
        (results, "run", ("resolved_config.json", "started.json", "events.jsonl", "summary.json")),
    ):
        for filename in filenames:
            path = root / filename
            if not path.is_file():
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("An approved diagnostics path is unsafe.")
            approved[f"{prefix}/{filename}"] = path
    if not approved:
        raise ValueError("No diagnostic artifacts are available for this attempt.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for archive_name, path in approved.items():
            bundle.write(path, archive_name)


def report_diagnostics(diagnostics, output=None):
    report = diagnostics.report()
    if output is not None:
        write_json(output, report)
    if report["failures"]:
        print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("sources", "assets", "preflight", "run", "_worker", "export", "diagnostics", "summary"))
    parser.add_argument("--profile", choices=(*PROFILES, DISABLED_PROFILE))
    parser.add_argument("--attempt", default="initial", help="Explicit retry ID. A new attempt never reuses an old directory.")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT or not sys.platform.startswith("linux"):
        parser.error("Run this command from the extracted package on Linux.")
    if args.phase in ("sources", "assets"):
        diagnostics = Diagnostics(ROOT, args.phase)
        try:
            with suppress_experimental_output():
                (prepare_sources if args.phase == "sources" else prepare_assets)()
        except Exception as error:
            diagnostics.capture(error)
            report_diagnostics(diagnostics)
            raise SystemExit(1) from None
        print("Pinned upstream sources verified." if args.phase == "sources"
              else "Pinned TinyLlama and Alpaca assets prepared; bundled adapter and preference subset verified.")
        return
    if args.phase == "summary":
        for name in PROFILES:
            attempts = sorted(path for path in CONTROL.glob(f"{name}*") if path.is_dir())
            if not attempts:
                print(f"{name} NOT_RUN")
            for directory in attempts:
                path = directory / "worker.json"
                status = json.loads(path.read_text())["status"] if path.is_file() else "NOT_RUN"
                print(f"{directory.name} {status}")
        print(f"{DISABLED_PROFILE} DISABLED")
        pair = [attempt_name(name, args.attempt) for name in ("dpo-fp32", "dpo-adaptive")]
        if all((RUNS / name / "approved_metrics.json").is_file() for name in pair):
            fp32, adaptive = [
                json.loads((RUNS / name / "approved_metrics.json").read_text(encoding="utf-8"))
                for name in pair
            ]
            fields = ("plan", "initial_adapter_tensor_sha256", "reference_sha256", "frozen_base_sha256")
            if any(fp32[key] != adaptive[key] for key in fields):
                raise ValueError("DPO comparison failed the initialization, token plan or frozen policy check.")
            print(f"Adaptive serialized uplink reduction vs FP32: "
                  f"{100 * (1 - adaptive['uplink_payload_bytes'] / fp32['uplink_payload_bytes']):.8f}%")
        return
    name = args.profile
    if name not in PROFILES:
        parser.error("Choose an approved public profile. Trusted noise is disabled on Colab.")
    try:
        run_id = attempt_name(name, args.attempt)
    except ValueError as error:
        parser.error(str(error))
    control = CONTROL / run_id
    results = RUNS / run_id
    if args.phase == "diagnostics":
        export_diagnostics(name, control, results, Path(f"outputs/m7_{run_id}_diagnostics.zip"), attempt=args.attempt)
        return
    if args.phase == "export":
        approved_export(name, results, Path(f"outputs/m7_{run_id}_results.zip"), attempt=args.attempt)
        return
    config = cloud_profile(name, run_id=run_id, output_dir=RUNS)
    member1 = SOURCE_STORE / "member1"
    if args.phase == "preflight":
        if control.exists():
            parser.error("Attempt ID is already reserved. Choose a new explicit ID for an authorized retry.")
        control.mkdir(parents=True, exist_ok=False)
        diagnostics = Diagnostics(ROOT, "preflight")
        try:
            with suppress_experimental_output():
                with diagnostics.phase("preflight_source_and_config"):
                    verify_source(member1, SOURCES["member1"])
                    member1_config, _ = load_member1_management(member1)
                    validate_config(config, member1_config, cloud_profile_name=name)
                with diagnostics.phase("preflight_resource_check"):
                    resources, environment = check_resources(config)
                with diagnostics.phase("preflight_token_plan"):
                    plan, _ = prepare_plan(name, config)
            write_json(control / "preflight.json", {"config": config, "plan": plan,
                                                    "resources": resources, "environment": environment})
        except Exception as error:
            diagnostics.capture(error)
            print(f"{run_id} PREFLIGHT_FAILED", flush=True)
            report_diagnostics(diagnostics, control / "preflight_failure.json")
            raise SystemExit(1) from None
        print(json.dumps({"run_id": run_id, "status": "READY", "resources": resources}, indent=2), flush=True)
        return
    if not (control / "preflight.json").is_file():
        parser.error("A successful per-profile preflight is required.")
    if args.phase == "_worker":
        if not (control / "attempt.started").is_file():
            parser.error("Use the guarded run command.")
        # A second direct worker cannot reuse the supervised attempt.
        with (control / "worker.started").open("x", encoding="utf-8"):
            pass
        diagnostics = Diagnostics(ROOT, "runner_or_evidence")
        status = "failed"
        try:
            result = run_experiment(config, member1_repo=member1, cloud_profile_name=name,
                                    cloud_diagnostics=diagnostics, cloud_control=control)
            status = result["status"]
        except Exception as error:
            diagnostics.capture(error)
        report_diagnostics(diagnostics, control / "diagnostics.json")
        write_json(control / "worker.json", {"status": status})
        print(f"{run_id} {status.upper()}", flush=True)
        raise SystemExit(0 if status == "completed" else 1)
    with exclusive_run(CONTROL / ".supervisor.lock"):
        if (control / "attempt.started").exists():
            parser.error("This attempt already started. Choose a new explicit ID for an authorized retry.")
        write_json(control / "attempt.started", {"run_id": run_id, "attempt": args.attempt})
        command = [sys.executable, "-u", "-B", "-m", "cloud.m7_colab_runner", "_worker",
                   "--profile", name, "--attempt", args.attempt]
        def stopped(result):
            print(f"{run_id} {result['status']} worker supervision", flush=True)
            if not (control / "worker.json").exists():
                write_json(control / "worker.json", {"status": result["status"], "phase": "worker_supervision",
                                                     "reason": result["reason"]})
        raise SystemExit(cloud.monitor_worker(command, control, stopped, outcome_name="worker.json"))


if __name__ == "__main__":
    main()
