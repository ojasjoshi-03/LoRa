"""Prepare or execute one private, resource-gated M6-C2 experiment."""

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

from cloud import colab_runner as cloud
from experiments import capture_m6b4_metrics as local


EXTRA_HOST_BYTES = cloud.GIB // 2
EXTRA_VRAM_BYTES = cloud.GIB // 4
ROUNDS = 2
MODES = ("fp32", "adaptive")
SFT_SHA256 = "ba77b41e54efa962878d61c17bf0a50cad5ae4ec3b94f895b567d3d1bf05eb6d"


class ResourceBlocked(RuntimeError):
    pass


def check_resources(args, result):
    decision, environment = cloud.checked_resources(
        args.run_dir, args.device, extra_host_bytes=EXTRA_HOST_BYTES, extra_vram_bytes=EXTRA_VRAM_BYTES,
    )
    result.update(resources=decision, environment={**environment, "flwr": version("flwr")})
    if result["environment"]["flwr"] != "1.37.0":
        raise ValueError("Use the pinned Flower runtime.")
    if decision["resource_blockers"]:
        raise ResourceBlocked(" ".join(decision["resource_blockers"]))


def make_plan(model_dir, *, rounds=ROUNDS):
    from flwr.server import Server
    from transformers import AutoTokenizer

    from federated.dpo_data import SUBSET, prepare_preference_splits
    from federated.dpo_simulation import run_federated_dpo

    if not callable(run_federated_dpo) or not hasattr(Server, "set_max_workers"):
        raise ValueError("The pinned Flower client/server interfaces are unavailable.")
    sft_path = local.ADAPTER / "adapter_model.safetensors"
    with sft_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SFT_SHA256:
        raise ValueError("The package does not contain the original verified M2 SFT adapter.")
    _, pad_id, info = local.tokenizer_preflight(model_dir, model_revision=cloud.REVISION)
    if info["base_parameters"] != cloud.BASE_PARAMETERS:
        raise ValueError("The checkpoint differs from the preflight memory budget.")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    partitions, held_out, split = prepare_preference_splits(
        tokenizer, seed=local.SEED, max_length=local.MAX_LENGTH, rounds=rounds,
    )
    # Fingerprint the actual token IDs, not just the source-row selection.
    tokens = [[(pair.prompt, pair.chosen, pair.rejected) for pair in shard] for shard in (*partitions, held_out)]
    plan = {
        **split, "model": info["model"], "model_revision": info["model_revision"],
        "dataset_sha256": hashlib.sha256(SUBSET.read_bytes()).hexdigest(), "initial_sft_sha256": digest,
        "token_plan_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "adapter_schema_version": 1, "adapter_tensors": info["expected_lora_tensors"],
        "trainable_parameters": info["expected_trainable_parameters"],
        "assigned_pairs": {f"client_{i}": len(shard) for i, shard in enumerate(partitions)},
        "aggregation_weights": {f"client_{i}": len(shard) for i, shard in enumerate(partitions)},
        "pairs_per_client_per_round": 1, "held_out_pairs": len(held_out),
        "clients": 2, "rounds": rounds, "seed": local.SEED, "beta": local.BETA, "learning_rate": 0.001,
        "max_sequence_length": local.MAX_LENGTH, "dtype": "float32", "dp_enabled": False, "masking_enabled": False,
    }
    return plan, partitions, held_out, pad_id, info


def prepare(args):
    start = time.perf_counter()
    result = {"device": args.device}
    try:
        check_resources(args, result)
        cloud.download_pinned_model(args.model_dir)
        plan, *_ = make_plan(args.model_dir)
        check_resources(args, result)
        result.update(status="READY", plan=plan)
    except ResourceBlocked as error:
        result.update(status="PARTIAL", reason=str(error))
    except Exception as error:
        result.update(status="FAIL", reason=f"{type(error).__name__}: {error}")
    result["runtime_sec"] = time.perf_counter() - start
    local.write_metrics(args.run_dir / "preflight.json", result)
    return result["status"] == "READY"


def read_progress(mode_dir):
    journal = mode_dir / "progress.jsonl"
    events = []
    if journal.is_file():
        for line in journal.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                # A watchdog stop can interrupt the last append.
                break
    return events


def save_outcome(mode_dir, outcome):
    local.write_metrics(mode_dir / "measured_metrics.json", outcome)
    lines = [
        "# M6-C2 Federated TinyLlama DPO", "",
        f"**{outcome['status']}** — {outcome['mode']}",
        f"Recorded completed optimizer steps: {outcome['recorded_optimizer_steps']}.",
    ]
    if outcome.get("reason"):
        lines.extend(["", outcome["reason"]])
    if outcome["status"] == "PASS":
        lines.extend([
            "", "| Round | Held-out DPO loss | Chosen reward | Rejected reward | Margin | Accuracy | Ties |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in outcome["evaluation"]:
            lines.append(
                f"| {row['round']} | {row['dpo_loss']:.9g} | {row['chosen_reward']:.9g} | "
                f"{row['rejected_reward']:.9g} | {row['reward_margin']:.9g} | "
                f"{row['preference_accuracy']:.6g} | {row['tie_count']} |"
            )
        lines.extend([
            "", f"Measured serialized uplink: {outcome['total_uplink_payload_bytes']} bytes.",
            f"Same-update FP32-to-wire ratio: {outcome['compression_ratio']:.6g}x.",
            "The recorded base digest and frozen reference scores matched. The final adapter passed schema v1.",
        ])
    lines.extend(["", "See measured_metrics.json and progress.jsonl for recorded details."])
    with (mode_dir / "experiment_report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def recorded_steps(mode_dir):
    return sum(event.get("event") == "optimizer_step" for event in read_progress(mode_dir))


def record_interruption(run_dir, result):
    statuses = {}
    for mode in MODES:
        mode_dir = run_dir / mode
        existing = mode_dir / "measured_metrics.json"
        if existing.is_file():
            statuses[mode] = json.loads(existing.read_text(encoding="utf-8"))["status"]
        elif mode_dir.is_dir():
            save_outcome(mode_dir, {
                **result, "mode": mode, "recorded_optimizer_steps": recorded_steps(mode_dir),
                "step_count_is_lower_bound": True,
            })
            statuses[mode] = result["status"]
        else:
            statuses[mode] = "NOT_RUN"
    if not (run_dir / "run_summary.json").exists():
        local.write_metrics(run_dir / "run_summary.json", {**result, "modes": statuses})


def execute(args, preflight):
    import resource
    import torch

    from federated.dpo_simulation import run_federated_dpo
    from training.local_dpo import LocalDPOTrainer

    started = time.perf_counter()
    result = {"device": args.device, "mode": "setup"}
    try:
        check_resources(args, result)
        cloud.configure_torch(args.device)
        plan, partitions, held_out, pad_id, info = make_plan(args.model_dir)
        if plan != preflight["plan"]:
            raise ValueError("Prepared inputs differ from the READY preflight.")
        check_resources(args, result)
        if args.device == "cuda:0":
            torch.cuda.reset_peak_memory_stats(0)
        model, schema, initial = local.load_sft_policy(info, model_source=args.model_dir, device=args.device)
        base_digest = local.frozen_base_digest(model)
        scheduled = [pair for shard in partitions for pair in shard[:ROUNDS]] + held_out
        trainer = LocalDPOTrainer(model, scheduled, pad_token_id=pad_id, beta=local.BETA)
        shared_start = None
        fp32_bytes = None
        for mode in MODES:
            mode_dir = args.run_dir / mode
            mode_dir.mkdir(exist_ok=False)
            mode_started = time.perf_counter()
            if mode == "adaptive" and args.device == "cuda:0":
                # Reuse the resident model, and return unused blocks before measuring the new mode.
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(0)
            def progress(event):
                with (mode_dir / "progress.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event, allow_nan=False) + "\n")

            metrics = run_federated_dpo(
                trainer, initial, partitions, held_out, use_adaptive_compression=(mode == "adaptive"),
                num_rounds=ROUNDS, on_event=progress,
            )
            base_after = local.frozen_base_digest(model)
            start_pair = (metrics["initial_adapter_sha256"], metrics["reference_sha256"])
            if shared_start is None:
                shared_start = start_pair
            if shared_start != start_pair or base_after != base_digest or not metrics["reference_scores_unchanged"]:
                raise RuntimeError("Frozen base, reference, or initial adapter integrity check failed.")
            steps = recorded_steps(mode_dir)
            if steps != 4 or metrics["adapter_schema"] != schema.to_manifest() or schema.parameter_count != 1_126_400:
                raise RuntimeError("Unexpected optimizer step count or final adapter schema.")
            adapter = mode_dir / "adapter"
            model.peft_config["default"].base_model_name_or_path = local.MODEL
            model.peft_config["default"].revision = cloud.REVISION
            model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
            headers = local.tensor_headers(adapter / "adapter_model.safetensors")
            saved = {name: (entry["shape"], entry["dtype"]) for name, entry in headers.items()}
            if saved != {entry.name: (list(entry.shape), "F32") for entry in schema.tensors}:
                raise ValueError("Exported final adapter does not match schema v1.")
            with (adapter / "adapter_model.safetensors").open("rb") as stream:
                adapter_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            wire = metrics["total_uplink_payload_bytes"]
            baseline = sum(row["fp32_equivalent_payload_bytes"] for row in metrics["rounds"])
            if mode == "fp32":
                fp32_bytes = wire
            outcome = {
                **result, **metrics, "status": "PASS", "plan": plan, "recorded_optimizer_steps": steps,
                "processed_pairs_by_client": {f"client_{i}": ROUNDS for i in range(len(partitions))},
                "fp32_equivalent_payload_bytes": baseline, "compression_ratio": baseline / wire,
                "compression_reduction_pct": 100 * (1 - wire / baseline),
                "reduction_vs_separate_fp32_run_pct": 100 * (1 - wire / fp32_bytes),
                "frozen_base_sha256_before": base_digest, "frozen_base_sha256_after": base_after,
                "saved_dpo_adapter_sha256": adapter_sha256, "mode_total_runtime_sec": time.perf_counter() - mode_started,
                "peak_host_working_set_bytes_process_to_date": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            }
            if args.device == "cuda:0":
                outcome.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0),
                               peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(0))
            save_outcome(mode_dir, outcome)
        local.write_metrics(args.run_dir / "run_summary.json", {
            "status": "PASS", "modes": dict.fromkeys(MODES, "PASS"), "total_runtime_sec": time.perf_counter() - started,
            "recorded_optimizer_steps": 8,
        })
        return True
    except Exception as error:
        record_interruption(args.run_dir, {
            "status": "PARTIAL" if isinstance(error, ResourceBlocked) else "FAIL",
            "reason": f"{type(error).__name__}: {error}", "runtime_sec": time.perf_counter() - started,
        })
        return False


def export_mode(run_dir: Path, mode: str, output: Path):
    if mode not in MODES:
        raise ValueError("Unknown transport mode.")
    folder = run_dir / mode
    metrics = json.loads((folder / "measured_metrics.json").read_text(encoding="utf-8"))
    files = [(run_dir / "preflight.json", "preflight.json")] + [
        (folder / name, name) for name in ("measured_metrics.json", "experiment_report.md", "progress.jsonl")
        if (folder / name).is_file()
    ]
    if metrics["status"] == "PASS":
        files.extend((folder / "adapter" / name, f"adapter/{name}") for name in
                     ("adapter_config.json", "adapter_model.safetensors"))
    if not all(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(run_dir.resolve())
               for path, _ in files):
        raise ValueError("Required evidence files are missing or unsafe.")
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in files:
            archive.write(path, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "_worker", "export"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if args.phase == "export":
        if not args.mode or not args.output:
            parser.error("Export needs --mode and --output.")
        export_mode(args.run_dir, args.mode, args.output)
        return
    if not sys.platform.startswith("linux") or args.model_dir is None:
        parser.error("Prepare and train require Linux/Colab and --model-dir.")
    args.model_dir = args.model_dir.resolve()
    protected = local.ADAPTER.resolve()
    if any(path.is_relative_to(protected) for path in (args.run_dir, args.model_dir)):
        parser.error("Use runtime directories outside the saved SFT adapter.")
    if args.phase == "prepare":
        args.run_dir.mkdir(parents=True, exist_ok=False)
        raise SystemExit(0 if prepare(args) else 1)
    preflight = json.loads((args.run_dir / "preflight.json").read_text(encoding="utf-8"))
    if preflight["status"] != "READY" or preflight["device"] != args.device:
        parser.error("A READY preflight for the requested device is required.")
    marker = args.run_dir / "attempt.started"
    if args.phase == "_worker":
        if not marker.is_file() or any((args.run_dir / name).exists() for name in (*MODES, "run_summary.json")):
            parser.error("A new authorized experiment directory is required.")
        raise SystemExit(0 if execute(args, preflight) else 1)
    with marker.open("x", encoding="utf-8") as stream:
        stream.write("One sequential two-mode experiment authorized.\n")
    command = [sys.executable, "-B", "-m", "cloud.federated_colab_runner", "_worker",
               "--device", args.device, "--model-dir", str(args.model_dir), "--run-dir", str(args.run_dir)]
    raise SystemExit(cloud.monitor_worker(
        command, args.run_dir, lambda result: record_interruption(args.run_dir, result), outcome_name="run_summary.json",
    ))


if __name__ == "__main__":
    main()
