"""Preflight or run one resource-guarded TinyLlama LoRA DPO step on Windows."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path


GIB = 2 ** 30
MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER = Path("outputs/adapters/m2_sft_adapter")
SUBSET = Path("data/preferences/m6b2_hh_rlhf_subset.json")
MAX_LENGTH = 128
SEED = 42
BETA = 0.1


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in
        ("total_phys", "available_phys", "total_page", "available_page",
         "total_virtual", "available_virtual", "available_extended")
    ]


def system_resources() -> dict:
    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise ctypes.WinError()
    return {
        "available_ram_bytes": memory.available_phys, "total_ram_bytes": memory.total_phys,
        "memory_load_pct": memory.load, "free_disk_bytes": shutil.disk_usage(Path.cwd()).free,
        "logical_cpus": os.cpu_count(),
    }


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
        (name, ctypes.c_size_t) for name in
        ("peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
         "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile")
    ]


def peak_process_memory() -> int | None:
    counters = ProcessMemoryCounters()
    counters.size = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    process = kernel.GetCurrentProcess()
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(process), ctypes.byref(counters), counters.size)
    return counters.peak_working_set if ok else None


def memory_budget(parameter_count: int, total_ram: int) -> dict:
    weights = parameter_count * 4
    workspace = 2 * GIB
    reserve = max(2 * GIB, math.ceil(total_ram * 0.15))
    return {
        "fp32_weight_bytes": weights, "extra_workspace_bytes": workspace,
        "system_reserve_bytes": reserve, "required_available_ram_bytes": weights + workspace + reserve,
    }


def resource_blockers(resources: dict, budget: dict) -> list[str]:
    reasons = []
    if resources["available_ram_bytes"] < budget["required_available_ram_bytes"]:
        reasons.append("Available RAM is below the conservative FP32 weights, workspace, and system reserve budget.")
    if resources["memory_load_pct"] >= 85:
        reasons.append("System memory load is already at or above 85%.")
    if resources["free_disk_bytes"] < GIB:
        reasons.append("Less than 1 GiB of free disk remains.")
    return reasons


def tensor_headers(path: Path) -> dict:
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        if not 0 < size <= 4 * 1024 * 1024:
            raise ValueError(f"Unexpected safetensors header size for {path.name}.")
        return {name: entry for name, entry in json.loads(stream.read(size)).items() if name != "__metadata__"}


def tokenizer_preflight(model_source: Path | None = None, *, model_revision: str | None = None):
    from transformers import AutoTokenizer
    from transformers.utils import cached_file

    from data.preference_dataset import PreferenceDatasetManager
    from training.local_dpo import preference_batch, tokenize_preference

    if model_source is None:
        weights_path = Path(cached_file(MODEL, "model.safetensors", local_files_only=True))
        revision = weights_path.parent.name
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision, local_files_only=True)
    else:
        if not model_revision:
            raise ValueError("A prepared model directory requires a pinned revision.")
        weights_path = model_source / "model.safetensors"
        revision = model_revision
        tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("The cached TinyLlama tokenizer must have its chat template and EOS token.")
    config = json.loads((ADAPTER / "adapter_config.json").read_text(encoding="utf-8"))
    if config["base_model_name_or_path"] != MODEL or config["peft_type"] != "LORA":
        raise ValueError("The saved adapter does not target the configured TinyLlama model.")
    adapter_headers = tensor_headers(ADAPTER / "adapter_model.safetensors")
    parameter_count = sum(math.prod(entry["shape"]) for entry in adapter_headers.values())
    v_proj_b = [entry["shape"] for key, entry in adapter_headers.items() if key.endswith(".v_proj.lora_B.weight")]
    if (
        len(adapter_headers) != 88 or parameter_count != 1_126_400
        or len(v_proj_b) != 22 or any(shape != [256, 8] for shape in v_proj_b)
        or any(entry["dtype"] != "F32" or ".lora_" not in key for key, entry in adapter_headers.items())
    ):
        raise ValueError("The saved adapter does not match the verified FP32 LoRA schema.")
    data = json.loads(SUBSET.read_text(encoding="utf-8"))
    train_rows, test_rows = (data["splits"][split]["records"] for split in ("train", "test"))
    records = [PreferenceDatasetManager(rows).records[0] for rows in (train_rows, test_rows)]
    if records[0].prompt == records[1].prompt:
        raise ValueError("The train and held-out prompts overlap.")
    eos = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    pairs, examples = [], {}
    for split, rows, record in zip(("train", "held_out"), (train_rows, test_rows), records):
        pair = tokenize_preference(record, tokenizer, max_length=MAX_LENGTH)
        batch = preference_batch(pair, pad_token_id=pad_id, device="cpu")
        masks = batch["response_mask"]
        responses = (pair.chosen, pair.rejected)
        expected_counts = [len(response) for response in responses]
        if (
            not pair.prompt or masks[:, 1:].sum(dim=1).tolist() != expected_counts
            or not (batch["labels"][~masks] == -100).all()
            or (masks & ~batch["attention_mask"].bool()).any()
            or any(len(response) < 2 or response[-1] != eos or eos in response[:-1] for response in responses)
        ):
            raise ValueError(f"{split} did not preserve response-only content and a terminal EOS.")
        pairs.append(pair)
        examples[split] = {
            "source_row_index": rows[0]["source_row_index"], "prompt_tokens": len(pair.prompt),
            "chosen_targets": expected_counts[0], "rejected_targets": expected_counts[1],
            "terminal_eos": [response[-1] == eos for response in responses],
        }
    short = tokenize_preference(records[0], tokenizer, max_length=12)
    if (
        len(short.prompt) >= len(pairs[0].prompt)
        or any(len(short.prompt) + len(response) != 12 or eos in response for response in (short.chosen, short.rejected))
    ):
        raise ValueError("The short truncation probe failed to preserve response content without an artificial EOS.")
    base_count = sum(math.prod(entry["shape"]) for entry in tensor_headers(weights_path).values())
    return pairs, pad_id, {
        "model": MODEL, "model_revision": revision, "dataset_revision": data["revision"],
        "expected_lora_tensors": len(adapter_headers), "expected_trainable_parameters": parameter_count,
        "v_proj_lora_b_shape": [256, 8], "v_proj_lora_b_count": len(v_proj_b),
        "adapter": ADAPTER.as_posix(), "base_parameters": base_count, "examples": examples,
        "truncation_probe_max_length": 12, "truncation_probe_passed": True,
    }


def frozen_base_digest(model):
    state = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            state.update(name.encode("utf-8"))
            flat = parameter.detach().contiguous().view(-1)
            for chunk in flat.split(8 * 1024 * 1024):
                state.update(memoryview(chunk.cpu().numpy()).cast("B"))
    return state.hexdigest()


def load_sft_policy(info: dict, *, model_source: Path | None = None, device: str = "cpu"):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    from federated.adapter_schema import AdapterSchema

    torch.manual_seed(SEED)
    target_device = torch.device(device)
    options = {"local_files_only": True, "dtype": torch.float32}
    if model_source is None:
        options["revision"] = info["model_revision"]
    if target_device.type == "cuda":
        if target_device.index is None or not torch.cuda.is_available():
            raise ValueError("Use an explicit CUDA device index on a CUDA-enabled runtime.")
        # Place the base directly on one GPU rather than keeping a second CPU model.
        options.update(device_map={"": str(target_device)}, attn_implementation="eager")
    elif target_device.type != "cpu":
        raise ValueError("M6-B4 supports CPU and CUDA only.")
    model = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(model_source or MODEL, **options),
        str(ADAPTER), is_trainable=True, local_files_only=True,
    )
    if any(
        param.device != target_device or (param.is_floating_point() and param.dtype != torch.float32)
        for param in model.parameters()
    ):
        raise ValueError("Every model parameter must be on the requested device and floating weights must be FP32.")
    saved = load_file(ADAPTER / "adapter_model.safetensors")
    schema = AdapterSchema.from_state_dict(saved)
    actual = get_peft_model_state_dict(model)
    schema.validate_tensors(actual)
    if any(not torch.equal(saved[key], actual[key].detach().cpu()) for key in schema.names):
        raise ValueError("The trainable initial adapter differs from the saved SFT adapter.")
    return model, schema, saved


def run_step(
    pairs, pad_id, info: dict, adapter_output: Path, *,
    model_source: Path | None = None, device: str = "cpu",
) -> dict:
    import torch
    from peft import get_peft_model_state_dict
    from training.local_dpo import LocalDPOTrainer

    model, schema, _ = load_sft_policy(info, model_source=model_source, device=device)
    trainer = LocalDPOTrainer(model, pairs, pad_token_id=pad_id, beta=BETA)
    initial = {key: param.detach().clone() for key, param in trainer.trainable.items()}
    if len(initial) != len(schema.names) or sum(param.numel() for param in initial.values()) != schema.parameter_count:
        raise ValueError("The trainable LoRA parameter count differs from the verified schema.")
    reference = dict(trainer.reference_scores)
    base_before = frozen_base_digest(model)
    before = {"train": trainer.evaluate(pairs[:1]), "held_out": trainer.evaluate(pairs[1:])}
    step_start = time.perf_counter()
    step = trainer.step(pairs[0])
    step_seconds = time.perf_counter() - step_start
    after = {"train": trainer.evaluate(pairs[:1]), "held_out": trainer.evaluate(pairs[1:])}
    trained = {key: param.detach().clone() for key, param in trainer.trainable.items()}
    schema.validate_tensors(get_peft_model_state_dict(model))
    changes = sum(not torch.equal(initial[key], value) for key, value in trained.items())
    update_norm = sum((initial[key].double() - value.double()).square().sum().item()
                      for key, value in trained.items()) ** 0.5
    with torch.no_grad():
        try:
            for key, parameter in trainer.trainable.items():
                parameter.copy_(initial[key])
            rescored = {pair: tuple(trainer.score(pair).tolist()) for pair in pairs}
        finally:
            for key, parameter in trainer.trainable.items():
                parameter.copy_(trained[key])
    base_after = frozen_base_digest(model)
    reference_unchanged = reference == dict(trainer.reference_scores) == rescored
    if not changes or base_before != base_after or not reference_unchanged:
        raise RuntimeError("The LoRA update, frozen base, or frozen reference verification failed.")
    # Only create the new destination once all integrity checks have passed.
    adapter_output.mkdir(parents=True, exist_ok=False)
    if model_source is not None:
        adapter_config = model.peft_config["default"]
        adapter_config.base_model_name_or_path = MODEL
        adapter_config.revision = info["model_revision"]
    model.save_pretrained(adapter_output, safe_serialization=True)
    return {
        "before": before, "after": after, "optimizer_step": step, "optimizer_step_sec": step_seconds,
        "lora_update_l2_norm": update_norm, "changed_lora_tensors": changes,
        "trainable_parameters": schema.parameter_count, "schema_tensors": len(schema.names),
        "frozen_base_sha256_before": base_before, "frozen_base_sha256_after": base_after,
        "frozen_reference_scores_unchanged": reference_unchanged, "reference_pairs_audited": len(reference),
        "saved_dpo_adapter": str(adapter_output),
    }


def write_metrics(output: Path, results: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


def worker(args) -> None:
    import torch

    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pairs, pad_id, info = tokenizer_preflight()
    resources = system_resources()
    budget = memory_budget(info["base_parameters"], resources["total_ram_bytes"])
    blockers = resource_blockers(resources, budget)
    result = {
        **info, "milestone": "M6-B4", "status": "PARTIAL" if blockers else "READY",
        "device": "cpu", "batch_size_pairs": 1, "seed": SEED, "beta": BETA,
        "max_sequence_length": MAX_LENGTH, "planned_optimizer_steps": 1, "completed_optimizer_steps": 0,
        "resources_before_weights": resources, "memory_budget": budget,
        "resource_blockers": blockers, "model_weights_loaded": False,
    }
    if args.run and not blockers:
        result.update(run_step(pairs, pad_id, info, args.adapter_output))
        result.update(status="PASS", model_weights_loaded=True, completed_optimizer_steps=1)
    result.update(peak_process_working_set_bytes=peak_process_memory(), runtime_sec=time.perf_counter() - start)
    write_metrics(args.output, result)
    print(f"{result['status']}: {args.output}", flush=True)


def supervise(args) -> None:
    command = [sys.executable, "-B", "-m", "experiments.capture_m6b4_metrics",
               "--worker", "--run", "--output", str(args.output), "--adapter-output", str(args.adapter_output)]
    with subprocess.Popen(command) as process:
        try:
            while process.poll() is None:
                resources = system_resources()
                if resources["memory_load_pct"] >= 90 or resources["available_ram_bytes"] < GIB:
                    process.terminate()
                    process.wait()
                    if not args.output.exists():
                        write_metrics(args.output, {
                            "milestone": "M6-B4", "status": "PARTIAL", "model": MODEL,
                            "reason": "Worker terminated at the system memory safety threshold.",
                            "resources_at_abort": resources,
                        })
                    return
                time.sleep(0.2)
            if process.returncode:
                raise SystemExit(process.returncode)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Permit one step if resource checks pass.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=Path("outputs/metrics/m6b4_tinyllama_dpo.json"))
    parser.add_argument("--adapter-output", type=Path, default=Path("outputs/adapters/m6b4_tinyllama_dpo"))
    args = parser.parse_args()
    if any(path.exists() or path.resolve().is_relative_to(ADAPTER.resolve())
           for path in (args.output, args.adapter_output)):
        parser.error("Use new metrics and adapter paths outside the existing SFT adapter.")
    if args.run and not args.worker:
        supervise(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
