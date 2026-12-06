"""Linux/Colab entry point for one guarded FP32 M6-B4 optimizer step."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from experiments import capture_m6b4_metrics as local


REVISION = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"
BASE_PARAMETERS = 1_100_048_384
MODEL_FILES = (
    "config.json", "generation_config.json", "model.safetensors",
    "special_tokens_map.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
)
GIB = local.GIB


def linux_resources(
    path: Path, *, meminfo=Path("/proc/meminfo"), cgroup=Path("/sys/fs/cgroup"),
    membership=Path("/proc/self/cgroup"),
) -> dict:
    memory = {}
    for line in meminfo.read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable"):
            memory[key] = int(value.split()[0]) * 1024
    total, available = memory["MemTotal"], memory["MemAvailable"]
    groups = {(cgroup, "memory.max", "memory.current"),
              (cgroup / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes")}
    if membership.is_file():
        for entry in membership.read_text().splitlines():
            _, controllers, group = entry.split(":", 2)
            relative = Path(group.lstrip("/"))
            if ".." in relative.parts:
                continue
            for directory in (relative, *relative.parents):
                if not controllers:
                    groups.add((cgroup / directory, "memory.max", "memory.current"))
                elif "memory" in controllers.split(","):
                    groups.add((cgroup / "memory" / directory, "memory.limit_in_bytes", "memory.usage_in_bytes"))
    for group, limit_name, usage_name in groups:
        limit_path, usage_path = group / limit_name, group / usage_name
        if limit_path.is_file() and usage_path.is_file():
            limit = limit_path.read_text().strip()
            if limit.isdecimal() and 0 < int(limit) <= memory["MemTotal"]:
                total = min(total, int(limit))
                available = min(available, max(0, int(limit) - int(usage_path.read_text().strip())))
    # Integer percentage matches the Windows guard's interface.
    return {
        "total_ram_bytes": total, "available_ram_bytes": available,
        "memory_load_pct": 100 * (total - available) // total,
        "free_disk_bytes": shutil.disk_usage(path).free, "logical_cpus": os.cpu_count(),
    }


def resource_decision(
    host: dict, device: str, gpu: dict | None = None, *, extra_host_bytes: int = 0, extra_vram_bytes: int = 0,
) -> dict:
    budget = local.memory_budget(BASE_PARAMETERS, host["total_ram_bytes"])
    budget["required_available_ram_bytes"] += extra_host_bytes
    if extra_host_bytes:
        budget["federated_host_workspace_bytes"] = extra_host_bytes
    blockers = local.resource_blockers(host, budget)
    # The public checkpoint is 2.2 GB. Keep room for download staging and outputs.
    if host["free_disk_bytes"] < 5 * GIB:
        blockers.append("The cloud work directory needs at least 5 GiB of free disk.")
    required_vram = None
    if device == "cuda:0":
        required_vram = budget["fp32_weight_bytes"] + budget["extra_workspace_bytes"] + GIB + extra_vram_bytes
        if gpu is None or gpu["free_vram_bytes"] < required_vram:
            blockers.append(f"CUDA requires at least {required_vram / GIB:.2f} GiB free VRAM for this FP32 run.")
    return {
        "host": host, "gpu": gpu, "memory_budget": budget, "required_free_vram_bytes": required_vram,
        "resource_blockers": blockers,
    }


def check_optional_torchao() -> str | None:
    """Check the installed distribution without importing its optional kernels."""
    from packaging.version import InvalidVersion, Version

    try:
        installed = version("torchao")
    except PackageNotFoundError:
        return None
    try:
        compatible = Version(installed) >= Version("0.16.0")
    except InvalidVersion:
        compatible = False
    if not compatible:
        raise RuntimeError(
            f"TorchAO {installed} is incompatible with the pinned PEFT 0.20.0 integration "
            "(minimum 0.16.0). TorchAO is optional for FP32. In the Colab runtime only, "
            "run python -m pip uninstall -y torchao, then rerun the dependency check and preflight."
        )
    return installed


def checked_resources(path: Path, device: str, **workspace_budget) -> tuple[dict, dict]:
    torchao = check_optional_torchao()
    import torch
    import yaml
    from packaging.version import Version
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = yaml.safe_load(Path("configs/tinyllama.yaml").read_text(encoding="utf-8"))
    if config["model"] != {"name_or_path": local.MODEL, "dtype": "float32"}:
        raise RuntimeError("The bundled model configuration must select TinyLlama in FP32.")
    if Version(torch.__version__.split("+", 1)[0]) < Version("2.5"):
        raise RuntimeError("This Transformers release requires the runtime's PyTorch 2.5 or later.")
    if not all(hasattr(cls, "from_pretrained") for cls in (PeftModel, AutoModelForCausalLM, AutoTokenizer)):
        raise RuntimeError("The installed PEFT and Transformers model APIs are incompatible.")
    gpu = None
    if device == "cuda:0" and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        gpu = {"name": torch.cuda.get_device_name(0), "free_vram_bytes": free, "total_vram_bytes": total}
    stack = {name: version(name) for name in ("torch", "transformers", "peft", "accelerate", "huggingface-hub", "safetensors")}
    stack.update(python=sys.version.split()[0], cuda_build=torch.version.cuda, torchao=torchao)
    return resource_decision(linux_resources(path), device, gpu, **workspace_budget), stack


def download_pinned_model(model_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=local.MODEL, revision=REVISION, local_dir=model_dir,
        allow_patterns=MODEL_FILES, token=False, max_workers=1,
    )


def configure_torch(device: str) -> None:
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if device == "cuda:0":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)


def claim_attempt(run_dir: Path) -> None:
    with (run_dir / "attempt.started").open("x", encoding="utf-8") as marker:
        marker.write("One M6-B4 optimizer attempt authorized for this run directory.\n")


def export_outcome(run_dir: Path, result: dict) -> None:
    local.write_metrics(run_dir / "measured_metrics.json", result)
    lines = ["# M6-B4 Cloud Execution Report", "", f"**{result['status']}**", ""]
    if result.get("reason"):
        lines.append(result["reason"])
    if result["status"] == "PASS":
        lines.extend([
            "One measured FP32 optimizer step completed with one HH-RLHF preference pair.",
            "",
            "| Split | DPO loss before | DPO loss after | Reward margin after |",
            "| --- | ---: | ---: | ---: |",
        ])
        for split in ("train", "held_out"):
            before, after = result["before"][split], result["after"][split]
            lines.append(f"| {split} | {before['dpo_loss']:.9f} | {after['dpo_loss']:.9f} | {after['reward_margin']:.9g} |")
        lines.extend([
            "",
            f"- LoRA update L2 norm: {result['lora_update_l2_norm']:.9g}",
            f"- LoRA gradient L2 norm: {result['optimizer_step']['lora_gradient_norm']:.9g}",
            f"- Changed tensors: {result['changed_lora_tensors']} of {result['schema_tensors']}",
            f"- Trainable parameters: {result['trainable_parameters']}",
            "- The frozen base digest and initial-policy reference scores matched exactly.",
            "- The bundled adapter is the measured DPO output from this run.",
        ])
    lines.extend(["", "See `measured_metrics.json` for recorded settings and measurements."])
    with (run_dir / "experiment_report.md").open("x", encoding="utf-8") as report:
        report.write("\n".join(lines) + "\n")


def run_worker(args) -> bool:
    import resource

    result = {
        "milestone": "M6-B4-CLOUD", "model": local.MODEL, "model_revision": REVISION,
        "device": args.device, "dtype": "float32", "batch_size_pairs": 1,
        "seed": local.SEED, "beta": local.BETA, "max_sequence_length": local.MAX_LENGTH,
        "planned_optimizer_steps": 1, "completed_optimizer_steps": 0,
        "status": "FAIL", "reason": "Worker interrupted before recording a successful outcome.",
    }
    start = time.perf_counter()
    def preflight():
        decision, stack = checked_resources(args.run_dir, args.device)
        result["resources"] = decision
        result["environment"] = stack
        if decision["resource_blockers"]:
            result.update(status="PARTIAL", reason=" ".join(decision["resource_blockers"]))
            return False
        return True

    try:
        if not preflight():
            return False
        import torch

        configure_torch(args.device)
        if args.phase == "prepare":
            download_pinned_model(args.model_dir)
        pairs, pad_id, info = local.tokenizer_preflight(args.model_dir, model_revision=REVISION)
        result.update(info)
        if info["base_parameters"] != BASE_PARAMETERS:
            raise ValueError("Pinned checkpoint differs from the preflight parameter budget.")
        if not preflight():
            return False
        if args.phase == "prepare":
            result["status"] = "READY"
            result.pop("reason")
            return True
        claim_attempt(args.run_dir)
        # Once the training call starts, a failure may occur after the optimizer ran.
        result["completed_optimizer_steps"] = None
        if args.device == "cuda:0":
            torch.cuda.reset_peak_memory_stats(0)
        result.update(local.run_step(
            pairs, pad_id, info, args.run_dir / "adapter",
            model_source=args.model_dir, device=args.device,
        ))
        if args.device == "cuda:0":
            result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
            result["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
        result.update(status="PASS", completed_optimizer_steps=1)
        result.pop("reason")
        return True
    except Exception as error:
        result.update(status="FAIL", reason=f"{type(error).__name__}: {error}")
        return False
    finally:
        result["runtime_sec"] = time.perf_counter() - start
        result["peak_process_working_set_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if args.phase == "prepare":
            local.write_metrics(args.run_dir / "preflight.json", result)
        else:
            export_outcome(args.run_dir, result)
        print(f"{result.get('status', 'INCOMPLETE')}: {result.get('reason', args.run_dir)}", flush=True)


def supervise(args) -> int:
    command = [
        sys.executable, "-B", "-m", "cloud.colab_runner", "_train", "--device", args.device,
        "--model-dir", str(args.model_dir), "--run-dir", str(args.run_dir),
    ]
    def report_failure(result):
        if not (args.run_dir / "measured_metrics.json").exists():
            export_outcome(args.run_dir, result)

    return monitor_worker(command, args.run_dir, report_failure)


def monitor_worker(command, run_dir: Path, report_failure, *, outcome_name="measured_metrics.json") -> int:
    # The monitor imports no ML stack. Only the child creates a CUDA context.
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TOKENIZERS_PARALLELISM": "false",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    with subprocess.Popen(command, env=env) as child:
        try:
            while child.poll() is None:
                state = linux_resources(run_dir)
                if state["memory_load_pct"] >= 90 or state["available_ram_bytes"] < GIB:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    report_failure({
                        "status": "PARTIAL", "reason": "Worker stopped at the host memory safety threshold.",
                        "host_at_abort": state, "completed_optimizer_steps": None,
                    })
                    return 1
                time.sleep(0.5)
            if not (run_dir / outcome_name).exists():
                report_failure({
                    "status": "FAIL", "reason": f"Worker exited without measurements (exit {child.returncode}).",
                    "completed_optimizer_steps": None,
                })
                return child.returncode or 1
            return child.returncode or 0
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "_train"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Use this entry point in Colab/Linux. The Windows runner retains its own guard.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        if (args.run_dir / "preflight.json").exists():
            parser.error("Use a fresh run directory for a new preflight.")
        raise SystemExit(0 if run_worker(args) else 1)
    if any((args.run_dir / name).exists() for name in (
        "attempt.started", "measured_metrics.json", "experiment_report.md", "adapter",
    )):
        parser.error("This directory already contains a training attempt or outcome.")
    preflight = json.loads((args.run_dir / "preflight.json").read_text())
    if preflight["status"] != "READY" or preflight["device"] != args.device:
        parser.error("A READY preflight on the requested device is required.")
    raise SystemExit(supervise(args) if args.phase == "train" else (0 if run_worker(args) else 1))


if __name__ == "__main__":
    main()
