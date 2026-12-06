"""Run sequential FP32 and adaptive federated DPO on one cached tiny GPT-2."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from peft import get_peft_model, get_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.capture_m6b3_metrics import BETA, MAX_LENGTH, SEED, frozen_parameter_digest
from federated.dpo_data import prepare_preference_splits
from federated.adapter_schema import AdapterSchema
from federated.dpo_simulation import _array_digest, _reference_digest, run_federated_dpo
from federated.parameter_utils import lora_dict_to_ndarrays
from model.lora_config import create_lora_config
from training.local_dpo import LocalDPOTrainer


def capture(
    *, transports=(False, True), on_event=None, model_revision=None,
    expected_initial_sha256=None, expected_reference_sha256=None,
):
    torch.manual_seed(SEED)
    config = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
    model_name = config["model"]["name_or_path"]
    if model_name != "sshleifer/tiny-gpt2":
        raise ValueError("The M6-C1 CPU experiment requires cached tiny GPT-2.")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, revision=model_revision)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    partitions, held_out, split_info = prepare_preference_splits(tokenizer, seed=SEED, max_length=MAX_LENGTH, rounds=2)
    scheduled = [pair for shard in partitions for pair in shard[:2]] + held_out

    revision = model_revision or tokenizer.init_kwargs.get("_commit_hash")
    if not revision:
        from transformers.utils import cached_file

        revision = Path(cached_file(model_name, "config.json", local_files_only=True)).parent.name
    model = get_peft_model(
        AutoModelForCausalLM.from_pretrained(model_name, revision=revision, local_files_only=True, dtype=torch.float32),
        create_lora_config(**config["lora"]),
    )
    initial = {name: tensor.detach().clone() for name, tensor in get_peft_model_state_dict(model).items()}
    frozen_base = frozen_parameter_digest(model)
    trainer = LocalDPOTrainer(model, scheduled, pad_token_id=pad_id, beta=BETA)
    if expected_initial_sha256 is not None:
        arrays, _ = lora_dict_to_ndarrays(initial)
        if _array_digest(arrays) != expected_initial_sha256:
            raise ValueError("Initial LoRA does not match the pinned M6-C1 adapter identity.")
    if expected_reference_sha256 is not None and _reference_digest(trainer.reference_scores) != expected_reference_sha256:
        raise ValueError("Reference scores do not match the pinned M6-C1 identity.")
    if on_event is not None:
        on_event({"event": "prepared", "adapter_schema": AdapterSchema.from_state_dict(initial).to_manifest()})
    runs = []
    for adaptive in transports:
        run = run_federated_dpo(
            trainer, initial, partitions, held_out, use_adaptive_compression=adaptive, num_rounds=2, on_event=on_event,
        )
        run["frozen_base_sha256_after"] = frozen_parameter_digest(model)
        run["frozen_base_unchanged"] = run["frozen_base_sha256_after"] == frozen_base
        if not run["frozen_base_unchanged"]:
            raise RuntimeError("Frozen base parameters changed during federated DPO.")
        runs.append(run)
    if any(run[key] != runs[0][key] for run in runs for key in ("initial_adapter_sha256", "reference_sha256")):
        raise RuntimeError("Transport experiments did not start with the same adapter and frozen reference.")
    return {
        "milestone": "M6-C1", "status": "PASS", "model": model_name, "model_revision": revision,
        **split_info, "seed": SEED, "beta": BETA, "learning_rate": 0.001,
        "num_clients": 2, "rounds_per_mode": 2, "local_steps_per_client_round": 1,
        "batch_size_pairs": 1, "max_sequence_length": MAX_LENGTH, "device": "cpu",
        "frozen_base_sha256_before": frozen_base,
        "fp32_over_adaptive_payload_ratio": (
            runs[0]["total_uplink_payload_bytes"] / runs[1]["total_uplink_payload_bytes"]
            if transports == (False, True) else None
        ),
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/metrics/m6c1_federated_dpo.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    results = capture()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
