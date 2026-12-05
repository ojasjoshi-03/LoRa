"""Capture one CPU tiny GPT-2 LoRA DPO step on genuine preference pairs."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from uuid import uuid4

import torch
import yaml
from peft import get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.preference_dataset import PreferenceDatasetManager
from model.lora_config import create_lora_config
from training.local_dpo import LocalDPOTrainer, tokenize_preference


SUBSET = Path("data/preferences/m6b2_hh_rlhf_subset.json")
SEED = 42
MAX_LENGTH = 128
BETA = 0.1
LEARNING_RATE = 1e-3


def frozen_parameter_digest(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            digest.update(name.encode("utf-8"))
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def capture():
    start = time.perf_counter()
    torch.manual_seed(SEED)
    dataset = json.loads(SUBSET.read_text(encoding="utf-8"))
    train_rows = dataset["splits"]["train"]["records"]
    test_rows = dataset["splits"]["test"]["records"]
    train = PreferenceDatasetManager(train_rows).records
    held_out = PreferenceDatasetManager(test_rows).records
    if len(train) != 20 or len(held_out) != 5 or {p.prompt for p in train}.intersection(p.prompt for p in held_out):
        raise ValueError("Expected 20 training and five disjoint held-out preference pairs.")

    config = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
    model_name = config["model"]["name_or_path"]
    if model_name != "sshleifer/tiny-gpt2":
        raise ValueError("This smoke run only supports cached sshleifer/tiny-gpt2.")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    train_pair = tokenize_preference(train[0], tokenizer, max_length=MAX_LENGTH)
    test_pairs = [tokenize_preference(pair, tokenizer, max_length=MAX_LENGTH) for pair in held_out]
    if train_pair in test_pairs or len(set(test_pairs)) != len(test_pairs):
        raise ValueError("Tokenization produced duplicate training or held-out preference pairs.")
    pairs = [train_pair, *test_pairs]

    model = get_peft_model(
        AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True, dtype=torch.float32),
        create_lora_config(**config["lora"]),
    )
    reference_start = time.perf_counter()
    trainer = LocalDPOTrainer(model, pairs, pad_token_id=pad_id, beta=BETA, learning_rate=LEARNING_RATE)
    reference_duration = time.perf_counter() - reference_start
    reference_before = dict(trainer.reference_scores)
    base_before = frozen_parameter_digest(model)
    adapter_before = {name: value.detach().clone() for name, value in trainer.trainable.items()}
    before = {"train": trainer.evaluate([train_pair]), "held_out": trainer.evaluate(test_pairs)}

    step_start = time.perf_counter()
    step_metrics = trainer.step(train_pair)
    step_duration = time.perf_counter() - step_start
    after = {"train": trainer.evaluate([train_pair]), "held_out": trainer.evaluate(test_pairs)}
    adapter_after = {name: value.detach().clone() for name, value in trainer.trainable.items()}
    base_after = frozen_parameter_digest(model)
    changed = sum(not torch.equal(value, adapter_before[name]) for name, value in adapter_after.items())
    update_norm = sum(
        (value.double() - adapter_before[name].double()).square().sum().item()
        for name, value in adapter_after.items()
    ) ** 0.5

    # Audit the cache against the initial adapter on the same base, then restore the trained adapter.
    with torch.no_grad():
        try:
            for name, param in trainer.trainable.items():
                param.copy_(adapter_before[name])
            rescored = {pair: tuple(trainer.score(pair).tolist()) for pair in pairs}
        finally:
            for name, param in trainer.trainable.items():
                param.copy_(adapter_after[name])
    reference_unchanged = reference_before == dict(trainer.reference_scores) == rescored
    if not changed or base_before != base_after or not reference_unchanged:
        raise RuntimeError("The adapter update, frozen-base digest, or reference score audit failed.")

    return {
        "milestone": "M6-B3", "run_id": uuid4().hex, "model": model_name, "device": "cpu",
        "dataset_revision": dataset["revision"], "seed": SEED, "beta": BETA, "learning_rate": LEARNING_RATE,
        "batch_size_pairs": 1, "max_sequence_length": MAX_LENGTH, "optimizer_steps": 1,
        "train_source_row_index": train_rows[0]["source_row_index"],
        "held_out_source_row_indices": [row["source_row_index"] for row in test_rows],
        "train_test_prompts_disjoint": True, "train_test_tokenized_pairs_disjoint": True,
        "max_observed_sequence_length": max(len(pair.prompt) + max(len(pair.chosen), len(pair.rejected)) for pair in pairs),
        "evaluated_pairs": {"train": 1, "held_out": len(test_pairs)},
        "before": before, "after": after, "optimizer_step": step_metrics,
        "trainable_parameters": sum(value.numel() for value in adapter_after.values()),
        "trainable_lora_tensors": len(adapter_after), "changed_lora_tensors": changed,
        "lora_update_l2_norm": update_norm,
        "frozen_base_sha256_before": base_before, "frozen_base_sha256_after": base_after,
        "frozen_reference_scores_unchanged": reference_unchanged, "reference_pairs_audited": len(rescored),
        "reference_precompute_sec": reference_duration, "optimizer_step_sec": step_duration,
        "total_runtime_sec": time.perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/metrics/m6b3_local_dpo.json"))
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
