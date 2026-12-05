"""Run the CPU held-out evaluation in both Flower transport modes using cached assets."""

import os

# Hugging Face reads these settings during import.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import argparse
import json
from pathlib import Path
from uuid import uuid4

import torch

from federated.simulation import run_federated_simulation


PROMPTS = (
    "### Instruction:\nWhat is the largest planet in our solar system?\n\n### Response:\n",
    "### Instruction:\nName two common sources of renewable energy.\n\n### Response:\n",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/metrics") / f"m6a_{uuid4().hex}.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    experiment_id = uuid4().hex
    record = {
        "milestone": "M6-A",
        "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "device": "cpu",
        "dataset": "tatsu-lab/alpaca",
        "client_training_alpaca_indices": [list(range(5)), list(range(5, 10))],
        "validation_batch_size": 2,
        "validation_max_length": 128,
        "generation": {"do_sample": False, "num_beams": 1, "max_new_tokens": 12},
        "torch_seed": 42,
        "runs": [],
    }
    for adaptive in (False, True):
        mode = "adaptive" if adaptive else "fp32"
        run_id = f"{experiment_id}-{mode}"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            result = run_federated_simulation(
                num_rounds=1, use_real_sft=True, use_adaptive_compression=adaptive,
                validation_examples=4, evaluation_prompts=PROMPTS, run_id=run_id,
            )
        if [row["round"] for row in result["evaluation_history"]] != [0, 1]:
            raise RuntimeError(f"{mode} did not complete the planned evaluation rounds.")
        if result["round_history"][0]["num_clients"] != 2:
            raise RuntimeError(f"{mode} did not aggregate both clients.")
        record["runs"].append({
            "run_id": run_id,
            "mode": mode,
            "validation_alpaca_indices": result["validation_alpaca_indices"],
            "evaluation": result["evaluation_history"],
            "responses": result["evaluation_responses"],
            "adapter_shift_l2": result["diff_norm"],
            "compression": result.get("compression_summary"),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(record, output, indent=2, allow_nan=False)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
