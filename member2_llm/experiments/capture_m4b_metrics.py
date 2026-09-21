import json
import time
import sys
import os
sys.path.insert(0, os.path.abspath("."))
import torch
from federated.simulation import run_federated_simulation

print("Executing real local SFT federated simulation to capture exact quantitative metrics...")
t0 = time.time()
res = run_federated_simulation(
    adapter_path="outputs/adapters/m2_sft_adapter",
    num_clients=2,
    num_rounds=1,
    client_sample_counts=[5, 5],
    use_real_sft=True,
    seed=42,
)
total_time = time.time() - t0

record = {
    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],
    "num_clients": res["num_clients"],
    "num_rounds": res["num_rounds"],
    "local_steps_per_client": 1,
    "dataset_examples_per_client": res["client_sample_counts"],
    "total_examples": sum(res["client_sample_counts"]),
    "num_tensors": res["num_tensors"],
    "total_parameters": res["total_parameters"],
    "client_losses": res["client_losses"],
    "client_delta_norms": res["client_delta_norms"],
    "aggregated_delta_norm": res["round_history"][0]["delta_l2_norm"] if res["round_history"] else res["diff_norm"],
    "initial_global_norm": res["initial_norm"],
    "final_global_norm": res["final_norm"],
    "global_diff_norm": res["diff_norm"],
    "server_elapsed_sec": res["server_elapsed_sec"],
    "total_elapsed_sec": total_time,
}

print("=== REAL METRICS ===")
print(json.dumps(record, indent=2))

with open("outputs/m4b_metrics.json", "w") as f:
    json.dump(record, f, indent=2)
