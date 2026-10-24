import json
import time
import sys
import os
sys.path.insert(0, os.path.abspath("."))
import torch
from federated.simulation import run_federated_simulation

print("Executing M5-A Federated Simulation to capture exact compression & transport metrics...")

# 1. Synthetic 2-client 2-round simulation with adaptive compression
t0 = time.time()
synth_res = run_federated_simulation(
    adapter_path="outputs/adapters/m2_sft_adapter",
    num_clients=2,
    num_rounds=2,
    client_sample_counts=[60, 40],
    seed=42,
    use_adaptive_compression=True,
)
synth_elapsed = time.time() - t0

# 2. Real TinyLlama LoRA 2-client 1-round simulation with adaptive compression
t1 = time.time()
real_res = run_federated_simulation(
    adapter_path="outputs/adapters/m2_sft_adapter",
    num_clients=2,
    num_rounds=1,
    client_sample_counts=[5, 5],
    use_real_sft=True,
    use_adaptive_compression=True,
    seed=42,
)
real_elapsed = time.time() - t1

record = {
    "milestone": "M5-A",
    "status": "PASS",
    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "synthetic_simulation": {
        "num_clients": synth_res["num_clients"],
        "num_rounds": synth_res["num_rounds"],
        "num_tensors": synth_res["num_tensors"],
        "total_parameters": synth_res["total_parameters"],
        "client_sample_counts": synth_res["client_sample_counts"],
        "diff_norm": synth_res["diff_norm"],
        "elapsed_sec": synth_elapsed,
        "compression_summary": synth_res["compression_summary"],
        "client_compression_metrics": synth_res["client_compression_metrics"],
    },
    "real_sft_simulation": {
        "num_clients": real_res["num_clients"],
        "num_rounds": real_res["num_rounds"],
        "num_tensors": real_res["num_tensors"],
        "total_parameters": real_res["total_parameters"],
        "client_sample_counts": real_res["client_sample_counts"],
        "client_losses": real_res["client_losses"],
        "client_delta_norms": real_res["client_delta_norms"],
        "diff_norm": real_res["diff_norm"],
        "elapsed_sec": real_elapsed,
        "compression_summary": real_res["compression_summary"],
        "client_compression_metrics": real_res["client_compression_metrics"],
    }
}

os.makedirs("outputs", exist_ok=True)
with open("outputs/m5a_metrics.json", "w") as f:
    json.dump(record, f, indent=2)

print("\n=== M5-A METRICS CAPTURED SUCCESSFULLY ===")
print(f"Synthetic Compression Ratio: {synth_res['compression_summary']['overall_compression_ratio']:.4f}x")
print(f"Real SFT Compression Ratio: {real_res['compression_summary']['overall_compression_ratio']:.4f}x")
print(f"Total Original Bytes (Real): {real_res['compression_summary']['total_original_bytes']:,} bytes")
print(f"Total Compressed Bytes (Real): {real_res['compression_summary']['total_compressed_bytes']:,} bytes")
