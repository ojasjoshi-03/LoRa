"""Run the existing CPU codec on bounded synthetic inputs from the local API."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "member2_llm"))

import torch
from compression.adaptive_policy import AdaptiveCompressionPolicy
from compression.pruning import prune_magnitude_tensor, reconstruct_pruned_tensor
from compression.serializer import deserialize_adaptive_bundle, serialize_adaptive_bundle, serialize_baseline_fp32


def main():
    torch.set_num_threads(1)
    request = json.load(sys.stdin)
    tensors = {f"T{index+1}": torch.tensor(row, dtype=torch.float32) for index, row in enumerate(request["tensors"])}
    policy = AdaptiveCompressionPolicy(request["sparsity"])
    bundle, report = policy.compress(tensors)
    wire = serialize_adaptive_bundle(bundle)
    reconstructed = policy.decompress(deserialize_adaptive_bundle(wire))
    rows = []
    for name, original in tensors.items():
        entry = bundle["tensors"][name]
        low = entry["strategy"] == "Pruned_INT8"
        if low:
            retained, mask, shape = prune_magnitude_tensor(original, sparsity=request["sparsity"])
            pruned = reconstruct_pruned_tensor(retained, mask, shape)
            quantized = reconstruct_pruned_tensor(entry["q_values"], entry["mask"], entry["shape"])
            sparsity = 1-entry["q_values"].numel()/original.numel()
        else:
            pruned, quantized, sparsity = original, entry["q_tensor"], 0.0
        rows.append({
            "name":name,"tier":entry["strategy"],"norm":entry["norm"],"scale":entry["scale"],"sparsity":sparsity,
            "max_error":float((original-reconstructed[name]).abs().max()),"original":original.tolist(),
            "pruned":pruned.tolist(),"quantized":quantized.to(torch.int32).tolist(),"reconstructed":reconstructed[name].tolist(),
        })
    print(json.dumps({"source":"synthetic_simulation","implementation":"Verified adaptive codec",
                      "fp32_bytes":len(serialize_baseline_fp32(tensors)),"adaptive_bytes":len(wire),
                      "threshold":report["threshold"],"tensors":rows}, allow_nan=False))


if __name__ == "__main__":
    main()
