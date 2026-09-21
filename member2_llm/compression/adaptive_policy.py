from typing import Dict, Tuple, Any, List
import numpy as np
import torch
from compression.quantization import quantize_int8, dequantize_int8
from compression.pruning import prune_magnitude_tensor, reconstruct_pruned_tensor

class AdaptiveCompressionPolicy:
    """
    Deterministic update-statistics-based adaptive compression policy.
    
    Decision Policy:
    1. Computes the Frobenius Norm ||W||_F for every LoRA update tensor.
    2. Uses the median Frobenius norm across all update tensors as the deterministic threshold.
    3. High-Impact Tensors (||W||_F >= threshold):
       - Compressed with INT8 quantization (100% density retained).
    4. Low-Impact Tensors (||W||_F < threshold):
       - Compressed with 50% magnitude pruning + INT8 quantization on retained weights.
    """
    def __init__(self, pruning_sparsity: float = 0.50):
        self.pruning_sparsity = pruning_sparsity

    def compute_statistics(self, tensor_dict: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Computes Frobenius norm for each tensor."""
        norms = {}
        for name, tensor in tensor_dict.items():
            f_norm = float(torch.norm(tensor.to(torch.float32), p="fro").item())
            norms[name] = f_norm
        return norms

    def compress(
        self,
        tensor_dict: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Executes adaptive compression based on Frobenius norm statistics.
        """
        norms = self.compute_statistics(tensor_dict)
        sorted_names = sorted(tensor_dict.keys())
        all_norm_values = [norms[n] for n in sorted_names]
        threshold = float(np.median(all_norm_values))

        compressed_bundle = {
            "policy_info": {
                "statistic": "Frobenius Norm",
                "threshold": threshold,
                "high_tier_strategy": "INT8 Quantization",
                "low_tier_strategy": f"{int(self.pruning_sparsity*100)}% Pruning + INT8 Quantization"
            },
            "tensors": {}
        }

        high_tier_count = 0
        low_tier_count = 0
        total_elements = 0
        total_retained_params = 0
        total_payload_bytes = 0
        decisions = {}

        for name in sorted_names:
            tensor = tensor_dict[name].to(torch.float32)
            norm_val = norms[name]
            numel = tensor.numel()
            total_elements += numel

            if norm_val >= threshold:
                # High-tier: Full INT8 Quantization
                q_dict, q_meta = quantize_int8({name: tensor})
                q_tensor = q_dict[name]
                scale = q_meta["scales"][name]
                
                payload_bytes = q_tensor.numel() * q_tensor.element_size()  # 1 byte per int8
                metadata_bytes = 4  # float32 scale
                
                compressed_bundle["tensors"][name] = {
                    "strategy": "INT8",
                    "q_tensor": q_tensor,
                    "scale": scale,
                    "shape": list(tensor.shape),
                    "norm": norm_val
                }
                
                total_retained_params += numel
                total_payload_bytes += (payload_bytes + metadata_bytes)
                high_tier_count += 1
                decisions[name] = "INT8"
            else:
                # Low-tier: 50% Pruning + INT8 on non-zeros
                non_zero_values, packed_mask, shape = prune_magnitude_tensor(
                    tensor, sparsity=self.pruning_sparsity
                )
                
                # Quantize non-zero values to INT8
                max_val = float(torch.max(torch.abs(non_zero_values)).item()) if non_zero_values.numel() > 0 else 0.0
                if max_val > 1e-12:
                    scale = max_val / 127.0
                    q_values = torch.clamp(torch.round(non_zero_values / scale), -128, 127).to(torch.int8)
                else:
                    scale = 1.0
                    q_values = torch.zeros_like(non_zero_values, dtype=torch.int8)
                
                payload_bytes = q_values.numel() * q_values.element_size() + packed_mask.nbytes
                metadata_bytes = 4  # float32 scale
                
                compressed_bundle["tensors"][name] = {
                    "strategy": "Pruned_INT8",
                    "q_values": q_values,
                    "scale": scale,
                    "mask": packed_mask,
                    "shape": shape,
                    "norm": norm_val
                }
                
                total_retained_params += q_values.numel()
                total_payload_bytes += (payload_bytes + metadata_bytes)
                low_tier_count += 1
                decisions[name] = f"Pruned_{int(self.pruning_sparsity*100)}_INT8"

        overall_sparsity = 1.0 - (total_retained_params / total_elements) if total_elements > 0 else 0.0

        report = {
            "statistic": "Frobenius Norm",
            "threshold": threshold,
            "min_norm": float(min(all_norm_values)),
            "max_norm": float(max(all_norm_values)),
            "high_tier_count": high_tier_count,
            "low_tier_count": low_tier_count,
            "total_elements": total_elements,
            "retained_params": total_retained_params,
            "overall_sparsity": overall_sparsity,
            "total_payload_bytes": total_payload_bytes,
            "decisions": decisions
        }

        return compressed_bundle, report

    def decompress(
        self,
        compressed_bundle: Dict[str, Any]
    ) -> Dict[str, torch.Tensor]:
        """
        Reconstructs the full floating-point tensor dictionary from the adaptive bundle.
        """
        reconstructed = {}
        for name, entry in compressed_bundle["tensors"].items():
            strategy = entry["strategy"]
            if strategy == "INT8":
                q_tensor = entry["q_tensor"]
                scale = entry["scale"]
                reconstructed[name] = q_tensor.to(torch.float32) * scale
            elif strategy == "Pruned_INT8":
                q_values = entry["q_values"]
                scale = entry["scale"]
                packed_mask = entry["mask"]
                shape = entry["shape"]
                
                dequantized_values = q_values.to(torch.float32) * scale
                reconstructed[name] = reconstruct_pruned_tensor(
                    dequantized_values, packed_mask, shape
                )
            else:
                raise ValueError(f"Unknown compression strategy: {strategy}")

        return reconstructed
