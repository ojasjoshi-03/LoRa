from typing import Dict, Tuple, Any, List
import numpy as np
import torch

def prune_magnitude_tensor(
    tensor: torch.Tensor,
    sparsity: float = 0.50
) -> Tuple[torch.Tensor, np.ndarray, List[int]]:
    """
    Prunes a single tensor by setting the bottom `sparsity` fraction of elements
    (by absolute magnitude) to zero.
    
    Returns:
        non_zero_values: 1D float32 tensor of retained weights.
        packed_mask: np.ndarray (uint8) of packed bits representing non-zero positions.
        original_shape: List of original dimensions.
    """
    flat = tensor.flatten().to(torch.float32)
    total_elements = flat.numel()
    
    if total_elements == 0:
        return torch.empty(0, dtype=torch.float32), np.empty(0, dtype=np.uint8), list(tensor.shape)
    
    k = int(np.floor(total_elements * sparsity))
    abs_flat = torch.abs(flat)
    
    if k <= 0:
        mask = torch.ones_like(flat, dtype=torch.bool)
    elif k >= total_elements:
        mask = torch.zeros_like(flat, dtype=torch.bool)
    else:
        # Find the threshold at the k-th smallest element
        kth_val, _ = torch.kthvalue(abs_flat, k)
        mask = abs_flat > kth_val
        
        # If there are duplicate values causing sparsity to not exactly match,
        # adjust indices to guarantee exactly total_elements - k non-zeros
        if mask.sum().item() != (total_elements - k):
            _, sorted_indices = torch.sort(abs_flat, descending=True)
            keep_indices = sorted_indices[:(total_elements - k)]
            mask = torch.zeros_like(flat, dtype=torch.bool)
            mask[keep_indices] = True
            
    non_zero_values = flat[mask]
    
    # Pack boolean mask into bits (8 flags per byte) for compact, exact storage
    mask_np = mask.cpu().numpy()
    packed_mask = np.packbits(mask_np)
    
    return non_zero_values, packed_mask, list(tensor.shape)

def reconstruct_pruned_tensor(
    non_zero_values: torch.Tensor,
    packed_mask: np.ndarray,
    original_shape: List[int]
) -> torch.Tensor:
    """
    Reconstructs the original shaped tensor from sparse non-zero values and packed mask.
    """
    total_elements = int(np.prod(original_shape))
    if total_elements == 0:
        return torch.zeros(original_shape, dtype=torch.float32)
        
    # Unpack bitmask up to total_elements
    unpacked_mask = np.unpackbits(packed_mask)[:total_elements].astype(bool)
    mask_tensor = torch.from_numpy(unpacked_mask)
    
    reconstructed_flat = torch.zeros(total_elements, dtype=torch.float32)
    reconstructed_flat[mask_tensor] = non_zero_values.to(torch.float32)
    
    return reconstructed_flat.reshape(original_shape)

def prune_magnitude(
    tensor_dict: Dict[str, torch.Tensor],
    sparsity: float = 0.50
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Applies magnitude-based pruning across all tensors in the dictionary.
    
    Returns:
        pruned_bundle: Dictionary mapping tensor names to (non_zero_values, packed_mask, shape).
        stats: Dictionary with sparsity, parameter counts, and byte measurements.
    """
    pruned_bundle = {}
    total_elements = 0
    total_non_zero = 0
    total_value_bytes = 0
    total_mask_bytes = 0

    for name in sorted(tensor_dict.keys()):
        tensor = tensor_dict[name]
        values, packed_mask, shape = prune_magnitude_tensor(tensor, sparsity=sparsity)
        pruned_bundle[name] = {
            "values": values,
            "mask": packed_mask,
            "shape": shape
        }
        
        numel = tensor.numel()
        nnz = values.numel()
        total_elements += numel
        total_non_zero += nnz
        total_value_bytes += values.numel() * values.element_size()
        total_mask_bytes += packed_mask.nbytes

    achieved_sparsity = 1.0 - (total_non_zero / total_elements) if total_elements > 0 else 0.0

    stats = {
        "total_elements": total_elements,
        "total_non_zero": total_non_zero,
        "achieved_sparsity": achieved_sparsity,
        "value_bytes": total_value_bytes,
        "mask_bytes": total_mask_bytes,
        "total_payload_bytes": total_value_bytes + total_mask_bytes
    }

    return pruned_bundle, stats

def reconstruct_pruned(
    pruned_bundle: Dict[str, Any]
) -> Dict[str, torch.Tensor]:
    """
    Reconstructs the full tensor dictionary from the pruned bundle.
    """
    reconstructed = {}
    for name, item in pruned_bundle.items():
        reconstructed[name] = reconstruct_pruned_tensor(
            item["values"],
            item["mask"],
            item["shape"]
        )
    return reconstructed
