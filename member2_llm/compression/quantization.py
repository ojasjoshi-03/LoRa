from typing import Dict, Tuple, Any
import torch

def quantize_int8(
    tensor_dict: Dict[str, torch.Tensor]
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Quantizes a dictionary of floating-point LoRA tensors to symmetric INT8.
    
    Formula:
        scale = max(|tensor|) / 127.0
        q = clamp(round(tensor / scale), -128, 127).to(int8)
    
    Returns:
        quantized_dict: Dictionary of INT8 torch.Tensors.
        metadata: Dictionary containing per-tensor scales, shapes, dtypes, and tensor names.
    """
    quantized_dict = {}
    scales = {}
    shapes = {}
    dtypes = {}

    for name in sorted(tensor_dict.keys()):
        tensor = tensor_dict[name].to(torch.float32)
        shapes[name] = list(tensor.shape)
        dtypes[name] = str(tensor_dict[name].dtype)
        
        max_val = float(torch.max(torch.abs(tensor)).item())
        if max_val == 0.0 or max_val < 1e-12:
            scale = 1.0
            q_tensor = torch.zeros_like(tensor, dtype=torch.int8)
        else:
            scale = max_val / 127.0
            q_tensor = torch.clamp(torch.round(tensor / scale), -128, 127).to(torch.int8)
            
        quantized_dict[name] = q_tensor
        scales[name] = scale

    metadata = {
        "scales": scales,
        "shapes": shapes,
        "dtypes": dtypes,
        "names": sorted(list(tensor_dict.keys())),
        "quant_type": "symmetric_int8"
    }

    return quantized_dict, metadata

def dequantize_int8(
    quantized_dict: Dict[str, torch.Tensor],
    metadata: Dict[str, Any]
) -> Dict[str, torch.Tensor]:
    """
    Dequantizes a dictionary of INT8 tensors back to floating point using saved metadata.
    
    Formula:
        tensor = q.to(float32) * scale
    """
    reconstructed = {}
    scales = metadata["scales"]
    
    for name in metadata["names"]:
        q_tensor = quantized_dict[name]
        scale = scales[name]
        recon_tensor = q_tensor.to(torch.float32) * scale
        reconstructed[name] = recon_tensor

    return reconstructed

def compute_reconstruction_error(
    original: Dict[str, torch.Tensor],
    reconstructed: Dict[str, torch.Tensor]
) -> Dict[str, float]:
    """
    Computes global MAE (Mean Absolute Error) and MaxAE (Maximum Absolute Error)
    between original and reconstructed tensor dictionaries.
    """
    total_abs_error = 0.0
    total_elements = 0
    max_abs_error = 0.0
    total_orig_sq = 0.0
    total_diff_sq = 0.0

    for name, orig in original.items():
        recon = reconstructed[name].to(orig.device, dtype=orig.dtype)
        diff = torch.abs(orig - recon)
        
        total_abs_error += float(torch.sum(diff).item())
        total_elements += orig.numel()
        
        current_max = float(torch.max(diff).item())
        if current_max > max_abs_error:
            max_abs_error = current_max
            
        total_orig_sq += float(torch.sum(orig ** 2).item())
        total_diff_sq += float(torch.sum(diff ** 2).item())

    mae = total_abs_error / total_elements if total_elements > 0 else 0.0
    rel_l2 = (total_diff_sq / (total_orig_sq + 1e-12)) ** 0.5

    return {
        "mae": mae,
        "max_ae": max_abs_error,
        "relative_l2": rel_l2,
        "total_elements": total_elements
    }
