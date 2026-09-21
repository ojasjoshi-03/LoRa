import os
from typing import Dict, Any, Union
import torch
from safetensors.torch import load_file

def extract_lora_parameters(adapter_path_or_dict: Union[str, Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Extracts only the trainable LoRA parameters from a saved adapter directory,
    safetensors file, or state dict.
    
    Returns:
        Dict[str, torch.Tensor]: A deterministic dictionary of named LoRA tensors,
        sorted alphabetically by parameter name, with detached CPU float32 tensors.
    """
    if isinstance(adapter_path_or_dict, dict):
        raw_dict = adapter_path_or_dict
    elif os.path.isdir(adapter_path_or_dict):
        safetensors_path = os.path.join(adapter_path_or_dict, "adapter_model.safetensors")
        bin_path = os.path.join(adapter_path_or_dict, "adapter_model.bin")
        if os.path.exists(safetensors_path):
            raw_dict = load_file(safetensors_path)
        elif os.path.exists(bin_path):
            raw_dict = torch.load(bin_path, map_location="cpu")
        else:
            raise FileNotFoundError(f"No adapter weights found in {adapter_path_or_dict}")
    elif os.path.isfile(adapter_path_or_dict):
        if adapter_path_or_dict.endswith(".safetensors"):
            raw_dict = load_file(adapter_path_or_dict)
        else:
            raw_dict = torch.load(adapter_path_or_dict, map_location="cpu")
    else:
        raise ValueError(f"Invalid adapter input: {adapter_path_or_dict}")

    lora_dict = {}
    for name, tensor in raw_dict.items():
        # Exclude any frozen base model weights if present
        # LoRA weights contain 'lora_A' or 'lora_B' (or 'lora_') in their parameter name
        if "lora_" in name.lower() or "lora" in name.lower():
            # Ensure detached, cpu, contiguous, and float32
            lora_dict[name] = tensor.detach().cpu().to(torch.float32).contiguous()

    # Deterministic alphabetical ordering by key
    sorted_lora_dict = {k: lora_dict[k] for k in sorted(lora_dict.keys())}
    return sorted_lora_dict

def get_lora_statistics(lora_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """
    Computes key structural statistics for an extracted LoRA update dictionary.
    """
    num_tensors = len(lora_dict)
    total_parameters = sum(t.numel() for t in lora_dict.values())
    raw_bytes = sum(t.numel() * t.element_size() for t in lora_dict.values())
    dtypes = sorted(list({str(t.dtype) for t in lora_dict.values()}))
    
    shapes = {k: list(t.shape) for k, t in lora_dict.items()}
    
    return {
        "num_tensors": num_tensors,
        "total_parameters": total_parameters,
        "raw_bytes": raw_bytes,
        "dtypes": dtypes,
        "shapes": shapes
    }
