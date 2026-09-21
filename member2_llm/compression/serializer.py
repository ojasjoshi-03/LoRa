import io
import json
import struct
from typing import Dict, Any, Tuple
import numpy as np
import torch
from safetensors.torch import save as safetensors_save, load as safetensors_load

def serialize_baseline_fp32(tensor_dict: Dict[str, torch.Tensor]) -> bytes:
    """
    Serializes a dictionary of float32 LoRA tensors deterministically using safetensors.
    Keys are sorted to ensure bit-level deterministic output.
    """
    sorted_dict = {k: tensor_dict[k].contiguous().to(torch.float32) for k in sorted(tensor_dict.keys())}
    return safetensors_save(sorted_dict)

def deserialize_baseline_fp32(data: bytes) -> Dict[str, torch.Tensor]:
    """
    Deserializes bytes produced by serialize_baseline_fp32 back to a tensor dictionary.
    """
    return safetensors_load(data)

def serialize_int8_bundle(
    quantized_dict: Dict[str, torch.Tensor],
    metadata: Dict[str, Any]
) -> bytes:
    """
    Serializes INT8 tensors and their scaling metadata into a compact binary representation.
    Layout:
      - 4 bytes: uint32 metadata JSON length
      - N bytes: UTF-8 encoded metadata JSON (scales, shapes, names, dtypes)
      - safetensors payload containing the INT8 tensors
    """
    sorted_q_dict = {k: quantized_dict[k].contiguous().to(torch.int8) for k in sorted(quantized_dict.keys())}
    safetensors_bytes = safetensors_save(sorted_q_dict)
    
    meta_json = json.dumps(metadata, sort_keys=True).encode("utf-8")
    header = struct.pack(">I", len(meta_json))
    
    return header + meta_json + safetensors_bytes

def deserialize_int8_bundle(data: bytes) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Deserializes binary data back into INT8 tensors and metadata dictionary.
    """
    meta_len = struct.unpack(">I", data[:4])[0]
    meta_json = data[4:4 + meta_len].decode("utf-8")
    metadata = json.loads(meta_json)
    
    safetensors_bytes = data[4 + meta_len:]
    quantized_dict = safetensors_load(safetensors_bytes)
    return quantized_dict, metadata

def serialize_pruned_bundle(pruned_bundle: Dict[str, Any]) -> bytes:
    """
    Serializes a magnitude-pruned bundle into a compact binary representation.
    Layout:
      - JSON header: tensor names, shapes, value offsets, mask offsets
      - Binary buffer: concatenated float32 non-zero values and uint8 packed bitmasks
    """
    manifest = {}
    values_buffer = io.BytesIO()
    masks_buffer = io.BytesIO()

    for name in sorted(pruned_bundle.keys()):
        item = pruned_bundle[name]
        values = item["values"].cpu().to(torch.float32).numpy()
        mask = item["mask"]  # np.ndarray uint8
        shape = item["shape"]

        val_offset = values_buffer.tell()
        values_buffer.write(values.tobytes())
        val_size = len(values)

        mask_offset = masks_buffer.tell()
        masks_buffer.write(mask.tobytes())
        mask_size = len(mask)

        manifest[name] = {
            "shape": shape,
            "val_offset": val_offset,
            "val_count": val_size,
            "mask_offset": mask_offset,
            "mask_bytes": mask_size
        }

    manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
    raw_values = values_buffer.getvalue()
    raw_masks = masks_buffer.getvalue()

    header = struct.pack(">III", len(manifest_bytes), len(raw_values), len(raw_masks))
    return header + manifest_bytes + raw_values + raw_masks

def deserialize_pruned_bundle(data: bytes) -> Dict[str, Any]:
    """
    Deserializes binary data back into a magnitude-pruned bundle.
    """
    m_len, v_len, mask_len = struct.unpack(">III", data[:12])
    offset = 12
    manifest = json.loads(data[offset:offset + m_len].decode("utf-8"))
    offset += m_len
    
    values_data = data[offset:offset + v_len]
    offset += v_len
    masks_data = data[offset:offset + mask_len]

    pruned_bundle = {}
    for name, info in manifest.items():
        val_start = info["val_offset"]
        val_count = info["val_count"]
        val_bytes = values_data[val_start:val_start + val_count * 4]
        values_np = np.frombuffer(val_bytes, dtype=np.float32)
        values_tensor = torch.from_numpy(values_np.copy())

        mask_start = info["mask_offset"]
        mask_bytes_count = info["mask_bytes"]
        mask_raw = masks_data[mask_start:mask_start + mask_bytes_count]
        mask_np = np.frombuffer(mask_raw, dtype=np.uint8).copy()

        pruned_bundle[name] = {
            "values": values_tensor,
            "mask": mask_np,
            "shape": info["shape"]
        }

    return pruned_bundle

def serialize_adaptive_bundle(adaptive_bundle: Dict[str, Any]) -> bytes:
    """
    Serializes an adaptive compression bundle into a compact binary representation.
    """
    meta_info = {
        "policy_info": adaptive_bundle["policy_info"],
        "tensors": {}
    }
    
    int8_tensors = {}
    pruned_entries = {}

    for name, entry in adaptive_bundle["tensors"].items():
        strategy = entry["strategy"]
        if strategy == "INT8":
            int8_tensors[name] = entry["q_tensor"]
            meta_info["tensors"][name] = {
                "strategy": "INT8",
                "scale": entry["scale"],
                "shape": entry["shape"],
                "norm": entry["norm"]
            }
        elif strategy.startswith("Pruned"):
            pruned_entries[name] = {
                "q_values": entry["q_values"].cpu().numpy().tobytes(),
                "scale": entry["scale"],
                "mask": entry["mask"].tobytes(),
                "shape": entry["shape"],
                "norm": entry["norm"],
                "strategy": strategy,
                "q_count": entry["q_values"].numel()
            }
            meta_info["tensors"][name] = {
                "strategy": strategy,
                "scale": entry["scale"],
                "shape": entry["shape"],
                "norm": entry["norm"],
                "q_count": entry["q_values"].numel(),
                "mask_len": len(entry["mask"])
            }

    int8_safetensors = safetensors_save(int8_tensors) if int8_tensors else b""
    
    # Pack pruned bytes
    pruned_bytes_io = io.BytesIO()
    for name in sorted(pruned_entries.keys()):
        item = pruned_entries[name]
        pruned_bytes_io.write(item["q_values"])
        pruned_bytes_io.write(item["mask"])
    raw_pruned = pruned_bytes_io.getvalue()

    meta_json = json.dumps(meta_info, sort_keys=True).encode("utf-8")
    header = struct.pack(">III", len(meta_json), len(int8_safetensors), len(raw_pruned))

    return header + meta_json + int8_safetensors + raw_pruned

def deserialize_adaptive_bundle(data: bytes) -> Dict[str, Any]:
    """
    Deserializes binary data back into an adaptive compression bundle.
    """
    m_len, s_len, p_len = struct.unpack(">III", data[:12])
    offset = 12
    meta_info = json.loads(data[offset:offset + m_len].decode("utf-8"))
    offset += m_len
    
    safetensors_bytes = data[offset:offset + s_len]
    offset += s_len
    raw_pruned = data[offset:offset + p_len]

    int8_tensors = safetensors_load(safetensors_bytes) if s_len > 0 else {}

    reconstructed_bundle = {
        "policy_info": meta_info["policy_info"],
        "tensors": {}
    }

    pruned_offset = 0
    for name in sorted(meta_info["tensors"].keys()):
        info = meta_info["tensors"][name]
        strategy = info["strategy"]
        if strategy == "INT8":
            reconstructed_bundle["tensors"][name] = {
                "strategy": "INT8",
                "q_tensor": int8_tensors[name],
                "scale": info["scale"],
                "shape": info["shape"],
                "norm": info["norm"]
            }
        else:
            q_count = info["q_count"]
            mask_len = info["mask_len"]
            
            q_val_raw = raw_pruned[pruned_offset:pruned_offset + q_count]
            pruned_offset += q_count
            mask_raw = raw_pruned[pruned_offset:pruned_offset + mask_len]
            pruned_offset += mask_len

            q_values = torch.from_numpy(np.frombuffer(q_val_raw, dtype=np.int8).copy())
            mask = np.frombuffer(mask_raw, dtype=np.uint8).copy()

            reconstructed_bundle["tensors"][name] = {
                "strategy": strategy,
                "q_values": q_values,
                "scale": info["scale"],
                "mask": mask,
                "shape": info["shape"],
                "norm": info["norm"]
            }

    return reconstructed_bundle
