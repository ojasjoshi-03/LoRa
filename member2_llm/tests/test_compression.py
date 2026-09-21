import os
import numpy as np
import pytest
import torch

from compression.extractor import extract_lora_parameters, get_lora_statistics
from compression.serializer import (
    serialize_baseline_fp32,
    deserialize_baseline_fp32,
    serialize_int8_bundle,
    deserialize_int8_bundle,
    serialize_pruned_bundle,
    deserialize_pruned_bundle,
    serialize_adaptive_bundle,
    deserialize_adaptive_bundle,
)
from compression.quantization import quantize_int8, dequantize_int8, compute_reconstruction_error
from compression.pruning import (
    prune_magnitude_tensor,
    reconstruct_pruned_tensor,
    prune_magnitude,
    reconstruct_pruned,
)
from compression.adaptive_policy import AdaptiveCompressionPolicy

@pytest.fixture
def sample_lora_dict():
    """Generates a synthetic LoRA dictionary for fast, isolated testing."""
    torch.manual_seed(42)
    return {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 64, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, 8, dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.lora_A.weight": torch.randn(8, 64, dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.lora_B.weight": torch.randn(64, 8, dtype=torch.float32),
    }

def test_extraction_from_real_adapter():
    adapter_path = "outputs/adapters/m2_sft_adapter"
    if not os.path.exists(adapter_path):
        pytest.skip("m2_sft_adapter not found on disk")
        
    lora_dict = extract_lora_parameters(adapter_path)
    stats = get_lora_statistics(lora_dict)
    
    assert stats["num_tensors"] == 88
    assert stats["total_parameters"] == 1126400
    assert stats["dtypes"] == ["torch.float32"]
    # Verify no base model layers were included
    for name in lora_dict.keys():
        assert "lora_" in name.lower()

def test_baseline_serialization_exact_roundtrip(sample_lora_dict):
    data_bytes = serialize_baseline_fp32(sample_lora_dict)
    assert len(data_bytes) > 0
    
    # Determinism check: serializing twice produces identical byte strings
    data_bytes_2 = serialize_baseline_fp32(sample_lora_dict)
    assert data_bytes == data_bytes_2
    
    deserialized = deserialize_baseline_fp32(data_bytes)
    assert len(deserialized) == len(sample_lora_dict)
    for k in sample_lora_dict.keys():
        assert torch.equal(sample_lora_dict[k], deserialized[k])

def test_int8_quantization_and_dequantization(sample_lora_dict):
    q_dict, metadata = quantize_int8(sample_lora_dict)
    assert len(q_dict) == len(sample_lora_dict)
    
    # Check that all quantized tensors are int8
    for name, q_tensor in q_dict.items():
        assert q_tensor.dtype == torch.int8
        assert name in metadata["scales"]
        assert metadata["scales"][name] > 0.0

    # Serialization roundtrip
    serialized = serialize_int8_bundle(q_dict, metadata)
    q_deser, meta_deser = deserialize_int8_bundle(serialized)
    
    # Dequantize
    reconstructed = dequantize_int8(q_deser, meta_deser)
    errors = compute_reconstruction_error(sample_lora_dict, reconstructed)
    
    assert errors["mae"] >= 0.0
    assert errors["max_ae"] > 0.0
    # INT8 error for standard normal should be bounded (approx < 0.05)
    assert errors["mae"] < 0.1
    for name, orig in sample_lora_dict.items():
        assert reconstructed[name].shape == orig.shape

def test_magnitude_pruning_50_percent(sample_lora_dict):
    pruned_bundle, stats = prune_magnitude(sample_lora_dict, sparsity=0.50)
    
    # Check that sparsity is exactly 50%
    assert abs(stats["achieved_sparsity"] - 0.50) < 1e-3
    assert stats["total_non_zero"] == stats["total_elements"] // 2

    # Serialization roundtrip
    serialized = serialize_pruned_bundle(pruned_bundle)
    pruned_deser = deserialize_pruned_bundle(serialized)
    
    # Reconstruction
    reconstructed = reconstruct_pruned(pruned_deser)
    for name, orig in sample_lora_dict.items():
        assert reconstructed[name].shape == orig.shape
        
    errors = compute_reconstruction_error(sample_lora_dict, reconstructed)
    assert errors["mae"] > 0.0
    assert errors["max_ae"] > 0.0

def test_adaptive_compression_policy(sample_lora_dict):
    policy = AdaptiveCompressionPolicy(pruning_sparsity=0.50)
    bundle, report = policy.compress(sample_lora_dict)
    
    assert report["high_tier_count"] + report["low_tier_count"] == len(sample_lora_dict)
    assert report["high_tier_count"] > 0
    assert report["low_tier_count"] > 0
    assert report["threshold"] > 0.0
    
    # Serialization roundtrip
    serialized = serialize_adaptive_bundle(bundle)
    deserialized_bundle = deserialize_adaptive_bundle(serialized)
    
    # Decompression
    reconstructed = policy.decompress(deserialized_bundle)
    for name, orig in sample_lora_dict.items():
        assert reconstructed[name].shape == orig.shape
        
    errors = compute_reconstruction_error(sample_lora_dict, reconstructed)
    assert errors["mae"] > 0.0
    assert errors["max_ae"] > 0.0
