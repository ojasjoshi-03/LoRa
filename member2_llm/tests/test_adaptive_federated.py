import os
import pytest
import numpy as np
import torch
import flwr.common as flwr_common

from compression.adaptive_policy import AdaptiveCompressionPolicy
from compression.serializer import (
    serialize_adaptive_bundle,
    deserialize_adaptive_bundle,
    serialize_baseline_fp32,
)
from federated.parameter_utils import (
    lora_dict_to_ndarrays,
    ndarrays_to_lora_dict,
    ndarrays_to_flower_parameters,
    flower_parameters_to_ndarrays,
    ADAPTIVE_BUNDLE_TENSOR_TYPE,
    adaptive_bundle_to_flower_parameters,
    flower_parameters_to_adaptive_bundle,
)
from federated.client import LoRADeltaClient, LocalClientProxy
from federated.strategy import FedAvgLoRADelta
from federated.simulation import run_federated_simulation
from compression.extractor import extract_lora_parameters, get_lora_statistics

ADAPTER_PATH = "outputs/adapters/m2_sft_adapter"


class MockProxy:
    def __init__(self, cid: str):
        self.cid = cid


@pytest.fixture
def sample_lora_dict():
    """Generates a small deterministic synthetic LoRA dictionary with varying norms."""
    torch.manual_seed(42)
    return {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 64, dtype=torch.float32) * 2.0,
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, 8, dtype=torch.float32) * 0.1,
        "model.layers.0.self_attn.v_proj.lora_A.weight": torch.randn(8, 64, dtype=torch.float32) * 3.0,
        "model.layers.0.self_attn.v_proj.lora_B.weight": torch.randn(64, 8, dtype=torch.float32) * 0.05,
    }


def test_adaptive_flower_parameters_serde_roundtrip():
    """
    Requirement 3 & 7: Verify adaptive bundle bytes <-> Flower Parameters roundtrip.
    Ensures explicit, unambiguous tensor_type and byte preservation.
    """
    raw_payload = b"TEST_ADAPTIVE_SERIALIZED_BYTES_12345"
    flower_params = adaptive_bundle_to_flower_parameters(raw_payload)

    assert flower_params.tensor_type == ADAPTIVE_BUNDLE_TENSOR_TYPE
    assert len(flower_params.tensors) == 1
    assert flower_params.tensors[0] == raw_payload

    recovered_payload = flower_parameters_to_adaptive_bundle(flower_params)
    assert recovered_payload == raw_payload

    # Type validation
    with pytest.raises(TypeError, match="bundle_bytes must be bytes"):
        adaptive_bundle_to_flower_parameters("string_not_bytes")  # type: ignore

    with pytest.raises(TypeError, match="Expected flwr.common.Parameters"):
        flower_parameters_to_adaptive_bundle(raw_payload)  # type: ignore

    # Mismatched tensor_type
    standard_params = flwr_common.Parameters(tensors=[raw_payload], tensor_type="numpy.ndarray")
    with pytest.raises(ValueError, match="Expected parameter tensor_type 'adaptive_bundle'"):
        flower_parameters_to_adaptive_bundle(standard_params)

    # Malformed tensor length
    multi_tensor_params = flwr_common.Parameters(
        tensors=[raw_payload, raw_payload], tensor_type=ADAPTIVE_BUNDLE_TENSOR_TYPE
    )
    with pytest.raises(ValueError, match="expected exactly 1 tensor payload block"):
        flower_parameters_to_adaptive_bundle(multi_tensor_params)


def test_adaptive_roundtrip_key_order_and_shape_restoration(sample_lora_dict):
    """
    Requirement 2, 4 & 7: Test full client compression, serialization into Flower Parameters,
    server deserialization, decompression, and exact restoration of tensor keys, ordering, and shapes.
    """
    policy = AdaptiveCompressionPolicy(pruning_sparsity=0.50)
    bundle, report = policy.compress(sample_lora_dict)
    serialized_bytes = serialize_adaptive_bundle(bundle)

    # Wrap in Flower Parameters representation
    params = adaptive_bundle_to_flower_parameters(serialized_bytes)

    # Server unwraps and restores
    unpacked_bytes = flower_parameters_to_adaptive_bundle(params)
    deserialized_bundle = deserialize_adaptive_bundle(unpacked_bytes)
    reconstructed_dict = policy.decompress(deserialized_bundle)

    prescribed_order = sorted(sample_lora_dict.keys(), reverse=True)
    restored_ndarrays = []
    for k in prescribed_order:
        assert k in reconstructed_dict
        arr = reconstructed_dict[k].numpy()
        expected_shape = tuple(sample_lora_dict[k].shape)
        assert arr.shape == expected_shape
        restored_ndarrays.append(arr)

    assert len(restored_ndarrays) == len(prescribed_order)
    for arr, k in zip(restored_ndarrays, prescribed_order):
        orig_arr = sample_lora_dict[k].numpy()
        mae = float(np.mean(np.abs(arr - orig_arr)))
        assert mae < 0.1, f"Reconstruction error too high for {k}: MAE={mae}"


def test_compressed_weighted_fedavg_manual_reference():
    """
    Requirement 4 & 7: Verify weighted FedAvg with adaptive compression against
    a manually calculated reference.

    Setup:
      Client 0: n_0 = 100 examples (weight 100/400 = 0.25)
      Client 1: n_1 = 300 examples (weight 300/400 = 0.75)
      Total N = 400

    Manual Reference:
      decompressed_0 = decompress(compress(delta_0))
      decompressed_1 = decompress(compress(delta_1))
      expected_agg = 0.25 * decompressed_0 + 0.75 * decompressed_1
      expected_global = initial_global + expected_agg
    """
    keys = [
        "layer_0.lora_A.weight",
        "layer_0.lora_B.weight",
        "layer_1.lora_A.weight",
        "layer_1.lora_B.weight",
    ]
    shape_a = (8, 32)
    shape_b = (32, 8)

    rng0 = np.random.default_rng(101)
    rng1 = np.random.default_rng(202)

    delta_0_dict = {
        keys[0]: torch.from_numpy(rng0.standard_normal(shape_a).astype(np.float32) * 1.5),
        keys[1]: torch.from_numpy(rng0.standard_normal(shape_b).astype(np.float32) * 0.2),
        keys[2]: torch.from_numpy(rng0.standard_normal(shape_a).astype(np.float32) * 2.0),
        keys[3]: torch.from_numpy(rng0.standard_normal(shape_b).astype(np.float32) * 0.1),
    }

    delta_1_dict = {
        keys[0]: torch.from_numpy(rng1.standard_normal(shape_a).astype(np.float32) * 0.8),
        keys[1]: torch.from_numpy(rng1.standard_normal(shape_b).astype(np.float32) * 1.8),
        keys[2]: torch.from_numpy(rng1.standard_normal(shape_a).astype(np.float32) * 0.4),
        keys[3]: torch.from_numpy(rng1.standard_normal(shape_b).astype(np.float32) * 1.2),
    }

    policy = AdaptiveCompressionPolicy(pruning_sparsity=0.50)

    # 1. Compress both client updates
    b0, r0 = policy.compress(delta_0_dict)
    s0 = serialize_adaptive_bundle(b0)
    p0 = adaptive_bundle_to_flower_parameters(s0)

    b1, r1 = policy.compress(delta_1_dict)
    s1 = serialize_adaptive_bundle(b1)
    p1 = adaptive_bundle_to_flower_parameters(s1)

    # 2. Compute manual expected reference after decompression
    decomp_0 = policy.decompress(deserialize_adaptive_bundle(s0))
    decomp_1 = policy.decompress(deserialize_adaptive_bundle(s1))

    init_ndarrays = [
        np.full(shape_a, 1.0, dtype=np.float32),
        np.full(shape_b, 1.0, dtype=np.float32),
        np.full(shape_a, 2.0, dtype=np.float32),
        np.full(shape_b, 2.0, dtype=np.float32),
    ]

    expected_agg = []
    expected_global = []
    for i, k in enumerate(keys):
        d0 = decomp_0[k].numpy()
        d1 = decomp_1[k].numpy()
        agg = (0.25 * d0 + 0.75 * d1).astype(np.float32)
        expected_agg.append(agg)
        expected_global.append((init_ndarrays[i] + agg).astype(np.float32))

    # 3. Execute server FedAvgLoRADelta aggregation
    strategy = FedAvgLoRADelta(
        initial_ndarrays=init_ndarrays,
        parameter_keys=keys,
        min_fit_clients=2,
        min_available_clients=2,
        use_adaptive_compression=True,
    )

    fit_res_0 = flwr_common.FitRes(
        status=flwr_common.Status(flwr_common.Code.OK, "OK"),
        parameters=p0,
        num_examples=100,
        metrics={"original_payload_bytes": 1000, "compressed_payload_bytes": 250},
    )
    fit_res_1 = flwr_common.FitRes(
        status=flwr_common.Status(flwr_common.Code.OK, "OK"),
        parameters=p1,
        num_examples=300,
        metrics={"original_payload_bytes": 1000, "compressed_payload_bytes": 250},
    )

    results = [(MockProxy("c0"), fit_res_0), (MockProxy("c1"), fit_res_1)]
    updated_params, metrics = strategy.aggregate_fit(server_round=1, results=results, failures=[])

    assert updated_params is not None
    updated_ndarrays = flower_parameters_to_ndarrays(updated_params)

    # 4. Bit-for-bit check against manual reference
    for i, (actual, expected) in enumerate(zip(updated_ndarrays, expected_global)):
        np.testing.assert_allclose(
            actual, expected, atol=1e-6, err_msg=f"Tensor {keys[i]} mismatch against manual reference"
        )

    # 5. Verify round history records compression metrics
    assert len(strategy.round_history) == 1
    rh = strategy.round_history[0]
    assert rh["use_adaptive_compression"] is True
    assert rh["total_original_bytes"] == 2000
    assert rh["total_compressed_bytes"] == 500
    assert rh["compression_ratio"] == pytest.approx(4.0)


def test_backward_compatibility_when_compression_disabled():
    """
    Requirement 1, 5 & 7: Verify complete backward compatibility when adaptive
    compression is disabled (default).
    """
    keys = ["lora_a", "lora_b"]
    init_ndarrays = [np.ones((4, 4), dtype=np.float32), np.ones((4, 4), dtype=np.float32)]

    # Client without compression
    client = LoRADeltaClient(
        cid="test_client",
        num_examples=10,
        parameter_keys=keys,
        use_adaptive_compression=False,
    )
    deltas, n_ex, metrics = client.fit(init_ndarrays, config={"server_round": 1})

    assert client.last_compressed_payload is None
    assert client.last_compression_metrics is None
    assert "use_adaptive_compression" not in metrics
    assert len(deltas) == 2

    # Proxy without compression produces standard numpy.ndarray Parameters
    proxy = LocalClientProxy("test_client", client)
    ins = flwr_common.FitIns(ndarrays_to_flower_parameters(init_ndarrays), config={})
    fit_res = proxy.fit(ins, timeout=None)

    assert fit_res.parameters.tensor_type == "numpy.ndarray"
    assert len(fit_res.parameters.tensors) == 2

    # Server without compression aggregates standard ndarrays
    strategy = FedAvgLoRADelta(
        initial_ndarrays=init_ndarrays,
        parameter_keys=keys,
        min_fit_clients=1,
        min_available_clients=1,
        use_adaptive_compression=False,
    )
    results = [(MockProxy("test_client"), fit_res)]
    updated_params, s_metrics = strategy.aggregate_fit(server_round=1, results=results, failures=[])

    assert updated_params is not None
    assert strategy.round_history[0]["use_adaptive_compression"] is False
    assert "total_original_bytes" not in strategy.round_history[0]

    # Explicit configuration check: Server with compression disabled MUST REJECT adaptive_bundle
    compressed_fit_res = flwr_common.FitRes(
        status=flwr_common.Status(flwr_common.Code.OK, "OK"),
        parameters=adaptive_bundle_to_flower_parameters(b"bundle"),
        num_examples=10,
        metrics={},
    )
    with pytest.raises(ValueError, match="strategy use_adaptive_compression is False"):
        strategy.aggregate_fit(server_round=2, results=[(MockProxy("c0"), compressed_fit_res)], failures=[])


def test_malformed_payload_handling():
    """
    Requirement 7: Verify graceful and explicit error handling on malformed payloads:
    1. Unexpected tensor_type when compression expected
    2. Corrupted / truncated bytes
    3. Missing tensor keys
    4. Mismatched tensor shapes
    """
    keys = ["layer_0.weight"]
    init_ndarrays = [np.zeros((8, 16), dtype=np.float32)]
    strategy = FedAvgLoRADelta(
        initial_ndarrays=init_ndarrays,
        parameter_keys=keys,
        use_adaptive_compression=True,
    )

    # 1. Client sent uncompressed payload when server expected compressed
    uncompressed_res = flwr_common.FitRes(
        status=flwr_common.Status(flwr_common.Code.OK, "OK"),
        parameters=ndarrays_to_flower_parameters(init_ndarrays),
        num_examples=10,
        metrics={},
    )
    with pytest.raises(ValueError, match="Expected parameter tensor_type 'adaptive_bundle'"):
        strategy.aggregate_fit(server_round=1, results=[(MockProxy("c0"), uncompressed_res)], failures=[])

    # 2. Corrupted bytes
    corrupted_res = flwr_common.FitRes(
        status=flwr_common.Status(flwr_common.Code.OK, "OK"),
        parameters=adaptive_bundle_to_flower_parameters(b"GARBAGE_TRUNCATED_BYTES"),
        num_examples=10,
        metrics={},
    )
    with pytest.raises(ValueError, match="Malformed adaptive bundle deserialization"):
        strategy.aggregate_fit(server_round=1, results=[(MockProxy("c0"), corrupted_res)], failures=[])

    # 3. Missing expected key
    wrong_key_dict = {"wrong_key_name": torch.randn(8, 16)}
    policy = AdaptiveCompressionPolicy()
    b, _ = policy.compress(wrong_key_dict)
    missing_key_res = flwr_common.FitRes(
        status=flwr_common.Status(flwr_common.Code.OK, "OK"),
        parameters=adaptive_bundle_to_flower_parameters(serialize_adaptive_bundle(b)),
        num_examples=10,
        metrics={},
    )
    with pytest.raises(ValueError, match="missing tensor key 'layer_0.weight'"):
        strategy.aggregate_fit(server_round=1, results=[(MockProxy("c0"), missing_key_res)], failures=[])

    # 4. Mismatched tensor shape
    wrong_shape_dict = {"layer_0.weight": torch.randn(4, 4)}  # expected (8, 16)
    b_shape, _ = policy.compress(wrong_shape_dict)
    wrong_shape_res = flwr_common.FitRes(
        status=flwr_common.Status(flwr_common.Code.OK, "OK"),
        parameters=adaptive_bundle_to_flower_parameters(serialize_adaptive_bundle(b_shape)),
        num_examples=10,
        metrics={},
    )
    with pytest.raises(ValueError, match="Shape mismatch for tensor 'layer_0.weight'"):
        strategy.aggregate_fit(server_round=1, results=[(MockProxy("c0"), wrong_shape_res)], failures=[])


def test_synthetic_simulation_adaptive_compression():
    """
    Requirement 5 & 6: Verify 2-client, 2-round synthetic Flower simulation with
    adaptive compression enabled. Measures actual serialized byte lengths and compression ratio.
    """
    assert os.path.exists(ADAPTER_PATH), f"Adapter required at {ADAPTER_PATH}"

    res = run_federated_simulation(
        adapter_path=ADAPTER_PATH,
        num_clients=2,
        num_rounds=2,
        client_sample_counts=[60, 40],
        seed=42,
        use_adaptive_compression=True,
    )

    assert res["status"] == "PASS"
    assert res["use_adaptive_compression"] is True
    assert res["num_clients"] == 2
    assert res["num_rounds"] == 2
    assert res["num_tensors"] == 88
    assert res["total_parameters"] == 1126400
    assert res["diff_norm"] > 0.0

    # Validate compression metrics
    assert "compression_summary" in res
    summary = res["compression_summary"]
    total_orig = summary["total_original_bytes"]
    total_comp = summary["total_compressed_bytes"]
    ratio = summary["overall_compression_ratio"]

    assert total_orig > 0
    assert total_comp > 0
    assert ratio > 4.0, f"Expected compression ratio > 4.0x, got {ratio:.2f}x"

    # Per-client metrics check
    client_metrics = res["client_compression_metrics"]
    assert len(client_metrics) == 2
    for cid in ["client_0", "client_1"]:
        cm = client_metrics[cid]
        assert cm["original_payload_bytes"] == 4517120  # M3 FP32 baseline
        assert cm["compressed_payload_bytes"] < 1100000
        assert cm["compression_ratio"] > 4.0
        assert cm["high_tier_count"] == 44
        assert cm["low_tier_count"] == 44
        assert cm["total_elements"] == 1126400
        assert cm["retained_params"] == 923648
        assert pytest.approx(cm["overall_sparsity"], rel=1e-3) == 0.18


def test_client_adaptive_compression_invalid_keys():
    """
    Requirement M5-A: Verify that LoRADeltaClient raises a descriptive ValueError
    when adaptive compression is enabled but parameter_keys are unavailable or
    their count does not match the delta tensors, rather than silently substituting
    lora_tensor_{i} fallback keys. Also verifies uncompressed behavior is preserved.
    """
    init_ndarrays = [np.zeros((4, 4), dtype=np.float32), np.zeros((4, 4), dtype=np.float32)]

    # 1. Missing / unavailable parameter keys with adaptive compression enabled
    client_no_keys = LoRADeltaClient(
        cid="client_no_keys",
        num_examples=10,
        parameter_keys=None,
        use_adaptive_compression=True,
    )
    with pytest.raises(ValueError, match="requires parameter_keys for adaptive compression.*unavailable"):
        client_no_keys.fit(init_ndarrays, config={"server_round": 1})

    # Empty list of parameter keys
    client_empty_keys = LoRADeltaClient(
        cid="client_empty_keys",
        num_examples=10,
        parameter_keys=[],
        use_adaptive_compression=True,
    )
    with pytest.raises(ValueError, match="requires parameter_keys for adaptive compression.*unavailable"):
        client_empty_keys.fit(init_ndarrays, config={"server_round": 1})

    # 2. Mismatched parameter keys count (1 key provided, but 2 delta tensors)
    client_mismatched_keys = LoRADeltaClient(
        cid="client_mismatched_keys",
        num_examples=10,
        parameter_keys=["single_key"],
        use_adaptive_compression=True,
    )
    with pytest.raises(ValueError, match=r"parameter_keys count \(1\) does not match delta tensors count \(2\)"):
        client_mismatched_keys.fit(init_ndarrays, config={"server_round": 1})

    # 3. Compression requested via fit config on client with missing keys
    client_config_adaptive = LoRADeltaClient(
        cid="client_config_adaptive",
        num_examples=10,
        parameter_keys=None,
        use_adaptive_compression=False,
    )
    with pytest.raises(ValueError, match="requires parameter_keys for adaptive compression.*unavailable"):
        client_config_adaptive.fit(init_ndarrays, config={"server_round": 1, "use_adaptive_compression": True})

    # 4. Backward compatibility: when compression is disabled, client succeeds without parameter_keys
    client_disabled = LoRADeltaClient(
        cid="client_disabled",
        num_examples=10,
        parameter_keys=None,
        use_adaptive_compression=False,
    )
    deltas, num_examples, metrics = client_disabled.fit(init_ndarrays, config={"server_round": 1})
    assert len(deltas) == 2
    assert num_examples == 10
    assert "use_adaptive_compression" not in metrics
