import os
import pytest
import numpy as np
import torch
import flwr.common as flwr_common

from compression.extractor import extract_lora_parameters, get_lora_statistics
from federated.parameter_utils import (
    lora_dict_to_ndarrays,
    ndarrays_to_lora_dict,
    ndarrays_to_flower_parameters,
    flower_parameters_to_ndarrays,
    compute_lora_delta,
    apply_lora_delta,
    compute_weighted_delta_average,
)
from federated.strategy import FedAvgLoRADelta
from federated.client import LoRADeltaClient, LocalClientProxy
from federated.simulation import run_federated_simulation


ADAPTER_PATH = "outputs/adapters/m2_sft_adapter"


def test_tensor_numpy_roundtrip():
    """
    Test A: Verify PyTorch tensor -> NumPy -> PyTorch tensor round-trip is exact.
    Must preserve keys, shapes, float32 dtype, and CPU residence without loss.
    """
    sample_dict = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 2048, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(2048, 8, dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.lora_A.weight": torch.randn(8, 2048, dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.lora_B.weight": torch.randn(2048, 8, dtype=torch.float32),
    }

    ndarrays, sorted_keys = lora_dict_to_ndarrays(sample_dict)
    assert sorted_keys == sorted(sample_dict.keys()), "Keys must be strictly sorted"
    assert len(ndarrays) == len(sample_dict)

    reconstructed_dict = ndarrays_to_lora_dict(ndarrays, sorted_keys)

    assert set(reconstructed_dict.keys()) == set(sample_dict.keys())
    for k in sample_dict:
        orig = sample_dict[k]
        recon = reconstructed_dict[k]
        assert recon.dtype == torch.float32
        assert recon.device == torch.device("cpu")
        assert recon.shape == orig.shape
        assert torch.equal(orig, recon), f"Tensor {k} round-trip was not exact"


def test_flower_parameters_serde_roundtrip():
    """
    Verify ndarrays -> Flower Parameters -> ndarrays round trip.
    """
    ndarrays = [
        np.ones((8, 2048), dtype=np.float32) * 1.5,
        np.ones((2048, 8), dtype=np.float32) * -0.5,
    ]
    flower_params = ndarrays_to_flower_parameters(ndarrays)
    recovered = flower_parameters_to_ndarrays(flower_params)

    assert len(recovered) == len(ndarrays)
    for orig, rec in zip(ndarrays, recovered):
        assert rec.dtype == np.float32
        assert rec.shape == orig.shape
        np.testing.assert_array_equal(orig, rec)


def test_known_weighted_fedavg():
    """
    Test B: Verify known weighted FedAvg calculation with differing client sample counts.

    Setup:
      Client 0: delta = 1.0 everywhere, n_0 = 100 examples
      Client 1: delta = 5.0 everywhere, n_1 = 300 examples
      Total examples N = 400

    Expected:
      weight_0 = 100 / 400 = 0.25
      weight_1 = 300 / 400 = 0.75
      aggregated_delta = 0.25 * 1.0 + 0.75 * 5.0 = 0.25 + 3.75 = 4.0

    Initial global: 2.0 everywhere
    Updated global: 2.0 + 4.0 = 6.0 everywhere
    """
    shape_a = (8, 16)
    shape_b = (16, 8)

    delta_0 = [np.full(shape_a, 1.0, dtype=np.float32), np.full(shape_b, 1.0, dtype=np.float32)]
    delta_1 = [np.full(shape_a, 5.0, dtype=np.float32), np.full(shape_b, 5.0, dtype=np.float32)]

    client_deltas = [
        (delta_0, 100),
        (delta_1, 300),
    ]

    agg_delta = compute_weighted_delta_average(client_deltas)

    # Verify aggregated delta equals exactly 4.0
    for arr in agg_delta:
        assert arr.dtype == np.float32
        np.testing.assert_allclose(arr, 4.0, atol=1e-6)

    # Verify strategy integration with initial parameters
    init_ndarrays = [np.full(shape_a, 2.0, dtype=np.float32), np.full(shape_b, 2.0, dtype=np.float32)]
    strategy = FedAvgLoRADelta(
        initial_ndarrays=init_ndarrays,
        min_fit_clients=2,
        min_available_clients=2,
    )

    # Mock Flower ClientProxy and FitRes
    class MockProxy:
        def __init__(self, cid):
            self.cid = cid

    fit_res_0 = flwr_common.FitRes(
        status=flwr_common.Status(flwr_common.Code.OK, "OK"),
        parameters=ndarrays_to_flower_parameters(delta_0),
        num_examples=100,
        metrics={},
    )
    fit_res_1 = flwr_common.FitRes(
        status=flwr_common.Status(flwr_common.Code.OK, "OK"),
        parameters=ndarrays_to_flower_parameters(delta_1),
        num_examples=300,
        metrics={},
    )

    results = [(MockProxy("c0"), fit_res_0), (MockProxy("c1"), fit_res_1)]
    updated_params, metrics = strategy.aggregate_fit(server_round=1, results=results, failures=[])

    assert updated_params is not None
    updated_ndarrays = flower_parameters_to_ndarrays(updated_params)

    # Expected updated global = 2.0 + 4.0 = 6.0
    for arr in updated_ndarrays:
        assert arr.dtype == np.float32
        np.testing.assert_allclose(arr, 6.0, atol=1e-6)


def test_real_m3_shape_compatibility():
    """
    Test C: Verify that real M3 LoRA parameter shapes (88 tensors, 1,126,400 parameters)
    pass cleanly through the parameter serialization and delta interfaces.
    """
    assert os.path.exists(ADAPTER_PATH), f"M2-C adapter must exist at {ADAPTER_PATH}"

    real_lora = extract_lora_parameters(ADAPTER_PATH)
    stats = get_lora_statistics(real_lora)

    assert stats["num_tensors"] == 88, f"Expected 88 tensors, got {stats['num_tensors']}"
    assert stats["total_parameters"] == 1126400, f"Expected 1,126,400 parameters, got {stats['total_parameters']}"

    # 1. Convert to Flower ndarrays
    ndarrays, keys = lora_dict_to_ndarrays(real_lora)
    assert len(ndarrays) == 88
    assert len(keys) == 88

    # 2. Serialize to Flower Parameters and back
    flower_params = ndarrays_to_flower_parameters(ndarrays)
    recovered_ndarrays = flower_parameters_to_ndarrays(flower_params)

    # 3. Convert back to PyTorch LoRA dict
    reconstructed_lora = ndarrays_to_lora_dict(recovered_ndarrays, keys)
    assert len(reconstructed_lora) == 88

    # 4. Verify bit-for-bit exact reconstruction
    for k in keys:
        orig = real_lora[k]
        recon = reconstructed_lora[k]
        assert orig.shape == recon.shape
        assert torch.equal(orig, recon), f"Real M3 tensor {k} reconstruction was not exact"

    # 5. Verify delta computation with real tensors
    delta = compute_lora_delta(real_lora, real_lora)
    for k in keys:
        assert torch.all(delta[k] == 0.0), f"Delta with itself must be zero for {k}"


def test_deterministic_simulation_execution():
    """
    Test D: Verify deterministic 2-client, 2-round Flower simulation executes successfully.
    """
    # Run 1
    sim_res_1 = run_federated_simulation(
        adapter_path=ADAPTER_PATH,
        num_clients=2,
        num_rounds=2,
        client_sample_counts=[60, 40],
        seed=42,
    )

    assert sim_res_1["status"] == "PASS"
    assert sim_res_1["num_clients"] == 2
    assert sim_res_1["num_rounds"] == 2
    assert sim_res_1["num_tensors"] == 88
    assert sim_res_1["total_parameters"] == 1126400
    assert len(sim_res_1["round_history"]) == 2
    assert sim_res_1["diff_norm"] > 0.0, "Global parameters must have been updated"

    # Verify both rounds had 2 clients and 100 total examples
    for r in sim_res_1["round_history"]:
        assert r["num_clients"] == 2
        assert r["total_examples"] == 100

    # Run 2 with same seed must be bit-for-bit identical
    sim_res_2 = run_federated_simulation(
        adapter_path=ADAPTER_PATH,
        num_clients=2,
        num_rounds=2,
        client_sample_counts=[60, 40],
        seed=42,
    )

    assert sim_res_1["diff_norm"] == pytest.approx(sim_res_2["diff_norm"], rel=1e-7)
    for k in sim_res_1["sorted_keys"]:
        t1 = sim_res_1["final_lora_dict"][k]
        t2 = sim_res_2["final_lora_dict"][k]
        assert torch.equal(t1, t2), f"Deterministic simulation failed reproducibility on {k}"
