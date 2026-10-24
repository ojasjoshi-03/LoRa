import os
import pytest
import numpy as np
import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import get_peft_model, get_peft_model_state_dict

from model.lora_config import create_lora_config
from compression.extractor import extract_lora_parameters, get_lora_statistics
from federated.parameter_utils import lora_dict_to_ndarrays, ndarrays_to_lora_dict
from federated.client import LoRADeltaClient
from federated.simulation import run_federated_simulation
from data.dataset_manager import DatasetManager
from data.formatters import alpaca_formatter

ADAPTER_PATH = "outputs/adapters/m2_sft_adapter"


@pytest.fixture(scope="module")
def shared_model_and_data():
    """
    Module-scoped fixture to load TinyLlama-1.1B base model, tokenizer,
    and 10 Alpaca examples (5 for Client 0, 5 for Client 1) once on CPU.
    """
    with open("configs/tinyllama.yaml", "r") as f:
        config = yaml.safe_load(f)
    model_name = config["model"]["name_or_path"]
    lora_params = config["lora"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    lora_cfg = create_lora_config(
        r=lora_params["r"],
        alpha=lora_params["alpha"],
        dropout=lora_params["dropout"],
        target_modules=lora_params["target_modules"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)

    # Load 10 Alpaca examples: 5 for Client 0, 5 for Client 1
    dm = DatasetManager("tatsu-lab/alpaca", split="train[:10]")
    formatted_ds = dm.format_dataset(alpaca_formatter)
    client_0_data = [formatted_ds[i]["text"] for i in range(5)]
    client_1_data = [formatted_ds[i]["text"] for i in range(5, 10)]

    return {
        "peft_model": peft_model,
        "tokenizer": tokenizer,
        "client_0_data": client_0_data,
        "client_1_data": client_1_data,
        "local_datasets": [client_0_data, client_1_data],
    }


def test_real_tinyllama_lora_construction(shared_model_and_data):
    """
    Verification Criterion 2 & 5:
    Real TinyLlama LoRA model can be constructed, has 88 LoRA tensors,
    and exactly 1,126,400 trainable parameters matching M3 shapes.
    """
    peft_model = shared_model_and_data["peft_model"]
    lora_dict = get_peft_model_state_dict(peft_model)
    stats = get_lora_statistics(lora_dict)

    assert stats["num_tensors"] == 88, f"Expected 88 LoRA tensors, got {stats['num_tensors']}"
    assert stats["total_parameters"] == 1126400, f"Expected 1,126,400 params, got {stats['total_parameters']}"

    # Verify all trainable parameters are LoRA and base weights are frozen
    for name, param in peft_model.named_parameters():
        if param.requires_grad:
            assert "lora_" in name.lower(), f"Unexpected trainable parameter: {name}"
        else:
            assert "lora_" not in name.lower() or "base_model" in name.lower()


def test_client_receives_global_and_executes_single_sft_step(shared_model_and_data):
    """
    Verification Criteria 1, 3, 4, 5, 6:
    1. Client receives global LoRA parameters
    3. One local SFT step completes on CPU
    4. Returned update contains exactly 88 LoRA tensors
    5. Returned tensor shapes match M3
    6. Update is strictly different from zero (real gradient descent)
    """
    assert os.path.exists(ADAPTER_PATH), f"Baseline adapter must exist at {ADAPTER_PATH}"
    initial_lora = extract_lora_parameters(ADAPTER_PATH)
    initial_ndarrays, sorted_keys = lora_dict_to_ndarrays(initial_lora)

    client = LoRADeltaClient(
        cid="test_client_0",
        num_examples=5,
        parameter_keys=sorted_keys,
        use_real_sft=True,
        local_dataset=shared_model_and_data["client_0_data"],
        peft_model=shared_model_and_data["peft_model"],
        tokenizer=shared_model_and_data["tokenizer"],
        learning_rate=2e-4,
    )

    # Execute exactly 1 local SFT round
    deltas, num_examples, metrics = client.fit(
        parameters=initial_ndarrays,
        config={"server_round": 1},
    )

    # 1. Parameter key and tensor count contract
    assert len(deltas) == 88, f"Expected 88 delta tensors, got {len(deltas)}"
    assert num_examples == 5, f"Expected 5 examples, got {num_examples}"

    # 2. Shape contract matches M3 bit-for-bit
    for arr, key in zip(deltas, sorted_keys):
        expected_shape = tuple(initial_lora[key].shape)
        assert arr.shape == expected_shape, f"Shape mismatch for {key}: {arr.shape} vs {expected_shape}"
        assert arr.dtype == np.float32

    # 3. Training metrics check
    assert "loss" in metrics, "Loss metric must be present"
    assert metrics["loss"] > 0.0, f"Loss must be a positive float, got {metrics['loss']}"
    assert "delta_norm" in metrics

    # 4. Strictly non-zero update produced by real optimizer step
    delta_norm = metrics["delta_norm"]
    assert delta_norm > 0.0, "ΔLoRA norm must be strictly greater than 0"
    has_nonzero_element = any(np.any(np.abs(d) > 0.0) for d in deltas)
    assert has_nonzero_element, "Returned delta tensors must contain non-zero gradient updates"


def test_two_client_one_round_real_federated_simulation(shared_model_and_data):
    """
    Verification Criteria 7, 8, 9:
    Full federated lifecycle:
    - 2 clients
    - 1 round
    - Exactly 1 local step per client
    - 5 examples per client
    - Server aggregation completes: global[p] = global[p] + sum( (n_i / N) * delta_i[p] )
    - Confirms non-zero global update from real training
    """
    results = run_federated_simulation(
        adapter_path=ADAPTER_PATH,
        num_clients=2,
        num_rounds=1,
        client_sample_counts=[5, 5],
        use_real_sft=True,
        local_datasets=shared_model_and_data["local_datasets"],
        peft_model=shared_model_and_data["peft_model"],
        tokenizer=shared_model_and_data["tokenizer"],
    )

    assert results["status"] == "PASS"
    assert results["num_clients"] == 2
    assert results["num_rounds"] == 1
    assert results["client_sample_counts"] == [5, 5]
    assert results["num_tensors"] == 88
    assert results["total_parameters"] == 1126400

    # Verify per-client losses and non-zero deltas
    client_losses = results["client_losses"]
    client_delta_norms = results["client_delta_norms"]

    assert len(client_losses) == 2
    assert "client_0" in client_losses and "client_1" in client_losses
    assert client_losses["client_0"] > 0.0
    assert client_losses["client_1"] > 0.0

    assert len(client_delta_norms) == 2
    assert client_delta_norms["client_0"] > 0.0
    assert client_delta_norms["client_1"] > 0.0

    # Verify server aggregation
    assert len(results["round_history"]) == 1
    round_1 = results["round_history"][0]
    assert round_1["round"] == 1
    assert round_1["num_clients"] == 2
    assert round_1["total_examples"] == 10
    assert round_1["delta_l2_norm"] > 0.0

    # Verify global parameters actually changed
    assert results["diff_norm"] > 0.0
    assert results["diff_norm"] == pytest.approx(round_1["delta_l2_norm"], rel=1e-5)


def test_two_client_one_round_real_federated_simulation_with_adaptive_compression(shared_model_and_data):
    """
    Requirement 5, 6 & 7 (M5-A Real SFT Integration):
    Executes real TinyLlama local SFT with adaptive compression enabled in Flower:
    - 2 clients
    - 1 round
    - Real SFT local training step on CPU
    - Local ΔLoRA update compressed with AdaptiveCompressionPolicy (INT8 + 50% pruning)
    - Serialized into Flower Parameters (tensor_type='adaptive_bundle')
    - Transmitted to server, deserialized, decompressed, shapes restored
    - Weighted FedAvg aggregation updates global parameters
    - Validates measured transport byte lengths and >4.0x compression ratio
    """
    results = run_federated_simulation(
        adapter_path=ADAPTER_PATH,
        num_clients=2,
        num_rounds=1,
        client_sample_counts=[5, 5],
        use_real_sft=True,
        use_adaptive_compression=True,
        local_datasets=shared_model_and_data["local_datasets"],
        peft_model=shared_model_and_data["peft_model"],
        tokenizer=shared_model_and_data["tokenizer"],
    )

    assert results["status"] == "PASS"
    assert results["use_real_sft"] is True
    assert results["use_adaptive_compression"] is True
    assert results["num_clients"] == 2
    assert results["num_rounds"] == 1
    assert results["num_tensors"] == 88
    assert results["total_parameters"] == 1126400

    # Verify per-client losses and non-zero deltas
    client_losses = results["client_losses"]
    client_delta_norms = results["client_delta_norms"]
    assert len(client_losses) == 2
    assert client_losses["client_0"] > 0.0
    assert client_losses["client_1"] > 0.0
    assert client_delta_norms["client_0"] > 0.0
    assert client_delta_norms["client_1"] > 0.0

    # Verify server aggregation
    assert len(results["round_history"]) == 1
    round_1 = results["round_history"][0]
    assert round_1["round"] == 1
    assert round_1["use_adaptive_compression"] is True
    assert round_1["delta_l2_norm"] > 0.0
    assert results["diff_norm"] > 0.0

    # Verify compression summary and payload metrics
    assert "compression_summary" in results
    summary = results["compression_summary"]
    total_orig = summary["total_original_bytes"]
    total_comp = summary["total_compressed_bytes"]
    ratio = summary["overall_compression_ratio"]

    assert total_orig > 0
    assert total_comp > 0
    assert ratio > 4.0, f"Expected compression ratio > 4.0x, got {ratio:.2f}x"

    client_compression = results["client_compression_metrics"]
    for cid in ["client_0", "client_1"]:
        cm = client_compression[cid]
        assert cm["original_payload_bytes"] == 4517120
        assert cm["compressed_payload_bytes"] < 1100000
        assert cm["compression_ratio"] > 4.0
        assert cm["high_tier_count"] == 44
        assert cm["low_tier_count"] == 44
        assert pytest.approx(cm["overall_sparsity"], rel=1e-3) == 0.18
