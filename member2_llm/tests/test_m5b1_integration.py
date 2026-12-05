import json
from pathlib import Path
from types import SimpleNamespace

import flwr.common as flwr_common
import numpy as np
import pytest
from safetensors.torch import load_file
import torch

from compression.adaptive_policy import AdaptiveCompressionPolicy
from compression.serializer import serialize_adaptive_bundle
from federated.adapter_schema import AdapterSchema
from federated.client import LoRADeltaClient
from federated.parameter_utils import adaptive_bundle_to_flower_parameters
from federated.privacy_processing import PassThroughPrivacyProcessor, process_delta_passthrough
from federated.simulation import run_federated_simulation
from federated.strategy import FedAvgLoRADelta


ADAPTER = Path(__file__).resolve().parents[1] / "outputs/adapters/m2_sft_adapter/adapter_model.safetensors"


@pytest.fixture(scope="module")
def saved_adapter():
    return load_file(ADAPTER)


@pytest.fixture
def small_state():
    return {"lora_B": torch.zeros((2, 2)), "lora_A": torch.ones((2, 2))}


def test_saved_peft_adapter_schema(saved_adapter):
    schema = AdapterSchema.from_state_dict(saved_adapter)
    reversed_state = dict(reversed(list(saved_adapter.items())))
    assert schema.to_manifest() == AdapterSchema.from_state_dict(reversed_state).to_manifest()
    assert AdapterSchema.from_manifest(json.loads(json.dumps(schema.to_manifest()))) == schema
    assert schema.version == 1
    assert len(schema.tensors) == 88
    assert schema.parameter_count == 1_126_400
    assert schema.names == tuple(sorted(saved_adapter))
    assert {entry.dtype for entry in schema.tensors} == {"float32"}
    v_projection_b = [entry for entry in schema.tensors if entry.name.endswith(".v_proj.lora_B.weight")]
    assert len(v_projection_b) == 22
    assert {entry.shape for entry in v_projection_b} == {(256, 8)}


@pytest.mark.parametrize(
    "manifest, error",
    [
        ([], "Malformed"),
        ({"version": 2, "tensors": [{"name": "a", "shape": [2], "dtype": "float32"}]}, "version"),
        ({"version": True, "tensors": [{"name": "a", "shape": [2], "dtype": "float32"}]}, "version"),
        ({"version": 1, "tensors": []}, "non-empty"),
        ({"version": 1, "tensors": {}}, "must be a list"),
        ({"version": 1, "tensors": [{"name": "a", "shape": [2]}]}, "Malformed"),
        ({"version": 1, "tensors": [{"name": "", "shape": [2], "dtype": "float32"}]}, "name"),
        ({"version": 1, "tensors": [{"name": "a", "shape": [True], "dtype": "float32"}]}, "shape"),
        ({"version": 1, "tensors": [{"name": "a", "shape": [0], "dtype": "float32"}]}, "shape"),
        ({"version": 1, "tensors": [{"name": "a", "shape": [2], "dtype": "float16"}]}, "dtype"),
    ],
)
def test_rejects_malformed_schema(manifest, error):
    with pytest.raises(ValueError, match=error):
        AdapterSchema.from_manifest(manifest)


def test_rejects_unsorted_or_duplicate_schema_entries(small_state):
    manifest = AdapterSchema.from_state_dict(small_state).to_manifest()
    first, second = manifest["tensors"]
    for entries in ([second, first], [first, first]):
        with pytest.raises(ValueError, match="unique and in lexical order"):
            AdapterSchema.from_manifest({"version": 1, "tensors": entries})


@pytest.mark.parametrize(
    "changed, error",
    [
        ({"lora_B": torch.zeros((2, 2))}, "missing=\\['lora_A'\\]"),
        ({"extra": torch.zeros((2, 2)), "lora_A": torch.ones((2, 2))}, "unexpected=\\['extra'\\]"),
        ({"lora_B": torch.zeros((1, 2)), "lora_A": torch.ones((2, 2))}, "Shape mismatch"),
        ({"lora_B": torch.zeros((2, 2), dtype=torch.float64), "lora_A": torch.ones((2, 2))}, "Invalid dtype"),
    ],
)
def test_rejects_incompatible_named_update(small_state, changed, error):
    with pytest.raises(ValueError, match=error):
        AdapterSchema.from_state_dict(small_state).validate_tensors(changed)


def test_passthrough_is_bit_exact_and_disables_protection(small_state):
    schema = AdapterSchema.from_state_dict(small_state)
    first = np.array([[-0.0, 0.25], [0.5, 1.0]], dtype=np.float32)
    arrays = [first, np.full((2, 2), -2, dtype=np.float32)]
    forwarded = process_delta_passthrough(schema, PassThroughPrivacyProcessor(), arrays, 7)
    for expected, actual in zip(arrays, forwarded):
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        assert not np.shares_memory(actual, expected)
    processor = PassThroughPrivacyProcessor()
    with pytest.raises(ValueError, match="only"):
        processor.process_update(small_state, config={"enable_dp": True})
    with pytest.raises(ValueError, match="only"):
        processor.process_update(small_state, mask={"lora_A": first})


@pytest.mark.parametrize("failure", ["reorder", "mutate", "dtype", "shape", "count"])
def test_rejects_invalid_processor_output(small_state, failure):
    schema = AdapterSchema.from_state_dict(small_state)
    arrays = [small_state[name].numpy() for name in schema.names]

    class InvalidProcessor(PassThroughPrivacyProcessor):
        def process_update(self, delta, num_examples=None, config=None, mask=None):
            result = super().process_update(delta, num_examples, config, mask)
            if failure == "reorder":
                return list(reversed(result))
            if failure == "mutate":
                result[0][0, 0] = 9
            if failure == "dtype":
                result[0] = result[0].astype(np.float64)
            if failure == "shape":
                result[0] = result[0][:1]
            if failure == "count":
                result.pop()
            return result

    with pytest.raises(ValueError):
        process_delta_passthrough(schema, InvalidProcessor(), arrays, 7)
    assert arrays[0][0, 0] == 1


def test_client_rejects_incompatible_schema_inputs(small_state):
    schema = AdapterSchema.from_state_dict(small_state)
    with pytest.raises(ValueError, match="schema order"):
        LoRADeltaClient("client", 7, parameter_keys=list(reversed(schema.names)), adapter_schema=schema)
    with pytest.raises(ValueError, match="requires an adapter schema"):
        LoRADeltaClient("client", 7, privacy_processor=PassThroughPrivacyProcessor())
    client = LoRADeltaClient("client", 7, adapter_schema=schema)
    with pytest.raises(ValueError, match="Invalid dtype"):
        client.fit([np.zeros((2, 2), dtype=np.float64)] * 2, {})


@pytest.mark.parametrize("adaptive", [False, True], ids=["fp32", "adaptive"])
def test_server_rejects_invalid_update_before_applying_it(small_state, adaptive):
    schema = AdapterSchema.from_state_dict(small_state)
    initial = [small_state[name].numpy() for name in schema.names]
    strategy = FedAvgLoRADelta(
        initial_ndarrays=initial, adapter_schema=schema, use_adaptive_compression=adaptive,
    )
    if adaptive:
        extra_tensor = {**small_state, "unexpected": torch.ones((2, 2))}
        bundle, _ = AdaptiveCompressionPolicy().compress(extra_tensor)
        payload = adaptive_bundle_to_flower_parameters(serialize_adaptive_bundle(bundle))
        error = "unexpected"
    else:
        payload = flwr_common.ndarrays_to_parameters([initial[0], initial[1].astype(np.float64)])
        error = "Invalid dtype"
    result = flwr_common.FitRes(flwr_common.Status(flwr_common.Code.OK, "OK"), payload, 7, {})
    with pytest.raises(ValueError, match=error):
        strategy.aggregate_fit(1, [(SimpleNamespace(cid="client"), result)], [])
    assert strategy.latest_aggregated_delta is None
    assert not strategy.round_history
    for actual, expected in zip(strategy.current_global_ndarrays, initial):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("adaptive", [False, True], ids=["fp32", "adaptive"])
def test_unequal_weight_flower_round_matches_independent_reference(saved_adapter, adaptive):
    processed_updates = {}

    class RecordingProcessor(PassThroughPrivacyProcessor):
        def process_update(self, delta, num_examples=None, config=None, mask=None):
            assert config == {"enable_dp": False}
            assert mask is None
            assert tuple(delta) == tuple(sorted(saved_adapter))
            processed_updates[num_examples] = delta
            return super().process_update(delta, num_examples, config, mask)

    weights = [30, 70]
    settings = dict(
        adapter_path=str(ADAPTER), num_rounds=1, client_sample_counts=weights,
        use_adaptive_compression=adaptive,
    )
    results = run_federated_simulation(**settings, privacy_processor_factory=RecordingProcessor)
    baseline = run_federated_simulation(**settings)
    assert AdapterSchema.from_manifest(results["adapter_schema"]) == AdapterSchema.from_state_dict(saved_adapter)
    assert set(processed_updates) == set(weights)
    assert results["round_history"][0]["num_clients"] == 2
    assert results["round_history"][0]["total_examples"] == 100

    if adaptive:
        policy = AdaptiveCompressionPolicy()
        processed_updates = {
            count: policy.decompress(policy.compress(delta)[0])
            for count, delta in processed_updates.items()
        }
        assert results["compression_summary"]["overall_compression_ratio"] > 4
    else:
        assert "compression_summary" not in results

    max_error = 0.0
    for name, initial in saved_adapter.items():
        weighted_sum = sum(count * processed_updates[count][name].numpy().astype(np.float64) for count in weights)
        expected = initial.numpy().astype(np.float64) + weighted_sum / sum(weights)
        actual = results["final_lora_dict"][name].numpy()
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))
        np.testing.assert_array_equal(actual, baseline["final_lora_dict"][name].numpy())
    assert max_error < 1e-7
    print(f"30/70 round (adaptive={adaptive}) maximum absolute reference error: {max_error:.9g}")
