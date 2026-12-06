import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from flwr.common import Code, FitRes, Status
from peft import get_peft_model, get_peft_model_state_dict
from transformers import GPT2Config, GPT2LMHeadModel

from federated.adapter_schema import AdapterSchema
from federated.client import LoRADeltaClient
from federated.dpo_simulation import _AuditedDPOFedAvg, _array_digest, run_federated_dpo
from federated.parameter_utils import flower_parameters_to_ndarrays, ndarrays_to_flower_parameters
from model.lora_config import create_lora_config
from training.local_dpo import LocalDPOTrainer, TokenizedPreference


def test_independent_reference_accepts_known_unequal_weight_round():
    start = [np.array([10.0], dtype=np.float32)]
    strategy = _AuditedDPOFedAvg(
        initial_ndarrays=start, adapter_schema=AdapterSchema.from_state_dict({"lora": torch.zeros(1)}),
        client_counts={"a": 1, "b": 3}, reference_sha256="ref",
    )
    metrics = {"optimizer_steps": 1, "received_adapter_sha256": _array_digest(start), "reference_sha256": "ref"}
    fits = [
        (SimpleNamespace(cid=cid), FitRes(
            Status(Code.OK, ""), ndarrays_to_flower_parameters([np.array([delta], dtype=np.float32)]),
            count, metrics,
        ))
        for cid, delta, count in (("a", 2.0, 1), ("b", 6.0, 3))
    ]
    with pytest.raises(RuntimeError, match="requires every client"):
        strategy.aggregate_fit(1, fits[:1], [])
    aggregate, _ = strategy.aggregate_fit(1, fits, [])
    assert flower_parameters_to_ndarrays(aggregate)[0].item() == 15.0
    assert strategy.round_history[0]["reference_max_abs_error"] == 0.0


def test_existing_sft_dispatch_preserves_fit_contract(monkeypatch):
    client = LoRADeltaClient("sft", num_examples=5, use_real_sft=True)
    incoming = [np.array([3.0], dtype=np.float32)]
    delta = np.array([0.5], dtype=np.float32)

    def sft_stub(parameters, current_round):
        assert parameters is incoming and current_round == 2
        return [delta], 5, {"loss": 1.0}

    monkeypatch.setattr(client, "_fit_real_sft", sft_stub)
    arrays, count, metrics = client.fit(incoming, {"server_round": 2})
    np.testing.assert_array_equal(arrays[0], delta)
    assert count == 5 and metrics == {"loss": 1.0}


def test_two_real_peft_dpo_rounds_share_reference_across_transport_modes():
    torch.manual_seed(21)
    model = get_peft_model(
        GPT2LMHeadModel(GPT2Config(
            vocab_size=32, n_positions=32, n_embd=8, n_layer=1, n_head=1, eos_token_id=1,
        )),
        create_lora_config(r=2, alpha=4, target_modules=["c_attn"]),
    )
    def pair(n):
        return TokenizedPreference((2, n), (n + 1, 1), (n + 2, 1))

    train = [[pair(3), pair(5)], [pair(7), pair(9), pair(11)]]
    held_out = [pair(13)]
    initial = {key: value.detach().clone() for key, value in get_peft_model_state_dict(model).items()}
    trainer = LocalDPOTrainer(model, [*train[0], *train[1], *held_out], pad_token_id=1)
    reference = dict(trainer.reference_scores)
    frozen = {key: value.detach().clone() for key, value in model.named_parameters() if not value.requires_grad}

    with pytest.raises(ValueError, match="disjoint"):
        run_federated_dpo(trainer, initial, train, [train[0][0]], use_adaptive_compression=False)
    outcomes = [
        run_federated_dpo(trainer, initial, train, held_out, use_adaptive_compression=compressed)
        for compressed in (False, True)
    ]
    assert outcomes[0]["reference_sha256"] == outcomes[1]["reference_sha256"]
    assert outcomes[0]["initial_adapter_sha256"] == outcomes[1]["initial_adapter_sha256"]
    assert trainer.reference_scores == reference
    assert all(torch.equal(value, frozen[key]) for key, value in model.named_parameters() if key in frozen)
    assert outcomes[0]["evaluation"][0] == outcomes[1]["evaluation"][0]
    assert outcomes[0]["evaluation"][0]["dpo_loss"] == pytest.approx(math.log(2))
    for outcome in outcomes:
        assert outcome["global_update_l2_norm"] > 0 and outcome["reference_scores_unchanged"]
        assert [row["round"] for row in outcome["evaluation"]] == [0, 1, 2]
        assert outcome["rounds"][0]["global_after_sha256"] == outcome["rounds"][1]["global_before_sha256"]
        for row in outcome["rounds"]:
            assert row["num_clients"] == 2 and row["total_examples"] == 5 and row["uplink_payload_bytes"] > 0
            assert row["reference_max_abs_error"] < 1e-7
            assert all(m["optimizer_steps"] == 1 and m["lora_gradient_norm"] > 0 for m in row["client_metrics"].values())
