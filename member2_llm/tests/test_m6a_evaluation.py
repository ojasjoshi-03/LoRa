import math
from types import SimpleNamespace

import pytest
import torch
from peft import get_peft_model, get_peft_model_state_dict
from transformers import LlamaConfig, LlamaForCausalLM

from data.dataset_manager import DatasetManager, load_alpaca_holdout
from data.formatters import alpaca_formatter
from evaluation.causal_lm import CausalLMEvaluator, causal_loss_sum
from federated.simulation import run_federated_simulation
from federated.strategy import FedAvgLoRADelta
from model.lora_config import create_lora_config


@pytest.fixture
def alpaca_rows(monkeypatch):
    rows = [{"instruction": f"Task {i}", "input": "", "output": f"Answer {i}"} for i in range(120)]

    def from_cache(manager):
        assert manager.dataset_name == "tatsu-lab/alpaca"
        assert manager.local_files_only
        end = int(manager.split.removeprefix("train[:").removesuffix("]"))
        return rows[:end]

    monkeypatch.setattr(DatasetManager, "load", from_cache)
    return rows


def test_alpaca_holdout_is_deterministic_and_disjoint(alpaca_rows):
    partitions, validation, indices = load_alpaca_holdout(2, 4)
    assert load_alpaca_holdout(2, 4) == (partitions, validation, indices)
    assert indices == [100, 101, 102, 103]
    assert validation == [alpaca_formatter(alpaca_rows[i])["text"] for i in indices]
    assert [text for shard in partitions for text in shard] == [
        alpaca_formatter(row)["text"] for row in alpaca_rows[:10]
    ]
    assert all(not set(shard).intersection(validation) for shard in partitions)
    with pytest.raises(ValueError, match="overlap"):
        load_alpaca_holdout(2, 4, [[validation[0]], [partitions[0][0]]])
    with pytest.raises(ValueError, match="non-empty"):
        load_alpaca_holdout(2, 4, [[], [partitions[0][0]]])


def test_causal_loss_masks_left_and_right_padding_and_ignored_labels():
    logits = torch.tensor([
        [[0., 0.], [0., 2.], [1., 0.], [0., 0.], [0., 0.]],
        [[0., 3.], [2., 0.], [0., 2.], [0., 0.], [0., 0.]],
        [[0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.]],
    ])
    # Token ID 0 is valid under attention, even though it is also used as padding.
    labels = torch.tensor([[0, 0, 1, -100, 0], [1, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
    attention = torch.tensor([[0, 1, 1, 1, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]])
    nll, tokens, examples = causal_loss_sum(logits, labels, attention)
    expected = math.log1p(math.exp(-2)) + math.log1p(math.exp(3)) + math.log1p(math.exp(2))
    assert nll == pytest.approx(expected)
    assert (tokens, examples) == (3, 2)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_causal_loss_flattened_matches_transposed_reference(batch_size):
    logits = torch.randn(batch_size, 6, 7, generator=torch.Generator().manual_seed(42))
    labels = torch.tensor([[4, 1, 2, -100, 0, 2]]).repeat(batch_size, 1)
    attention = torch.tensor([[0, 1, 1, 1, 0, 0]]).repeat(batch_size, 1)
    expected_targets = torch.tensor([[-100, 2, -100, -100, -100]]).repeat(batch_size, 1)
    expected = torch.nn.functional.cross_entropy(
        logits[:, :-1].transpose(1, 2), expected_targets, ignore_index=-100, reduction="sum",
    )
    nll, tokens, examples = causal_loss_sum(logits, labels, attention)
    assert nll == pytest.approx(expected.item())
    assert (tokens, examples) == (batch_size, batch_size)


@pytest.mark.parametrize("width", [1, 4])
def test_causal_loss_with_no_valid_targets_returns_zero(width):
    logits = torch.zeros(2, width, 3)
    labels = torch.full((2, width), -100, dtype=torch.long)
    attention = torch.ones_like(labels)
    assert causal_loss_sum(logits, labels, attention) == (0.0, 0, 0)


class TinyTokenizer:
    pad_token_id = 0

    def __call__(self, texts, *, return_tensors, truncation, max_length, padding=False):
        if isinstance(texts, str):
            texts = [texts]
        sequences = [[1] * min(max_length, len(text.split())) for text in texts]
        width = max(map(len, sequences))
        return {
            "input_ids": torch.tensor([s + [0] * (width - len(s)) for s in sequences]),
            "attention_mask": torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences]),
        }

    def decode(self, tokens, *, skip_special_tokens):
        return " ".join(map(str, tokens.tolist()))


@pytest.fixture
def tiny_model():
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=16, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=2,
    ))
    config = create_lora_config(r=2, alpha=4, dropout=0.0, target_modules=["q_proj", "v_proj"])
    return get_peft_model(model, config)


def test_evaluator_token_weights_and_restores_adapter_and_modes(tiny_model, monkeypatch):
    model = tiny_model
    model.train()
    model.get_base_model().eval()
    modes = [module.training for module in model.modules()]
    original = {name: tensor.clone() for name, tensor in get_peft_model_state_dict(model).items()}
    adapter = {name: torch.full_like(tensor, 0.25) for name, tensor in original.items()}
    adapter_before = {name: tensor.clone() for name, tensor in adapter.items()}
    examples = ["one two", "one two three four", "one two three", "one"]
    calls = []

    def forward(*, input_ids, attention_mask, use_cache):
        assert not torch.is_grad_enabled()
        assert not any(module.training for module in model.modules())
        for name, tensor in get_peft_model_state_dict(model).items():
            torch.testing.assert_close(tensor, adapter[name], atol=0, rtol=0)
        logits = torch.zeros((*input_ids.shape, 2))
        logits[:, :, 1] = attention_mask.sum(dim=1, keepdim=True)
        calls.append(input_ids.shape)
        return SimpleNamespace(logits=logits)

    monkeypatch.setattr(model, "forward", forward)
    evaluator = CausalLMEvaluator(model, TinyTokenizer(), batch_size=2)
    result = evaluator.evaluate(adapter, examples)
    expected = (
        math.log1p(math.exp(-2)) + 3 * math.log1p(math.exp(-4)) + 2 * math.log1p(math.exp(-3))
    ) / 6
    assert result["validation_loss"] == pytest.approx(expected)
    assert result["perplexity"] == pytest.approx(math.exp(expected))
    assert result["evaluated_examples"] == 3
    assert result["evaluated_tokens"] == 6
    assert result["evaluation_duration_sec"] > 0
    assert calls == [(2, 4), (2, 3)]
    with pytest.raises(ValueError, match="no valid"):
        evaluator.evaluate(adapter, ["one"])
    assert [module.training for module in model.modules()] == modes
    for name, tensor in get_peft_model_state_dict(model).items():
        torch.testing.assert_close(tensor, original[name], atol=0, rtol=0)
        torch.testing.assert_close(adapter[name], adapter_before[name], atol=0, rtol=0)


@pytest.mark.parametrize("adaptive", [False, True])
def test_flower_evaluates_initial_and_completed_global_rounds(tiny_model, alpaca_rows, monkeypatch, adaptive):
    prompts = ("same prompt",)
    aggregate_fit = FedAvgLoRADelta.aggregate_fit

    def skip_second_round(strategy, server_round, results, failures):
        if server_round == 2:
            return None, {}
        return aggregate_fit(strategy, server_round, results, failures)

    def greedy_generate(*, input_ids, attention_mask, do_sample, num_beams, max_new_tokens, pad_token_id):
        assert not torch.is_grad_enabled()
        assert not tiny_model.training
        assert not do_sample and num_beams == 1 and max_new_tokens == 12
        return torch.cat((input_ids, torch.full((1, 1), 2)), dim=1)

    monkeypatch.setattr(FedAvgLoRADelta, "aggregate_fit", skip_second_round)
    monkeypatch.setattr(tiny_model, "generate", greedy_generate)
    result = run_federated_simulation(
        num_rounds=2, adapter_path=None, use_real_sft=True, peft_model=tiny_model,
        tokenizer=TinyTokenizer(), validation_examples=3, evaluation_prompts=prompts,
        run_id="test-m6a", use_adaptive_compression=adaptive,
    )
    assert result["validation_alpaca_indices"] == [100, 101, 102]
    assert result["diff_norm"] > 0
    assert [row["round"] for row in result["evaluation_history"]] == [0, 1]
    for row in result["evaluation_history"]:
        assert row["run_id"] == "test-m6a"
        assert math.isfinite(row["validation_loss"])
        assert row["perplexity"] == pytest.approx(math.exp(row["validation_loss"]))
        assert row["evaluated_examples"] == 3
        assert row["evaluated_tokens"] > 0
    assert result["evaluation_responses"] == [
        {"round": round_number, "responses": [{"prompt": prompts[0], "response": "2"}]}
        for round_number in (0, 1)
    ]
