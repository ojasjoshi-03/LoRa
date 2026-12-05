import json
import math
from pathlib import Path

import pytest
import torch

from data.preference_dataset import PreferenceDatasetManager
from training.dpo_objective import dpo_loss, response_sequence_log_probs


def test_identical_policy_and_reference_have_log_two_loss():
    chosen = torch.tensor([-2.0, -3.0])
    rejected = torch.tensor([-4.0, -1.0])
    loss, metrics = dpo_loss(chosen, rejected, chosen, rejected)
    assert loss.item() == pytest.approx(math.log(2))
    assert metrics == {
        "dpo_loss": pytest.approx(math.log(2)), "chosen_reward": 0.0,
        "rejected_reward": 0.0, "reward_margin": 0.0, "preference_accuracy": 0.0,
    }


def test_chosen_and_rejected_policy_changes_move_the_loss_in_opposite_directions():
    baseline = torch.tensor([-3.0])
    higher = torch.tensor([-2.0])
    unmodified, _ = dpo_loss(baseline, baseline, baseline, baseline)
    chosen_higher, _ = dpo_loss(higher, baseline, baseline, baseline)
    rejected_higher, _ = dpo_loss(baseline, higher, baseline, baseline)
    assert chosen_higher < unmodified < rejected_higher


def test_matches_independent_scalar_reference_and_freezes_reference_gradients():
    policy_chosen = torch.tensor([-2., -3.], requires_grad=True)
    policy_rejected = torch.tensor([-4., -1.], requires_grad=True)
    reference_chosen = torch.tensor([-3., -3.], requires_grad=True)
    reference_rejected = torch.tensor([-4., -3.], requires_grad=True)
    loss, metrics = dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta=0.2)

    expected = (math.log1p(math.exp(-0.2)) + math.log1p(math.exp(0.4))) / 2
    assert loss.item() == pytest.approx(expected, abs=1e-12)
    assert metrics["chosen_reward"] == pytest.approx(0.1)
    assert metrics["rejected_reward"] == pytest.approx(0.2)
    assert metrics["reward_margin"] == pytest.approx(-0.1)
    assert metrics["preference_accuracy"] == 0.5
    loss.backward()
    assert (policy_chosen.grad < 0).all()
    assert (policy_rejected.grad > 0).all()
    assert torch.isfinite(policy_chosen.grad).all() and torch.isfinite(policy_rejected.grad).all()
    assert reference_chosen.grad is None and reference_rejected.grad is None


def test_extreme_margins_are_stable_in_both_directions():
    policy_chosen = torch.tensor([-3.4e38, 0.0], dtype=torch.float32, requires_grad=True)
    policy_rejected = torch.tensor([0.0, -3.4e38], dtype=torch.float32, requires_grad=True)
    reference = torch.zeros(2)
    loss, metrics = dpo_loss(policy_chosen, policy_rejected, reference, reference)
    assert loss.item() == pytest.approx(abs(policy_chosen[0].item()) / 20)
    assert metrics["preference_accuracy"] == 0.5
    loss.backward()
    assert torch.isfinite(policy_chosen.grad).all() and torch.isfinite(policy_rejected.grad).all()


@pytest.mark.parametrize("beta", [0, -0.1, math.nan, math.inf, True, "0.1"])
def test_invalid_beta_is_rejected(beta):
    vector = torch.tensor([-1.0])
    with pytest.raises(ValueError, match="beta"):
        dpo_loss(vector, vector, vector, vector, beta=beta)


@pytest.mark.parametrize(
    "bad, error",
    [
        (torch.tensor(-1.0), "batch vectors"),
        (torch.empty(0), "batch vectors"),
        (torch.tensor([-1]), "batch vectors"),
        (torch.tensor([-1.0, -2.0]), "batch shape"),
        (torch.tensor([math.nan]), "finite"),
        (torch.tensor([-math.inf]), "finite"),
    ],
)
def test_malformed_dpo_vectors_are_rejected(bad, error):
    vector = torch.tensor([-1.0])
    with pytest.raises(ValueError, match=error):
        dpo_loss(vector, vector, bad, vector)


def test_shifted_response_log_probs_sum_tokens_and_ignore_prompt_padding_and_ignore_index():
    logits = torch.zeros((2, 6, 3), dtype=torch.float64)
    logits[0, 0] = torch.tensor([100., -100., 0.])
    logits[0, 1] = torch.tensor([math.log(2), 0., math.log(3)], dtype=torch.float64)
    logits[0, 2] = torch.tensor([0., math.log(2), math.log(3)], dtype=torch.float64)
    logits[1, 2] = torch.tensor([0., math.log(3), 0.], dtype=torch.float64)
    logits[1, 3] = torch.tensor([math.log(4), 0., 0.], dtype=torch.float64)
    logits.requires_grad_()
    labels = torch.tensor([[0, 1, 0, 2, -100, 99], [99, 2, 1, 1, 0, 0]])
    responses = torch.tensor([[1, 0, 1, 1, 1, 1], [1, 1, 0, 1, 1, 0]], dtype=torch.bool)
    attention = torch.tensor([[1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1]])

    actual = response_sequence_log_probs(logits, labels, response_mask=responses, attention_mask=attention)
    expected = torch.tensor([math.log(1 / 3) + math.log(1 / 2), math.log(3 / 5) + math.log(2 / 3)], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    actual.sum().backward()
    involved_positions = logits.grad.ne(0).any(dim=-1)
    assert involved_positions.tolist() == [
        [False, True, True, False, False, False], [False, False, True, True, False, False],
    ]


def test_response_log_probs_promote_half_precision_and_allow_unpadded_inputs():
    logits = torch.zeros((1, 3, 4), dtype=torch.float16, requires_grad=True)
    labels = torch.tensor([[0, 1, 2]])
    result = response_sequence_log_probs(logits, labels, response_mask=torch.tensor([[0, 1, 1]]))
    assert result.dtype == torch.float32
    assert result.item() == pytest.approx(-2 * math.log(4))
    result.sum().backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    "problem, error",
    [
        ("shape", "shape"),
        ("dtype", "torch.long"),
        ("nonfinite", "finite"),
        ("mask_shape", "shape"),
        ("nonbinary", "0/1"),
        ("empty", "at least one valid response target"),
        ("empty_in_one_row", "at least one valid response target"),
        ("ignored", "at least one valid response target"),
        ("padding_only", "at least one valid response target"),
        ("vocabulary", "within the vocabulary"),
    ],
)
def test_malformed_response_inputs_are_rejected(problem, error):
    logits = torch.zeros((2, 3, 4))
    labels = torch.tensor([[0, 1, 2], [0, 1, 2]])
    responses = torch.tensor([[0, 0, 1], [0, 0, 1]])
    attention = torch.ones_like(labels)
    if problem == "shape":
        logits = logits[:, 0]
    elif problem == "dtype":
        labels = labels.float()
    elif problem == "nonfinite":
        logits[0, 1, 0] = math.inf
    elif problem == "mask_shape":
        attention = attention[:, :2]
    elif problem == "nonbinary":
        responses[0, 1] = 2
    elif problem == "empty":
        responses[:] = torch.tensor([1, 0, 0])
    elif problem == "empty_in_one_row":
        responses[0] = 0
    elif problem == "ignored":
        labels[0, 2] = -100
    elif problem == "padding_only":
        attention[0, 2] = 0
    else:
        labels[0, 2] = 4
    with pytest.raises(ValueError, match=error):
        response_sequence_log_probs(logits, labels, response_mask=responses, attention_mask=attention)


def test_official_preference_subset_has_valid_distinct_train_and_test_pairs():
    subset_path = Path(__file__).resolve().parents[1] / "data/preferences/m6b2_hh_rlhf_subset.json"
    subset = json.loads(subset_path.read_text(encoding="utf-8"))
    assert (subset["dataset"], subset["subset"], subset["license"]) == ("Anthropic/hh-rlhf", "helpful-base", "MIT")
    assert subset["revision"] == "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
    assert subset["selection_seed"] == 42
    train, test = (subset["splits"][name] for name in ("train", "test"))
    assert train["source_file"] == "helpful-base/train.jsonl.gz"
    assert test["source_file"] == "helpful-base/test.jsonl.gz"
    train_pairs = PreferenceDatasetManager(train["records"]).records
    test_pairs = PreferenceDatasetManager(test["records"]).records
    assert len(train_pairs) == len(train["records"]) == 20
    assert len(test_pairs) == len(test["records"]) == 5
    assert {row.prompt for row in train_pairs}.isdisjoint(row.prompt for row in test_pairs)
    assert sum(part["compressed_bytes_fetched"] for part in (train, test)) == 49_152
