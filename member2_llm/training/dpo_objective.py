"""Response-only log probabilities and the sigmoid DPO objective."""

import math
from numbers import Real

import torch
from torch import Tensor
from torch.nn import functional as F


_MASK_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _binary_mask(mask: Tensor, labels: Tensor, name: str) -> Tensor:
    if not isinstance(mask, Tensor) or mask.shape != labels.shape or mask.device != labels.device:
        raise ValueError(f"{name} must match the labels' shape and device.")
    if mask.dtype not in _MASK_DTYPES or not ((mask == 0) | (mask == 1)).all():
        raise ValueError(f"{name} must contain only boolean or integer 0/1 values.")
    return mask.bool()


def response_sequence_log_probs(
    logits: Tensor,
    labels: Tensor,
    *,
    response_mask: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Sum next-token response log probabilities for each sequence in a batch.

    Masks are aligned with labels, before the causal shift. Supply an attention
    mask for padded sequences. Labels equal to -100 also suppress targets.
    """
    if not isinstance(logits, Tensor) or logits.ndim != 3 or not logits.is_floating_point():
        raise ValueError("logits must be a floating-point tensor of shape [batch, sequence, vocabulary].")
    batch, length, vocabulary = logits.shape
    if batch < 1 or length < 2 or vocabulary < 1:
        raise ValueError("logits require non-empty batch/vocabulary dimensions and at least two positions.")
    if (
        not isinstance(labels, Tensor) or labels.shape != (batch, length)
        or labels.dtype != torch.long or labels.device != logits.device
    ):
        raise ValueError("labels must be a torch.long tensor of shape [batch, sequence] on the logits' device.")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must contain only finite values.")

    responses = _binary_mask(response_mask, labels, "response_mask")
    shifted_labels = labels[:, 1:]
    valid = responses[:, 1:] & shifted_labels.ne(-100)
    if attention_mask is not None:
        attended = _binary_mask(attention_mask, labels, "attention_mask")
        valid &= attended[:, :-1] & attended[:, 1:]
    if not valid.any(dim=1).all():
        raise ValueError("Every sequence must contain at least one valid response target after shifting.")
    targets = shifted_labels[valid]
    if ((targets < 0) | (targets >= vocabulary)).any():
        raise ValueError("Valid response labels must be within the vocabulary.")

    # Project only positions that contribute to the objective, using FP32 or FP64.
    predictions = logits[:, :-1][valid]
    if predictions.dtype != torch.float64:
        predictions = predictions.float()
    token_log_probs = -F.cross_entropy(predictions, targets, reduction="none")
    row_indices = valid.nonzero(as_tuple=True)[0]
    totals = token_log_probs.new_zeros(batch).index_add(0, row_indices, token_log_probs)
    if not torch.isfinite(totals).all():
        raise ValueError("Response sequence log probabilities must be finite.")
    return totals


def dpo_loss(
    policy_chosen: Tensor,
    policy_rejected: Tensor,
    reference_chosen: Tensor,
    reference_rejected: Tensor,
    *,
    beta: float = 0.1,
) -> tuple[Tensor, dict[str, float]]:
    """Return mean sigmoid DPO loss and detached batch metrics."""
    if isinstance(beta, bool) or not isinstance(beta, Real) or not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be a finite positive number.")
    inputs = (policy_chosen, policy_rejected, reference_chosen, reference_rejected)
    for values in inputs:
        if not isinstance(values, Tensor) or values.ndim != 1 or not values.numel() or not values.is_floating_point():
            raise ValueError("Log probabilities must be non-empty floating-point batch vectors.")
        if values.shape != policy_chosen.shape or values.device != policy_chosen.device:
            raise ValueError("Log probability vectors must share the same batch shape and device.")
        if not torch.isfinite(values).all():
            raise ValueError("Log probabilities must contain only finite values.")

    # These are per-pair scalars. FP64 avoids overflow when subtracting large FP32 values.
    chosen_reward = beta * (policy_chosen.double() - reference_chosen.detach().double())
    rejected_reward = beta * (policy_rejected.double() - reference_rejected.detach().double())
    margin = chosen_reward - rejected_reward
    if not torch.isfinite(margin).all():
        raise ValueError("DPO reward margins must be finite.")
    loss = F.softplus(-margin).mean()
    metrics = {
        "dpo_loss": loss.detach().item(),
        "chosen_reward": chosen_reward.detach().mean().item(),
        "rejected_reward": rejected_reward.detach().mean().item(),
        "reward_margin": margin.detach().mean().item(),
        "preference_accuracy": margin.detach().gt(0).double().mean().item(),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("DPO loss and reward metrics must be finite.")
    return loss, metrics
