"""Local, batch-one DPO for a single PEFT causal language model."""

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType

import torch

from data.preference_dataset import PreferenceRecord, format_preference
from training.dpo_objective import dpo_loss, response_sequence_log_probs


@dataclass(frozen=True)
class TokenizedPreference:
    prompt: tuple[int, ...]
    chosen: tuple[int, ...]
    rejected: tuple[int, ...]


def tokenize_preference(record: PreferenceRecord, tokenizer, *, max_length: int = 128) -> TokenizedPreference:
    """Encode both complete branches and require the same prompt-token boundary."""
    if max_length < 3:
        raise ValueError("max_length must allow prompt, response, and EOS tokens.")
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("The tokenizer must define an EOS token.")

    if getattr(tokenizer, "chat_template", None):
        rendered = format_preference(record, tokenizer)
        prompt = rendered["prompt"]
        completions = (rendered["chosen"].rstrip(), rendered["rejected"].rstrip())
    else:
        # GPT-2 has no chat template. End the shared prefix on a newline to keep
        # the role marker separate from the first response token.
        prompt = "".join(f"{role.capitalize()}: {text}\n" for role, text in record.prompt) + "Assistant:\n"
        completions = (record.chosen, record.rejected)

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not prompt_ids:
        raise ValueError("The preference prompt produced no tokens.")
    response_ids = []
    for completion in completions:
        full_ids = tokenizer.encode(prompt + completion, add_special_tokens=False)
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError("Joint tokenization changed the prompt boundary.")
        ids = full_ids[len(prompt_ids):]
        while ids and ids[-1] == eos:
            ids.pop()
        if not ids:
            raise ValueError("A preference response produced no non-EOS tokens.")
        response_ids.append(ids + [eos])

    # Keep the recent prompt context and reserve room for response content.
    prompt_budget = max(max_length // 2, max_length - max(map(len, response_ids)))
    prompt_ids = prompt_ids[-prompt_budget:]
    response_budget = max_length - len(prompt_ids)
    chosen, rejected = (tuple(ids[:response_budget]) for ids in response_ids)
    if chosen == rejected:
        raise ValueError("Chosen and rejected responses became identical after tokenization or truncation.")
    return TokenizedPreference(tuple(prompt_ids), chosen, rejected)


def preference_batch(pair: TokenizedPreference, *, pad_token_id: int, device) -> dict[str, torch.Tensor]:
    """Right-pad the two branches of one preference pair without masking a real EOS."""
    responses = (pair.chosen, pair.rejected)
    prompt_length = len(pair.prompt)
    if not prompt_length or any(not response for response in responses):
        raise ValueError("A tokenized pair needs a prompt and both responses.")
    length = prompt_length + max(map(len, responses))
    input_ids = torch.full((2, length), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)
    for index, response in enumerate(responses):
        end = prompt_length + len(response)
        input_ids[index, :end] = torch.tensor(pair.prompt + response, device=device)
        attention_mask[index, :end] = 1
        labels[index, prompt_length:end] = input_ids[index, prompt_length:end]
    return {
        "input_ids": input_ids, "attention_mask": attention_mask,
        "labels": labels, "response_mask": labels.ne(-100),
    }


class LocalDPOTrainer:
    """Optimize LoRA with immutable initial-policy scores for a fixed set of pairs."""

    def __init__(
        self, model, pairs: Sequence[TokenizedPreference], *,
        pad_token_id: int, learning_rate: float = 1e-3, beta: float = 0.1,
    ):
        if not pairs:
            raise ValueError("At least one reference pair is required.")
        self.model = model
        self.pad_token_id = pad_token_id
        self.beta = beta
        self.trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
        if not self.trainable or any("lora_" not in name for name in self.trainable):
            raise ValueError("Only LoRA parameters may be trainable for local DPO.")
        self.device = next(iter(self.trainable.values())).device
        self.optimizer = torch.optim.AdamW(self.trainable.values(), lr=learning_rate, weight_decay=0)

        # Store ordinary Python floats from the unmodified policy before the first step.
        with torch.no_grad():
            self.reference_scores = MappingProxyType({
                pair: tuple(self.score(pair).tolist()) for pair in dict.fromkeys(pairs)
            })

    @contextmanager
    def _deterministic_mode(self):
        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            yield
        finally:
            for module, training in modes:
                module.training = training

    def score(self, pair: TokenizedPreference) -> torch.Tensor:
        """Return chosen and rejected log probabilities with dropout disabled."""
        batch = preference_batch(pair, pad_token_id=self.pad_token_id, device=self.device)
        with self._deterministic_mode():
            logits = self.model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False,
            ).logits
            return response_sequence_log_probs(
                logits, batch["labels"], response_mask=batch["response_mask"],
                attention_mask=batch["attention_mask"],
            )

    def _objective(self, pair: TokenizedPreference) -> tuple[torch.Tensor, dict[str, float]]:
        try:
            frozen_scores = self.reference_scores[pair]
        except KeyError as error:
            raise ValueError("Preference pair is missing its initial-policy reference scores.") from error
        policy = self.score(pair)
        reference = policy.new_tensor(frozen_scores)
        return dpo_loss(policy[:1], policy[1:], reference[:1], reference[1:], beta=self.beta)

    @torch.no_grad()
    def evaluate(self, pairs: Sequence[TokenizedPreference], *, include_ties: bool = False) -> dict[str, float | int]:
        if not pairs:
            raise ValueError("At least one evaluation pair is required.")
        totals: dict[str, float] = {}
        ties = 0
        for pair in pairs:
            _, metrics = self._objective(pair)
            ties += metrics["reward_margin"] == 0
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value
        result = {name: total / len(pairs) for name, total in totals.items()}
        if include_ties:
            result["tie_count"] = ties
        return result

    def step(self, pair: TokenizedPreference) -> dict[str, float | int]:
        self.optimizer.zero_grad(set_to_none=True)
        try:
            loss, metrics = self._objective(pair)
            loss.backward()
            gradients = [param.grad for param in self.trainable.values()]
            if any(grad is None or not torch.isfinite(grad).all() for grad in gradients):
                raise RuntimeError("Every trainable LoRA tensor must receive finite gradients.")
            nonzero = sum(int(torch.count_nonzero(grad).item() > 0) for grad in gradients)
            if not nonzero:
                raise RuntimeError("All LoRA gradients were zero. No optimizer step taken.")
            gradient_norm = sum(grad.detach().double().square().sum().item() for grad in gradients) ** 0.5
            self.optimizer.step()
            return {**metrics, "lora_gradient_norm": gradient_norm, "lora_tensors_with_nonzero_grad": nonzero}
        finally:
            self.optimizer.zero_grad(set_to_none=True)
