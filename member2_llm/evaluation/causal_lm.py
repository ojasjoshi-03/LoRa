import math
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from torch.nn import functional as F


def causal_loss_sum(
    logits: torch.Tensor, labels: torch.Tensor, attention_mask: torch.Tensor,
) -> tuple[float, int, int]:
    """Return summed NLL, valid next-token count, and examples with valid targets."""
    # A target needs both an attended token and an attended predecessor.
    attended = attention_mask.bool()
    targets = labels[:, 1:].masked_fill(~(attended[:, :-1] & attended[:, 1:]), -100)
    valid = targets.ne(-100)
    token_count = int(valid.sum().item())
    example_count = int(valid.any(dim=1).sum().item())
    if token_count == 0:
        return 0.0, 0, 0
    nll = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum",
    )
    return float(nll.item()), token_count, example_count


class CausalLMEvaluator:
    """Evaluate an adapter on a shared PEFT model and restore the caller's state."""

    def __init__(self, model, tokenizer, *, batch_size: int = 2, max_length: int = 128):
        if batch_size < 1 or max_length < 2:
            raise ValueError("Evaluation requires a positive batch size and a sequence length of at least two.")
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length

    @contextmanager
    def _applied_adapter(self, adapter: Mapping[str, torch.Tensor]):
        original = {
            name: tensor.detach().clone()
            for name, tensor in get_peft_model_state_dict(self.model).items()
        }
        if original.keys() != adapter.keys() or any(
            original[name].shape != tensor.shape for name, tensor in adapter.items()
        ):
            raise ValueError("Evaluation adapter does not match the model's PEFT tensor names and shapes.")
        training_modes = [(module, module.training) for module in self.model.modules()]
        with torch.no_grad():
            try:
                set_peft_model_state_dict(self.model, dict(adapter))
                self.model.eval()
                yield
            finally:
                try:
                    set_peft_model_state_dict(self.model, original)
                finally:
                    for module, training in training_modes:
                        module.training = training

    def evaluate(self, adapter: Mapping[str, torch.Tensor], examples: Sequence[str]) -> dict:
        start = time.perf_counter()
        total_nll = evaluated_tokens = evaluated_examples = 0
        device = next(self.model.parameters()).device
        with self._applied_adapter(adapter):
            for start_index in range(0, len(examples), self.batch_size):
                texts = list(examples[start_index:start_index + self.batch_size])
                inputs = self.tokenizer(
                    texts, return_tensors="pt", padding=len(texts) > 1,
                    truncation=True, max_length=self.max_length,
                )
                ids = inputs["input_ids"].to(device)
                attention = inputs["attention_mask"].to(device)
                labels = inputs.get("labels", ids).to(device)
                logits = self.model(input_ids=ids, attention_mask=attention, use_cache=False).logits
                nll, token_count, example_count = causal_loss_sum(logits, labels, attention)
                total_nll += nll
                evaluated_tokens += token_count
                evaluated_examples += example_count
        if not evaluated_tokens:
            raise ValueError("Held-out examples contain no valid next-token targets.")
        loss = total_nll / evaluated_tokens
        if not math.isfinite(loss):
            raise ValueError("Held-out validation loss is not finite.")
        return {
            "validation_loss": loss,
            "perplexity": math.exp(loss),
            "evaluated_examples": evaluated_examples,
            "evaluated_tokens": evaluated_tokens,
            "evaluation_duration_sec": time.perf_counter() - start,
        }

    def generate(
        self, adapter: Mapping[str, torch.Tensor], prompts: Sequence[str], *, max_new_tokens: int = 12,
    ) -> list[dict[str, str]]:
        responses = []
        device = next(self.model.parameters()).device
        with self._applied_adapter(adapter):
            for prompt in prompts:
                inputs = self.tokenizer(
                    prompt, return_tensors="pt", truncation=True, max_length=self.max_length,
                )
                ids = inputs["input_ids"].to(device)
                continuation = self.model.generate(
                    input_ids=ids, attention_mask=inputs["attention_mask"].to(device),
                    do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                )[0, ids.shape[1]:]
                responses.append({"prompt": prompt, "response": self.tokenizer.decode(
                    continuation, skip_special_tokens=True,
                )})
        return responses
