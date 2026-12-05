import math

import pytest
import torch
from peft import get_peft_model
from transformers import GPT2Config, GPT2LMHeadModel

from data.preference_dataset import PreferenceDatasetManager
from model.lora_config import create_lora_config
from training.local_dpo import LocalDPOTrainer, TokenizedPreference, preference_batch, tokenize_preference


class SyntheticTokenizer:
    eos_token_id = 1
    pad_token_id = 1
    chat_template = None

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [1 if char == "\0" else 2 + ord(char) % 29 for char in text.replace("<eos>", "\0")]


def record(prompt="Question", chosen="Yes", rejected="No"):
    return PreferenceDatasetManager([{"prompt": prompt, "chosen": chosen, "rejected": rejected}]).records[0]


def test_gpt2_fallback_joint_tokenization_masks_prompt_and_padding_but_scores_eos():
    tokenizer = SyntheticTokenizer()
    pair = tokenize_preference(record(), tokenizer)
    expected_prompt = tokenizer.encode("User: Question\nAssistant:\n", add_special_tokens=False)
    assert pair.prompt == tuple(expected_prompt)
    assert pair.chosen == (*tokenizer.encode("Yes", add_special_tokens=False), 1)
    assert pair.rejected == (*tokenizer.encode("No", add_special_tokens=False), 1)
    batch = preference_batch(pair, pad_token_id=tokenizer.pad_token_id, device="cpu")
    boundary = len(pair.prompt)
    assert (batch["labels"][:, :boundary] == -100).all()
    assert batch["labels"][:, boundary:].tolist() == [list(pair.chosen), [*pair.rejected, -100]]
    assert batch["input_ids"][1, -2:].tolist() == [1, 1]
    assert batch["attention_mask"][1, -2:].tolist() == [1, 0]
    assert batch["response_mask"][1, -2:].tolist() == [True, False]


def test_chat_template_keeps_existing_eos_without_appending_it_twice():
    class TemplateTokenizer(SyntheticTokenizer):
        chat_template = "synthetic"

        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
            assert not tokenize
            prefix = "".join(f"{turn['role']}\n{turn['content']}<eos>\n" for turn in conversation)
            return prefix + ("assistant\n" if add_generation_prompt else "")

    tokenizer = TemplateTokenizer()
    pair = tokenize_preference(record(), tokenizer)
    assert pair.chosen[-1] == pair.rejected[-1] == 1
    assert pair.chosen.count(1) == pair.rejected.count(1) == 1


def test_truncation_retains_both_responses_and_does_not_add_an_early_eos():
    tokenizer = SyntheticTokenizer()
    pair = tokenize_preference(record("Long prompt " * 50, "AAAAAAA", "BBBBBBB"), tokenizer, max_length=8)
    assert len(pair.prompt) == len(pair.chosen) == len(pair.rejected) == 4
    assert pair.chosen == tuple(tokenizer.encode("AAAA", add_special_tokens=False))
    assert pair.rejected == tuple(tokenizer.encode("BBBB", add_special_tokens=False))
    assert 1 not in pair.chosen + pair.rejected
    with pytest.raises(ValueError, match="became identical"):
        tokenize_preference(record("Long prompt " * 50, "SameAAA", "SameBBB"), tokenizer, max_length=8)
    with pytest.raises(ValueError, match="no non-EOS tokens"):
        tokenize_preference(record(chosen="<eos>"), tokenizer)
    with pytest.raises(ValueError, match="max_length"):
        tokenize_preference(record(), tokenizer, max_length=2)


def test_joint_tokenization_rejects_a_token_crossing_the_prompt_response_boundary():
    class MergingTokenizer(SyntheticTokenizer):
        def encode(self, text, *, add_special_tokens):
            return super().encode(text.replace("\nY", "Z"), add_special_tokens=add_special_tokens)

    with pytest.raises(ValueError, match="prompt boundary"):
        tokenize_preference(record(), MergingTokenizer())


def test_optimizer_updates_peft_lora_and_reference_is_immutable():
    torch.manual_seed(21)
    model = get_peft_model(
        GPT2LMHeadModel(GPT2Config(
            vocab_size=32, n_positions=32, n_embd=8, n_layer=1, n_head=1, eos_token_id=1,
        )),
        create_lora_config(r=2, alpha=4, dropout=0.05, target_modules=["c_attn"]),
    )
    model.train()
    pair = tokenize_preference(record(chosen="Completely yes", rejected="No"), SyntheticTokenizer(), max_length=24)
    frozen_base = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
    trainer = LocalDPOTrainer(model, [pair], pad_token_id=1)
    initial = {name: p.detach().clone() for name, p in trainer.trainable.items()}
    reference = trainer.reference_scores[pair]
    assert model.training
    assert trainer.evaluate([pair])["dpo_loss"] == pytest.approx(math.log(2))
    assert trainer.evaluate([pair])["preference_accuracy"] == 0.0
    with pytest.raises(TypeError):
        trainer.reference_scores[pair] = (0., 0.)

    step = trainer.step(pair)
    assert step["lora_gradient_norm"] > 0 and math.isfinite(step["lora_gradient_norm"])
    assert step["lora_tensors_with_nonzero_grad"] > 0
    assert any(not torch.equal(initial[name], param) for name, param in trainer.trainable.items())
    assert all(torch.equal(frozen_base[name], param) for name, param in model.named_parameters() if name in frozen_base)
    assert all(param.grad is None for param in model.parameters())
    assert trainer.reference_scores[pair] == reference
    assert all(math.isfinite(value) for value in trainer.evaluate([pair]).values())
    assert model.training
    with pytest.raises(ValueError, match="initial-policy"):
        trainer.step(TokenizedPreference((2,), (3,), (4,)))
    next(p for name, p in model.named_parameters() if name in frozen_base).requires_grad_(True)
    with pytest.raises(ValueError, match="Only LoRA"):
        LocalDPOTrainer(model, [pair], pad_token_id=1)
