# M6-B3 Local DPO Results

**Status — PASS.** One optimizer step on a genuine HH-RLHF preference pair updated the cached tiny GPT-2 LoRA adapter. The frozen base and all six cached reference-score pairs passed exact equality checks.

## Setup

The run used one cached `sshleifer/tiny-gpt2` model on CPU with one PyTorch worker thread, seed 42, beta 0.1, AdamW learning rate 0.001, batch size one preference pair, and a 128-token cap per branch. The two branches of each pair are right-padded and scored together. The resource check before model loading reported 2.98 GiB free RAM at 74% memory load and 50.68 GiB free disk. The focused tests and the model run executed sequentially.

The optimizer used official Anthropic HH-RLHF helpful-base training row 58 from the M6-B2 subset. Held-out scores cover official test rows 41, 23, 45, 14, and 24. The selected train and test prompts and the tokenized pairs were disjoint.

The trainer jointly tokenizes each formatted prompt and response and requires the same prompt-token prefix for both branches. GPT-2 uses a newline-delimited assistant marker. Prompt and padding labels are ignored, while a real terminal EOS is scored once. Truncation keeps recent prompt context and response content. A truncated reply does not receive an artificial early EOS, and a pair that becomes identical after truncation is rejected.

## Measured results

Preference accuracy is the fraction of pairs with strictly positive reward margins. A zero margin is a tie and counts as zero. All pre-step margins were zero because the cached reference scores came from the initial policy.

| Split | State | DPO loss | Chosen reward | Rejected reward | Reward margin | Preference accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train (1) | Before | 0.693147181 | 0 | 0 | 0 | 0/1 (tie) |
| Train (1) | After | 0.693101405 | 2.746582e-05 | −6.408691e-05 | 9.155273e-05 | 1/1 |
| Held out (5) | Before | 0.693147181 | 0 | 0 | 0 | 0/5 (all ties) |
| Held out (5) | After | 0.693140581 | 2.952576e-05 | 1.632690e-05 | 1.319885e-05 | 3/5 |

- **Adapter evidence** — 128 trainable parameters in four LoRA tensors. All four tensors received finite gradients, with two nonzero. The gradient L2 norm was **0.0127414539**. Two tensors changed, with an adapter update L2 norm of **0.0077098664** from the initial adapter.
- **Frozen state** — the base-parameter SHA-256 digest was identical before and after training. Reapplying the initial adapter on the same base reproduced all six cached chosen/rejected reference-score pairs exactly. The trained adapter was restored after that audit.
- **Runtime** — **5.6309269 s** for capture, including **1.2190716 s** of reference precomputation and **0.1512108 s** for the optimizer step. The values and full-precision metrics are in the [JSON artifact](../outputs/metrics/m6b3_local_dpo.json).

The five held-out pairs verify scoring and numerical stability in this run. They do not establish a general preference-quality improvement.

## Tests and handoff

`34 passed, 1 warning in 41.86s` across the five M6-B3 tests and 29 M6-B2 objective and data tests. PEFT adjusted GPT-2's LoRA `fan_in_fan_out` setting for its `Conv1D` projection. The real run also reported unused cached GPT-2 attention `masked_bias` keys and completed successfully.

To reproduce from `member2_llm`, run the following against the existing cache with a fresh output path.

```powershell
.\venv\Scripts\python.exe -B -m experiments.capture_m6b3_metrics --output outputs/metrics/m6b3_recheck.json
```

Before attempting TinyLlama DPO, verify the joint-token boundaries with its actual tokenizer and confirm available memory for one CPU optimizer step. The reference-scoring method needs only a single model instance.
