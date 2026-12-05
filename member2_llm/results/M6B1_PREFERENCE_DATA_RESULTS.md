# M6-B1 Preference Dataset Preparation

**Status — PASS.** The local preference-data pipeline is ready for use with supplied records.

## Dataset availability

The local Hugging Face dataset cache contains Alpaca instruction, input, and output records. It contains no paired human-preference dataset.

For M6-B2, use the MIT-licensed Anthropic HH-RLHF `helpful-base/test.jsonl.gz` shard as a small human-feedback smoke-test pool. Only that **875 kB compressed file** is needed. The importer reads it locally with Python's standard gzip and JSON libraries. A retained-row limit of 128 is sufficient for a first run. Reserve a separate holdout if using the publisher's test shard as this project's local train-validation pool. The shard was not downloaded during M6-B1. [Anthropic dataset card](https://huggingface.co/datasets/Anthropic/hh-rlhf) · [Pinned shard and download size](https://huggingface.co/datasets/Anthropic/hh-rlhf/blob/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa/helpful-base/test.jsonl.gz)

## Dataset interface

- `PreferenceDatasetManager(rows, limit=...)` accepts records with `prompt`, `chosen`, and `rejected`. A prompt is a non-empty string or a sequence of role/content messages ending in a user turn. Each response is a non-empty string or one assistant message.
- `from_jsonl(path, source_format="anthropic_hh", skip_invalid=True, limit=128)` reads an existing local Anthropic shard. It extracts the shared prompt from the chosen and rejected transcripts and retains their final assistant responses in the original orientation. Invalid record fields fail by default or are counted and skipped when requested. Invalid JSON stops the import with its line number.
- Preprocessing preserves full pairs. It trims outer whitespace, normalizes line endings, rejects identical responses, and retains only the first occurrence of a normalized prompt and response pair, including reversed duplicates. The limit counts valid unique records. `invalid_rows` and `duplicate_rows` count the rows inspected before that limit.
- `split(validation_count=..., num_clients=..., seed=...)` shuffles the retained pairs using a private seeded RNG, reserves the validation rows, and distributes the remaining pairs round-robin across non-empty client partitions.
- `record.to_dpo_record()` returns explicit conversational columns for TRL. `format_preference(record, tokenizer)` uses a supplied tokenizer's chat template to render the shared generation prefix and two separate continuations. It checks that the prefix matches both rendered conversations. Neither interface loads a tokenizer or model.

Run this example from `member2_llm`. The seven synthetic fixture records have hand-authored test labels.

```python
from data.preference_dataset import PreferenceDatasetManager

dataset = PreferenceDatasetManager.from_jsonl("tests/fixtures/synthetic_preferences.jsonl")
split = dataset.split(validation_count=2, num_clients=3, seed=42)
first_client = [pair.to_dpo_record() for pair in split.client_partitions[0]]
```

## Verification

The focused offline suite reported **23 passed in 8.65s**. It covers validation, duplicate containment, deterministic splitting, complete client assignment, pairing, compressed local import, and chat formatting. A separate check rendered all seven synthetic records using the locally cached TinyLlama chat template without loading model weights. With seed 42, the fixture produced five training and two validation pairs, distributed across clients as 2, 2, and 1.

## M6-B2 handoff

The pipeline can consume the recommended local shard once acquired. A genuine human-data DPO smoke run remains dependent on that acquisition and the M6-B2 trainer implementation.
