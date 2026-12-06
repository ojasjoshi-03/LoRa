"""Deterministic official-split inputs for the bounded federated DPO runs."""

import json
import random
from pathlib import Path

from data.preference_dataset import PreferenceDatasetManager
from training.local_dpo import tokenize_preference


SUBSET = Path("data/preferences/m6b2_hh_rlhf_subset.json")


def prepare_preference_splits(tokenizer, *, seed: int, max_length: int, rounds: int):
    data = json.loads(SUBSET.read_text(encoding="utf-8"))
    train_rows, test_rows = (data["splits"][split]["records"] for split in ("train", "test"))
    train, test = (PreferenceDatasetManager(rows).records for rows in (train_rows, test_rows))
    if len(train) != 20 or len(test) != 5 or {pair.prompt for pair in train}.intersection(pair.prompt for pair in test):
        raise ValueError("Expected the validated, disjoint 20-train/5-test subset.")
    ranked = list(zip(train_rows, train))
    random.Random(seed).shuffle(ranked)
    train_examples, rejected = [], []
    for row, pair in ranked:
        source_id = row["source_row_index"]
        try:
            train_examples.append((source_id, tokenize_preference(pair, tokenizer, max_length=max_length)))
        except ValueError as error:
            rejected.append({"source_row_index": source_id, "reason": str(error)})
    boundary = 2 * len(train_examples) // 5
    shards = (train_examples[:boundary], train_examples[boundary:])
    if min(map(len, shards)) < rounds:
        raise ValueError("Each client needs a distinct validated pair for every scheduled round.")
    partitions = [[pair for _, pair in shard] for shard in shards]
    held_out = [tokenize_preference(pair, tokenizer, max_length=max_length) for pair in test]
    all_pairs = [*partitions[0], *partitions[1], *held_out]
    if len(set(all_pairs)) != len(all_pairs):
        raise ValueError("Tokenized client partitions and held-out pairs must be disjoint.")
    return partitions, held_out, {
        "dataset_revision": data["revision"],
        "client_train_source_rows": {f"client_{i}": [row for row, _ in shard] for i, shard in enumerate(shards)},
        "used_train_source_rows": {f"client_{i}": [row for row, _ in shard[:rounds]] for i, shard in enumerate(shards)},
        "held_out_source_rows": [row["source_row_index"] for row in test_rows],
        "tokenization_rejections": rejected,
    }
