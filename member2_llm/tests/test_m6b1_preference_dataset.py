import gzip
import json
from pathlib import Path

import pytest

from data.preference_dataset import PreferenceDatasetManager, format_preference


FIXTURE = Path(__file__).with_name("fixtures") / "synthetic_preferences.jsonl"
PAIR = {"prompt": "Question", "chosen": "Better", "rejected": "Worse"}


@pytest.fixture
def preferences():
    return PreferenceDatasetManager.from_jsonl(FIXTURE)


def test_synthetic_fixture_and_conversational_round_trip(preferences):
    rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    assert all(row["source"] == "synthetic_fixture" for row in rows)
    assert len(preferences.records) == 7
    assert preferences.invalid_rows == preferences.duplicate_rows == 0
    record = preferences.records[-1]
    assert record.prompt == (
        ("user", "My number is 4."), ("assistant", "Understood."), ("user", "Double it."),
    )
    assert (record.chosen, record.rejected) == ("8.", "6.")
    assert PreferenceDatasetManager(r.to_dpo_record() for r in preferences.records).records == preferences.records


@pytest.mark.parametrize("missing", ["prompt", "chosen", "rejected"])
def test_rejects_missing_fields(missing):
    row = {field: value for field, value in PAIR.items() if field != missing}
    with pytest.raises(ValueError, match=rf"record 1: Missing required fields: {missing}"):
        PreferenceDatasetManager([row])


@pytest.mark.parametrize(
    "row, error",
    [
        (None, "record object"),
        ({**PAIR, "prompt": " "}, "prompt must be a non-empty string"),
        ({**PAIR, "prompt": [{"role": "assistant", "content": "Wrong ending"}]}, "alternate"),
        ({**PAIR, "prompt": [{"role": "tool", "content": "Unsupported"}]}, "unsupported role"),
        ({**PAIR, "chosen": None}, "chosen must be a non-empty string"),
        ({**PAIR, "chosen": []}, "exactly one assistant response"),
        ({**PAIR, "rejected": [{"role": "user", "content": "Wrong role"}]}, "assistant response"),
        ({**PAIR, "chosen": " Same\r\nanswer ", "rejected": "Same\nanswer"}, "responses must differ"),
    ],
)
def test_rejects_invalid_or_identical_pairs(row, error):
    with pytest.raises(ValueError, match=error):
        PreferenceDatasetManager([row])


def test_seeded_split_partitions_only_training_and_preserves_pairs(preferences):
    split = preferences.split(validation_count=2, num_clients=3, seed=17)
    assert split == preferences.split(validation_count=2, num_clients=3, seed=17)
    assert split != preferences.split(validation_count=2, num_clients=3, seed=18)
    assert [len(shard) for shard in split.client_partitions] == [2, 2, 1]
    clients = [record for shard in split.client_partitions for record in shard]
    assert len(clients) == len(set(clients)) == len(split.train)
    assert set(clients) == set(split.train)
    assert set(split.train).isdisjoint(split.validation)
    assert set(split.train).union(split.validation) == set(preferences.records)


def test_limits_count_retained_records_and_reversed_duplicates_cannot_leak():
    same = {**PAIR, "prompt": " Question "}
    reversed_pair = {"prompt": "Question", "chosen": "Worse", "rejected": "Better"}
    data = PreferenceDatasetManager(
        [PAIR, same, reversed_pair, {"prompt": ""}, {**PAIR, "prompt": "Next"}, None],
        limit=2, skip_invalid=True,
    )
    assert data.invalid_rows == 1
    assert data.duplicate_rows == 2
    split = data.split(validation_count=1, num_clients=1)
    records = split.train + split.validation
    assert {record.prompt for record in records} == {(("user", "Question"),), (("user", "Next"),)}
    assert all((record.chosen, record.rejected) == ("Better", "Worse") for record in records)


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"validation_count": 0}, "non-empty"),
        ({"validation_count": 7}, "non-empty"),
        ({"num_clients": 6}, "one training record"),
        ({"num_clients": 0}, "one training record"),
        ({"seed": "17"}, "seed must be an integer"),
    ],
)
def test_rejects_invalid_split_configuration(preferences, overrides, error):
    with pytest.raises(ValueError, match=error):
        preferences.split(**({"validation_count": 2, "num_clients": 2} | overrides))


def test_imports_local_compressed_anthropic_pairs_with_shared_context(tmp_path):
    # Handwritten transcripts exercise the Anthropic format. They are synthetic.
    context = "\n\nHuman: My number is 4.\n\nAssistant: Understood.\n\nHuman: Double it.\n\nAssistant:"
    valid = {"chosen": context + " 8.", "rejected": context + " 6."}
    mismatched = {**valid, "rejected": valid["rejected"].replace("Double", "Halve")}
    path = tmp_path / "synthetic_anthropic_style.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in (mismatched, valid):
            stream.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="share a prompt"):
        PreferenceDatasetManager.from_jsonl(path, source_format="anthropic_hh")
    data = PreferenceDatasetManager.from_jsonl(path, source_format="anthropic_hh", skip_invalid=True)
    assert data.invalid_rows == 1
    pair, = data.records
    assert pair == PreferenceDatasetManager.from_jsonl(FIXTURE).records[-1]


def test_bad_json_reports_line_number(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text(json.dumps(PAIR) + "\n{invalid json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON on line 2"):
        PreferenceDatasetManager.from_jsonl(path)


class TemplateTokenizer:
    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
        assert tokenize is False
        rendered = "".join(f"<|{turn['role']}|>\n{turn['content']}</s>\n" for turn in conversation)
        return rendered + ("<|assistant|>\n" if add_generation_prompt else "")


def test_chat_format_keeps_the_shared_prompt_out_of_both_completions(preferences):
    record = preferences.records[-1]
    formatted = format_preference(record, TemplateTokenizer())
    assert formatted["prompt"] == (
        "<|user|>\nMy number is 4.</s>\n<|assistant|>\nUnderstood.</s>\n"
        "<|user|>\nDouble it.</s>\n<|assistant|>\n"
    )
    assert formatted["chosen"] == "8.</s>\n"
    assert formatted["rejected"] == "6.</s>\n"


def test_chat_format_rejects_template_with_inconsistent_prefix(preferences):
    class IncompatibleTokenizer(TemplateTokenizer):
        def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
            rendered = super().apply_chat_template(
                conversation, tokenize=tokenize, add_generation_prompt=add_generation_prompt,
            )
            return rendered if not add_generation_prompt else "incompatible"

    with pytest.raises(ValueError, match="shared generation prompt prefix"):
        format_preference(preferences.records[0], IncompatibleTokenizer())
