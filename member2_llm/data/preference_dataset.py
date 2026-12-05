"""Local, model-independent preparation of explicit DPO preference pairs."""

import gzip
import json
import random
import re
from collections.abc import Generator, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


ChatTurn = tuple[str, str]
TURN_MARKER = re.compile(r"(?:^|\n\n)(Human|Assistant):[ \t]*")


@dataclass(frozen=True)
class PreferenceRecord:
    prompt: tuple[ChatTurn, ...]
    chosen: str
    rejected: str

    def to_dpo_record(self) -> dict[str, list[dict[str, str]]]:
        """Return explicit conversational columns with the shared prompt stored once."""
        return {
            "prompt": [{"role": role, "content": content} for role, content in self.prompt],
            "chosen": [{"role": "assistant", "content": self.chosen}],
            "rejected": [{"role": "assistant", "content": self.rejected}],
        }


@dataclass(frozen=True)
class PreferenceSplit:
    train: tuple[PreferenceRecord, ...]
    validation: tuple[PreferenceRecord, ...]
    client_partitions: tuple[tuple[PreferenceRecord, ...], ...]


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string.")
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def _turn(value: object, field: str) -> ChatTurn:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} messages must contain a role and content.")
    role = value.get("role")
    if role not in ("system", "user", "assistant"):
        raise ValueError(f"{field} message has an unsupported role.")
    return role, _text(value.get("content"), field)


def _response(value: object, field: str) -> str:
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"{field} must contain exactly one assistant response.")
        role, content = _turn(value[0], field)
        if role != "assistant":
            raise ValueError(f"{field} must contain exactly one assistant response.")
        return content
    return _text(value, field)


def _hh_transcript(value: object, field: str) -> tuple[ChatTurn, ...]:
    prefix, *pieces = TURN_MARKER.split(_text(value, field))
    if prefix or not pieces:
        raise ValueError(f"{field} must be a Human/Assistant transcript.")
    roles = {"Human": "user", "Assistant": "assistant"}
    return tuple((roles[role], _text(content, field)) for role, content in zip(pieces[::2], pieces[1::2]))


def _normalize_record(row: object, source_format: str) -> PreferenceRecord:
    if not isinstance(row, Mapping):
        raise ValueError("Expected a preference record object.")
    required = ("chosen", "rejected") if source_format == "anthropic_hh" else ("prompt", "chosen", "rejected")
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}.")

    if source_format == "anthropic_hh":
        accepted = _hh_transcript(row["chosen"], "chosen")
        declined = _hh_transcript(row["rejected"], "rejected")
        prompt, chosen, rejected = accepted[:-1], accepted[-1][1], declined[-1][1]
        if prompt != declined[:-1] or accepted[-1][0] != "assistant" or declined[-1][0] != "assistant":
            raise ValueError("chosen and rejected transcripts must share a prompt and end with assistant replies.")
    else:
        raw_prompt = row["prompt"]
        if isinstance(raw_prompt, (list, tuple)):
            prompt = tuple(_turn(turn, "prompt") for turn in raw_prompt)
        else:
            prompt = (("user", _text(raw_prompt, "prompt")),)
        chosen = _response(row["chosen"], "chosen")
        rejected = _response(row["rejected"], "rejected")

    roles = tuple(role for role, _ in prompt)
    dialogue = roles[1:] if roles[:1] == ("system",) else roles
    if len(dialogue) % 2 == 0 or dialogue != ("user", "assistant") * (len(dialogue) // 2) + ("user",):
        raise ValueError("prompt must alternate user and assistant turns, end with user, and only start with system.")
    if chosen == rejected:
        raise ValueError("chosen and rejected responses must differ.")
    return PreferenceRecord(prompt, chosen, rejected)


def _read_jsonl(path: Path) -> Generator[object, None, None]:
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON on line {line_number} of {path.name}.") from error


class PreferenceDatasetManager:
    """Validate, deduplicate, and split local preference records without network I/O."""

    def __init__(
        self, rows: Iterable[object], *, limit: int | None = None,
        source_format: str = "canonical", skip_invalid: bool = False,
    ):
        if source_format not in ("canonical", "anthropic_hh"):
            raise ValueError("source_format must be canonical or anthropic_hh.")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("limit must be a positive integer.")

        records = []
        seen = set()
        self.invalid_rows = 0
        self.duplicate_rows = 0
        for index, row in enumerate(rows, start=1):
            try:
                record = _normalize_record(row, source_format)
            except ValueError as error:
                if not skip_invalid:
                    raise ValueError(f"Preference record {index}: {error}") from error
                self.invalid_rows += 1
                continue

            # Keep the first orientation even if a later row has the same pair reversed.
            key = (record.prompt, frozenset((record.chosen, record.rejected)))
            if key in seen:
                self.duplicate_rows += 1
                continue
            seen.add(key)
            records.append(record)
            if len(records) == limit:
                break
        if not records:
            raise ValueError("No valid preference records were retained.")
        self.records = tuple(records)

    @classmethod
    def from_jsonl(
        cls, path: str | Path, *, limit: int | None = None,
        source_format: str = "canonical", skip_invalid: bool = False,
    ) -> "PreferenceDatasetManager":
        """Read a local .jsonl or .jsonl.gz file. The limit caps retained unique rows."""
        rows = _read_jsonl(Path(path))
        try:
            return cls(rows, limit=limit, source_format=source_format, skip_invalid=skip_invalid)
        finally:
            rows.close()

    def split(self, *, validation_count: int, num_clients: int, seed: int = 42) -> PreferenceSplit:
        if type(validation_count) is not int or not 0 < validation_count < len(self.records):
            raise ValueError("validation_count must leave non-empty training and validation splits.")
        if type(num_clients) is not int or not 0 < num_clients <= len(self.records) - validation_count:
            raise ValueError("num_clients must allow at least one training record per client.")
        if type(seed) is not int:
            raise ValueError("seed must be an integer.")

        shuffled = list(self.records)
        random.Random(seed).shuffle(shuffled)
        validation = tuple(shuffled[:validation_count])
        train = tuple(shuffled[validation_count:])
        return PreferenceSplit(train, validation, tuple(train[i::num_clients] for i in range(num_clients)))


class ChatTemplateTokenizer(Protocol):
    def apply_chat_template(
        self, conversation: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool,
    ) -> str: ...


def format_preference(record: PreferenceRecord, tokenizer: ChatTemplateTokenizer) -> dict[str, str]:
    """Render a shared chat prefix and two assistant continuations without tokenizing."""
    messages = record.to_dpo_record()
    prompt = tokenizer.apply_chat_template(messages["prompt"], tokenize=False, add_generation_prompt=True)
    formatted = {"prompt": prompt}
    for field in ("chosen", "rejected"):
        full = tokenizer.apply_chat_template(
            messages["prompt"] + messages[field], tokenize=False, add_generation_prompt=False,
        )
        if not prompt or not full.startswith(prompt):
            raise ValueError("Chat template did not produce a shared generation prompt prefix.")
        continuation = full[len(prompt):]
        if not continuation.strip():
            raise ValueError(f"Chat template produced an empty {field} continuation.")
        formatted[field] = continuation
    if formatted["chosen"] == formatted["rejected"]:
        raise ValueError("Chat template rendered identical preference continuations.")
    return formatted
