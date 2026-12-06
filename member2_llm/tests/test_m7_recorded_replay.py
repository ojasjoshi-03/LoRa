import copy
import json
from pathlib import Path

import pytest

from experiments import replay_m6c2 as replay


@pytest.fixture(scope="module")
def upstream():
    return replay.load_member1_telemetry(replay.ROOT.parent / "federated-learning-engine")


def source(mode="fp32"):
    return replay.read_mode(replay.ROOT / "outputs/cloud", mode)


@pytest.mark.parametrize("mode,wire", [("fp32", 18_067_456), ("adaptive", 3_987_604)])
def test_pinned_validator_and_exact_measurements(upstream, mode, wire):
    data = source(mode)
    measured, _, _, _ = data
    events, outcome = replay.convert_mode(upstream, mode, *data)
    assert [event["event_type"] for event in events] == ["baseline_evaluation", "round_completed", "round_completed"]
    assert all(event["schema_version"] == "1.0" and event["data_source"] == "recorded" for event in events)
    for event in events:
        assert upstream.validate_event(event) is None
        assert event["extensions"][replay.EXTENSION]["provenance"]["origin_kind"] == "measured_model"
    assert outcome["status"] == "completed"
    ext = outcome["extension"]
    assert ext["journal_optimizer_steps"] == 4
    assert ext["verified_completed_rounds"] == [1, 2]
    totals = ext["verified_round_wire_totals"]
    assert totals["original_uplink_bytes"] == 18_067_456
    assert totals["transmitted_uplink_bytes"] == wire
    assert totals["compression_ratio"] == pytest.approx(18_067_456 / wire, abs=1e-13)
    assert totals["reduction_percent"] == pytest.approx(100 * (1 - wire / 18_067_456), abs=1e-12)
    for event, round_, evaluation in zip(events[1:], measured["rounds"], measured["evaluation"][1:]):
        assert event["metrics"]["validation_loss"] == evaluation["dpo_loss"]
        assert event["metrics"]["preference_accuracy"] == evaluation["preference_accuracy"]
        assert event["metrics"]["elapsed_seconds"] == round_["runtime_sec"]
        assert event["metrics"]["transmitted_uplink_bytes"] == round_["uplink_payload_bytes"]
        assert event["metrics"]["compression_ratio"] == round_["compression_ratio"]
        assert event["metrics"]["reduction_percent"] == round_["compression_reduction_pct"]
        assert event["metrics"]["training_loss"] == pytest.approx(
            (8 * round_["client_metrics"]["client_0"]["dpo_loss"]
             + 12 * round_["client_metrics"]["client_1"]["dpo_loss"]) / 20
        )
        extra = event["extensions"][replay.EXTENSION]
        assert extra["assigned_pairs_by_client"] == extra["aggregation_weights"] == {"client_0": 8, "client_1": 12}
        assert extra["processed_pairs_by_client"] == {"client_0": 1, "client_1": 1}
        assert extra["aggregation_max_abs_reference_error"] == round_["reference_max_abs_error"]


def test_baseline_nulls_and_ties_are_distinct_from_counts(upstream):
    events, _ = replay.convert_mode(upstream, "fp32", *source())
    baseline = events[0]
    assert baseline["round"] == baseline["clients_completed"] == 0
    assert baseline["metrics"]["training_loss"] is None
    assert baseline["metrics"]["preference_accuracy"] == 0.0
    assert baseline["extensions"][replay.EXTENSION]["held_out"]["tie_count"] == 5
    assert baseline["extensions"][replay.EXTENSION]["recorded_optimizer_steps"] == 0
    for name in ("elapsed_seconds", "original_uplink_bytes", "transmitted_uplink_bytes", "compression_ratio",
                 "reduction_percent", "overall_sparsity_percent", "aggregate_error"):
        assert baseline["metrics"][name] is None
    assert events[-1]["metrics"]["overall_sparsity_percent"] is None
    assert all(event["configuration"][key] is None for event in events
               for key in ("noise_multiplier", "clipping_bound", "epsilon", "delta"))


def test_missing_measurements_remain_null(upstream):
    measured, preflight, journal, hashes = source()
    measured["rounds"][0].pop("uplink_payload_bytes")
    next(e for e in journal if e["event"] == "round_completed")["aggregation"].pop("uplink_payload_bytes")
    events, outcome = replay.convert_mode(upstream, "fp32", measured, preflight, journal, hashes)
    assert outcome["status"] == "completed"
    assert events[1]["metrics"]["transmitted_uplink_bytes"] is None
    assert events[1]["metrics"]["compression_ratio"] is None
    assert outcome["extension"]["verified_round_wire_totals"]["transmitted_uplink_bytes"] is None


@pytest.mark.parametrize("duplicate", ["baseline", "optimizer_step", "round_completed"])
def test_duplicate_journal_evidence_is_rejected(upstream, duplicate):
    measured, preflight, journal, hashes = source()
    journal.append(copy.deepcopy(next(e for e in journal if e["event"] == duplicate)))
    with pytest.raises(ValueError, match="Duplicate"):
        replay.convert_mode(upstream, "fp32", measured, preflight, journal, hashes)


@pytest.mark.parametrize("reported,expected", [("PASS", "incomplete"), ("FAIL", "failed")])
def test_incomplete_and_failed_runs_keep_verified_rounds(upstream, reported, expected):
    measured, preflight, journal, hashes = source()
    measured["status"] = reported
    measured["reason"] = "sensitive internal trace"
    journal = [e for e in journal if not (e["event"] == "optimizer_step" and e["round"] == 2 and e["client"] == "client_1")]
    events, outcome = replay.convert_mode(upstream, "fp32", measured, preflight, journal, hashes)
    assert outcome["status"] == expected
    assert outcome["extension"]["verified_completed_rounds"] == [1]
    assert outcome["extension"]["journal_optimizer_steps"] == 3
    assert [e["event_type"] for e in events] == ["baseline_evaluation", "round_completed", "run_failed"]
    assert "sensitive internal trace" not in json.dumps(events)
    assert events[-1]["metrics"]["validation_loss"] is None


def test_private_fields_are_not_forwarded_and_active_flags_are_rejected(upstream):
    measured, preflight, journal, hashes = source()
    measured["raw_prompts"] = ["private fixture"]
    events, _ = replay.convert_mode(upstream, "fp32", measured, preflight, journal, hashes)
    assert "private fixture" not in json.dumps(events)
    assert all(e["configuration"]["dp_enabled"] is False and e["configuration"]["masking_enabled"] is False for e in events)
    hidden = copy.deepcopy(events[0])
    hidden["extensions"][replay.EXTENSION]["provenance"]["noise_seed"] = 42
    assert upstream.validate_event(hidden) is None
    with pytest.raises(ValueError, match="Forbidden"):
        replay.validate_replay_event(upstream, hidden)
    for flag in ("dp_enabled", "masking_enabled"):
        modified = copy.deepcopy(preflight)
        modified["plan"][flag] = True
        with pytest.raises(ValueError, match="explicitly disable"):
            replay.convert_mode(upstream, "fp32", measured, modified, journal, hashes)


def test_deterministic_writes_count_only_completed_rounds(upstream, tmp_path):
    data = source("adaptive")
    events, outcome = replay.convert_mode(upstream, "adaptive", *data)
    first = replay.write_mode(upstream, tmp_path / "a", events, outcome)
    second = replay.write_mode(upstream, tmp_path / "b", *replay.convert_mode(upstream, "adaptive", *data))
    for name in ("events.jsonl", "summary.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    result = json.loads((first / "summary.json").read_text())
    assert result["completed_rounds"] == 2 and result["events_recorded"] == 3
    with pytest.raises(FileExistsError):
        replay.write_mode(upstream, tmp_path / "a", events, outcome)
