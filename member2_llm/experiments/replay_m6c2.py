"""Replay imported M6-C2 evidence through Member 1's pinned JSONL writer."""

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from types import ModuleType


MEMBER1_REVISION = "747faa88505ba9a163adb7ed6eeeb0782b70fc45"
MEMBER1_TELEMETRY_SHA256 = "69548f890c2c475d1f966ad521cde0050f343756c70b32d196bd97b4e7b4e4a5"
MEMBER1_REPOSITORY = "https://github.com/Jkapil-dev/federated-learning-engine"
ROOT = Path(__file__).resolve().parents[1]
MODES = ("fp32", "adaptive")
EXTENSION = "m7_recorded_v1"
MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
CLIENTS = {"client_0", "client_1"}
EVAL_FIELDS = ("dpo_loss", "chosen_reward", "rejected_reward", "reward_margin", "preference_accuracy")
EXTRA_FORBIDDEN = {
    "prompt", "response", "raw_data", "raw_update", "individual_updates", "parameters",
    "mask", "noise_seed", "noise_seeds", "privacy_seed", "fixture_seed", "rng_state",
    "random_state", "masked_numerator", "client_train_source_rows",
    "used_train_source_rows", "held_out_source_rows",
}


def load_member1_telemetry(repo: Path) -> ModuleType:
    """Load only the reviewed Git blob, with neither checkout changes nor imports from that repo."""
    result = subprocess.run(
        ["git", "-C", str(repo), "show", f"{MEMBER1_REVISION}:experiments/telemetry.py"],
        capture_output=True, check=False,
    )
    if result.returncode or hashlib.sha256(result.stdout).hexdigest() != MEMBER1_TELEMETRY_SHA256:
        raise ValueError(f"The verified Member 1 telemetry blob is required at {MEMBER1_REVISION}.")
    module = ModuleType("_m7_pinned_member1_telemetry")
    exec(compile(result.stdout, f"Member1@{MEMBER1_REVISION}:experiments/telemetry.py", "exec"), module.__dict__)
    return module


def _unique(items, key, label):
    indexed = {}
    for item in items:
        index = key(item)
        if index in indexed:
            raise ValueError(f"Duplicate {label}: {index!r}.")
        indexed[index] = item
    return indexed


def _number(value):
    if value is not None and (type(value) not in (float, int) or not math.isfinite(value)):
        raise ValueError("Expected a finite recorded measurement or null.")
    return value


def _optional_count(value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("Expected a non-negative recorded count or null.")
    return value


def _hash(value):
    if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)):
        raise ValueError("Expected a recorded SHA-256 digest or null.")
    return value


def _checked_flag(value):
    if value is not None and type(value) is not bool:
        raise ValueError("Expected an explicit flag or null.")
    return value


def _wire_metrics(original, transmitted):
    original, transmitted = _optional_count(original), _optional_count(transmitted)
    if not original or not transmitted:
        return {
            "original_uplink_bytes": original, "transmitted_uplink_bytes": transmitted,
            "compression_ratio": None, "reduction_percent": None,
        }
    return {
        "original_uplink_bytes": original, "transmitted_uplink_bytes": transmitted,
        "compression_ratio": original / transmitted, "reduction_percent": (1 - transmitted / original) * 100,
    }


def _weighted_metric(rows, weights, key):
    values = {cid: _number(rows[cid].get(key)) for cid in weights}
    if any(value is None for value in values.values()):
        return None
    return math.fsum(values[cid] * weight for cid, weight in weights.items()) / sum(weights.values())


def validate_replay_event(telemetry, event):
    """Apply the unchanged upstream validator, then check replay-specific safety rules."""
    validate_experiment_event(telemetry, event, source="recorded", extension=EXTENSION)


def validate_experiment_event(telemetry, event, *, source, extension, fixture_masking=False):
    telemetry.validate_event(event)
    blocked = telemetry.FORBIDDEN_TELEMETRY_KEYS | EXTRA_FORBIDDEN

    def check(value):
        if isinstance(value, dict):
            if any(key.casefold() in blocked for key in value):
                raise ValueError("Forbidden sensitive telemetry field.")
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif type(value) is float:
            _number(value)

    check(event)
    if event["data_source"] != source:
        raise ValueError("Unexpected telemetry source label.")
    if set(event.get("extensions", {})) != {extension}:
        raise ValueError("The event requires its versioned extension.")
    masking_allowed = (
        fixture_masking and source == "synthetic" and event["model"] == "injected_fixture"
        and event["configuration"]["compression"] == "masked_lossless"
    )
    if event["configuration"]["dp_enabled"] or (event["configuration"]["masking_enabled"] and not masking_allowed):
        raise ValueError("Active privacy is outside the bridge contract.")


def _validate_plan(plan):
    if plan.get("model") != MODEL or plan.get("clients") != 2 or plan.get("rounds") != 2:
        raise ValueError("Expected the bounded two-client, two-round M6-C2 plan.")
    if plan.get("dp_enabled") is not False or plan.get("masking_enabled") is not False:
        raise ValueError("The M6-C2 plan must explicitly disable DP and masking.")
    if plan.get("pairs_per_client_per_round") != 1 or plan.get("held_out_pairs") != 5:
        raise ValueError("Unexpected M6-C2 preference-pair schedule.")
    for field in ("assigned_pairs", "aggregation_weights"):
        counts = plan[field]
        if set(counts) != CLIENTS or any(type(n) is not int or n <= 0 for n in counts.values()):
            raise ValueError(f"Invalid M6-C2 {field}.")


def _index_progress(journal):
    rounds, steps = [], []
    baseline = []
    for event in journal:
        kind = event["event"]
        if kind == "baseline":
            baseline.append(event["evaluation"])
        elif kind == "optimizer_step":
            steps.append(event)
        elif kind == "round_completed":
            rounds.append(event)
        else:
            raise ValueError("Unexpected M6-C2 journal event.")
    if len(baseline) > 1:
        raise ValueError("Duplicate baseline event.")
    round_index = _unique(rounds, lambda e: e["aggregation"]["round"], "journal round")
    step_index = _unique(steps, lambda e: (e["round"], e["client"]), "optimizer step")
    if set(round_index) - {1, 2} or any(round_num not in (1, 2) or cid not in CLIENTS for round_num, cid in step_index):
        raise ValueError("Unexpected round or client in progress journal.")
    return next(iter(baseline), None), round_index, step_index


def _provenance(mode, plan, measured, hashes):
    return {
        "source_milestone": "M6-C2", "origin_kind": "measured_model", "transport_mode": mode,
        "model_revision": _hash40(plan.get("model_revision")),
        "dataset_repository": "Anthropic/hh-rlhf", "dataset_revision": _hash40(plan.get("dataset_revision")),
        "dataset_sha256": _hash(plan.get("dataset_sha256")),
        "initial_sft_sha256": _hash(plan.get("initial_sft_sha256")),
        "initial_adapter_tensor_sha256": _hash(measured.get("initial_adapter_sha256")),
        "reference_sha256": _hash(measured.get("reference_sha256")),
        "token_plan_sha256": _hash(plan.get("token_plan_sha256")),
        "telemetry_repository": MEMBER1_REPOSITORY, "telemetry_revision": MEMBER1_REVISION,
        "telemetry_blob_sha256": MEMBER1_TELEMETRY_SHA256,
        "source_evidence": {
            name: {"path": f"outputs/cloud/m6c2_cloud_{mode}/{name}", "sha256": _hash(hashes.get(name))}
            for name in ("measured_metrics.json", "preflight.json", "progress.jsonl")
        },
    }


def _hash40(value):
    if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value)):
        raise ValueError("Expected a pinned Git revision or null.")
    return value


def convert_mode(telemetry, mode, measured, preflight, journal, hashes=None):
    """Translate audited evidence, and classify completion without a subprocess exit code."""
    if mode not in MODES or measured.get("mode", mode) != mode:
        raise ValueError("Unexpected transport mode.")
    plan = preflight["plan"]
    _validate_plan(plan)
    if measured.get("plan", plan) != plan:
        raise ValueError("Measured plan differs from its preflight.")
    baseline, journal_rounds, steps = _index_progress(journal)
    rounds = _unique(measured.get("rounds", []), lambda row: row["round"], "measured round")
    evaluations = _unique(measured.get("evaluation", []), lambda row: row["round"], "held-out evaluation")
    if set(rounds) - {1, 2} or set(evaluations) - {0, 1, 2}:
        raise ValueError("Unexpected measured round or evaluation.")
    weights = plan["aggregation_weights"]
    id_ = f"m6c2-{mode}-recorded"
    provenance = _provenance(mode, plan, measured, hashes or {})
    events = []

    def append(kind, round_num, status, completed, failed, evaluation=None, row=None, count=None, reason=None):
        per_client = row["client_metrics"] if row else None
        original = row.get("fp32_equivalent_payload_bytes") if row else None
        transmitted = row.get("uplink_payload_bytes") if row else None
        elapsed = _number(row.get("runtime_sec")) if row else None
        sparsity = _weighted_metric(per_client, weights, "compression_sparsity") if per_client else None
        held_out = {key: _number(evaluation.get(key)) if evaluation else None for key in EVAL_FIELDS}
        held_out.update(
            evaluated_pairs=_optional_count(evaluation.get("evaluated_pairs")) if evaluation else None,
            tie_count=_optional_count(evaluation.get("tie_count")) if evaluation else None,
        )
        event = telemetry.build_round_event(
            run_id=id_, round_num=round_num, total_rounds=2, clients_expected=2,
            clients_completed=completed, clients_failed=failed, status=status, event_type=kind,
            data_source="recorded", model=MODEL, training_method="lora_dpo",
            trainable_parameters=plan.get("trainable_parameters"),
            training_loss=_weighted_metric(per_client, weights, "dpo_loss") if per_client else None,
            validation_loss=held_out["dpo_loss"], preference_accuracy=held_out["preference_accuracy"],
            original_uplink_bytes=original, transmitted_uplink_bytes=transmitted,
            overall_sparsity_percent=sparsity * 100 if sparsity is not None else None,
            elapsed_seconds=elapsed, aggregate_error=reason,
            compression="adaptive_bundle" if mode == "adaptive" else "fp32",
            dp_enabled=False, masking_enabled=False,
        )
        # The upstream builder rounds these fields for display. Replay retains exact measurements.
        event["metrics"].update(_wire_metrics(original, transmitted), elapsed_seconds=elapsed)
        event["extensions"] = {EXTENSION: {
            "held_out": held_out, "assigned_pairs_by_client": dict(plan["assigned_pairs"]),
            "aggregation_weights": dict(weights),
            "processed_pairs_by_client": {cid: 1 for cid in weights} if row else None,
            "recorded_optimizer_steps": count,
            "frozen_base_unchanged": _checked_flag(_base_unchanged(measured)),
            "frozen_reference_unchanged": _checked_flag(measured.get("reference_scores_unchanged")),
            "aggregation_max_abs_reference_error": _number(row.get("reference_max_abs_error")) if row else None,
            "provenance": provenance,
        }}
        validate_replay_event(telemetry, event)
        events.append(event)

    if baseline is not None and evaluations.get(0) is not None:
        if baseline != evaluations[0]:
            raise ValueError("Baseline journal and measured evaluation disagree.")
        append("baseline_evaluation", 0, "completed", 0, 0, baseline, count=0)
    baseline_verified = bool(events)
    verified = []
    for number in (1, 2):
        row, journal_row, evaluation = rounds.get(number), journal_rounds.get(number), evaluations.get(number)
        if row is None or journal_row is None or evaluation is None:
            break
        if journal_row["aggregation"] != row or journal_row["evaluation"] != evaluation:
            raise ValueError("Round journal and measured evidence disagree.")
        if row["num_clients"] != 2 or row["total_examples"] != sum(weights.values()) or set(row["client_metrics"]) != CLIENTS:
            raise ValueError("Round roster or aggregation weights do not match the plan.")
        step_rows = [steps.get((number, cid)) for cid in weights]
        if any(step is None for step in step_rows):
            break
        for step in step_rows:
            metric = row["client_metrics"][step["client"]]
            if metric.get("optimizer_steps") != 1 or metric.get("local_pair_index") != number - 1 or any(
                step.get(key) != metric.get(key) for key in ("local_pair_index", "dpo_loss", "lora_gradient_norm")
            ):
                raise ValueError("Optimizer-step journal and client metrics disagree.")
        append("round_completed", number, "completed", 2, 0, evaluation, row, count=2)
        verified.append(number)

    passed = (
        measured.get("status") == "PASS" and preflight.get("status") == "READY"
        and baseline_verified and verified == [1, 2] and len(steps) == 4
        and type(measured.get("recorded_optimizer_steps")) is int and measured["recorded_optimizer_steps"] == 4
        and _base_unchanged(measured) is True and measured.get("reference_scores_unchanged") is True
    )
    status = "completed" if passed else ("failed" if measured.get("status") == "FAIL" else "incomplete")
    reason = None
    if not passed:
        # Never forward raw exception text or input records into dashboard telemetry.
        reason = ("Source run reported failure." if status == "failed" else
                  "Required baseline, round, optimizer-step, or frozen-state evidence is incomplete.")
        append("run_failed", min(2, len(verified) + 1), "failed", 0, 0, reason=reason)
    completed = [event for event in events if event["event_type"] == "round_completed"]
    byte_totals = {
        key: sum(event["metrics"][key] for event in completed)
        if completed and all(event["metrics"][key] is not None for event in completed) else None
        for key in ("original_uplink_bytes", "transmitted_uplink_bytes")
    }
    return events, {
        "run_id": id_, "status": status, "reason": reason,
        "extension": {
            "expected_optimizer_steps": 4, "journal_optimizer_steps": len(steps),
            "measured_optimizer_steps": _optional_count(measured.get("recorded_optimizer_steps")),
            "verified_completed_rounds": verified, "baseline_verified": baseline_verified,
            "verified_round_wire_totals": _wire_metrics(
                byte_totals["original_uplink_bytes"], byte_totals["transmitted_uplink_bytes"],
            ),
            "provenance": provenance,
        },
    }


def _base_unchanged(measured):
    before = _hash(measured.get("frozen_base_sha256_before"))
    after = _hash(measured.get("frozen_base_sha256_after"))
    return before == after if before is not None and after is not None else None


def read_mode(source_root, mode):
    folder = source_root / f"m6c2_cloud_{mode}"
    names = ("measured_metrics.json", "preflight.json", "progress.jsonl")
    contents = {name: (folder / name).read_bytes() for name in names}
    return (
        json.loads(contents[names[0]]), json.loads(contents[names[1]]),
        [json.loads(line) for line in contents[names[2]].splitlines() if line.strip()],
        {name: hashlib.sha256(value).hexdigest() for name, value in contents.items()},
    )


def write_mode(telemetry, output_root, events, outcome):
    destination = output_root / outcome["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    events_path = destination / "events.jsonl"
    for event in events:
        validate_replay_event(telemetry, event)
        telemetry.write_jsonl_event(events_path, event)
    path = telemetry.write_run_summary(
        destination / "summary.json", run_id=outcome["run_id"], status=outcome["status"],
        total_rounds=2, clients_expected=2, events=events, error_message=outcome["reason"],
    )
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["extensions"] = {EXTENSION: outcome["extension"]}
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member1-repo", type=Path, default=ROOT.parent / "federated-learning-engine")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/telemetry")
    args = parser.parse_args()
    telemetry = load_member1_telemetry(args.member1_repo)
    sources = ROOT / "outputs/cloud"
    converted = [convert_mode(telemetry, mode, *read_mode(sources, mode)) for mode in MODES]
    summary_path = sources / "m6c2_cloud_run/run_summary.json"
    summary_bytes = summary_path.read_bytes()
    source_summary = json.loads(summary_bytes)
    all_completed = all(outcome["status"] == "completed" for _, outcome in converted)
    if all_completed and (
        source_summary.get("status") != "PASS" or source_summary.get("modes") != dict.fromkeys(MODES, "PASS")
        or source_summary.get("recorded_optimizer_steps") != sum(
            outcome["extension"]["journal_optimizer_steps"] for _, outcome in converted
        )
    ):
        raise ValueError("The archived combined summary disagrees with the verified replay runs.")
    for _, outcome in converted:
        outcome["extension"]["source_run_summary"] = {
            "path": summary_path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(summary_bytes).hexdigest(),
        }
    if any((args.output_root / outcome["run_id"]).exists() for _, outcome in converted):
        parser.error("A replay directory already exists. Use a fresh --output-root.")
    for events, outcome in converted:
        print(write_mode(telemetry, args.output_root, events, outcome))
    raise SystemExit(0 if all_completed else 1)


if __name__ == "__main__":
    main()
