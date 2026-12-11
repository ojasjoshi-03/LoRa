"""Unified, bounded M7 execution entry point; no model work on validation or fixture paths."""

import argparse
import json
import logging
import os
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

from experiments.m7_config import load_member1_management, profile, validate_config
from experiments.replay_m6c2 import (
    MEMBER1_REVISION, ROOT, _number, _optional_count, _weighted_metric, _wire_metrics,
    load_member1_telemetry, validate_experiment_event,
)


EXTENSION = "m7_execution_v1"
MEMBER1_DEFAULT = ROOT.parent / "federated-learning-engine"
LOCK = ROOT / "outputs/.m7-2a-active"


class EventRejected(ValueError):
    pass


@contextmanager
def exclusive_run(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()) + "\n")
    try:
        yield
    finally:
        path.unlink()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


@contextmanager
def suppress_experimental_output():
    """Keep upstream trainer and Flower diagnostics inside the trusted process."""
    previous = logging.root.manager.disable
    with open(os.devnull, "w", encoding="utf-8") as output:
        try:
            logging.disable(logging.CRITICAL)
            with redirect_stdout(output), redirect_stderr(output):
                yield
        finally:
            logging.disable(previous)


class ExecutionEvidence:
    def __init__(self, telemetry, config, directory, *, fixture, schema_loader=None,
                 privacy_session=None, trusted_no_export=False):
        self.telemetry = telemetry
        self.config = config
        self.directory = directory
        self.fixture = fixture
        self.schema_loader = schema_loader
        self.privacy_session = privacy_session
        self.trusted_no_export = trusted_no_export
        self.events = []
        self.completed = []
        self.steps = {}
        self.schema = None
        self.baseline = False
        self.failed = False

    def accept(self, evidence):
        kind = evidence["event"]
        next_round = len(self.completed) + 1
        if self.failed:
            raise EventRejected("Evidence arrived after a failed round.")
        if kind == "prepared":
            if self.schema is not None:
                raise EventRejected("Duplicate prepared event.")
            if self.schema_loader is None:
                from federated.adapter_schema import AdapterSchema

                schema = AdapterSchema.from_manifest(evidence["adapter_schema"])
            else:
                schema = self.schema_loader(evidence["adapter_schema"])
            from experiments.m7_config import SFT_MODEL

            expected = (88, 1_126_400) if self.config["model"] == SFT_MODEL else (4, 128)
            if not self.fixture and (len(schema.names), schema.parameter_count) != expected:
                raise EventRejected("Unexpected adapter schema.")
            self.schema = schema
            return
        if self.schema is None:
            raise EventRejected("The backend must establish its adapter schema first.")
        if kind == "baseline":
            if self.baseline or self.steps or self.completed:
                raise EventRejected("Duplicate or out-of-order baseline.")
            evaluation = evidence["evaluation"]
            if evaluation.get("round") != 0:
                raise EventRejected("Baseline must be round zero.")
            self._emit("baseline_evaluation", 0, evaluation=evaluation)
            self.baseline = True
            return
        if not self.baseline or next_round > self.config["rounds"]:
            raise EventRejected("Round evidence is outside the active run.")
        if kind == "optimizer_step":
            cid = evidence["client"]
            key = (evidence["round"], cid)
            if (
                type(evidence["round"]) is not int or evidence["round"] != next_round
                or cid not in self.config["expected_roster"] or key in self.steps
                or type(evidence.get("processed_examples")) is not int
                or evidence["processed_examples"] != self.config["examples_per_local_step"]
            ):
                raise EventRejected("Unexpected or duplicate optimizer step.")
            self.steps[key] = evidence["processed_examples"]
            return
        if kind == "round_failed":
            if evidence["round"] != next_round:
                raise EventRejected("Failed round does not match the active round.")
            self._emit("round_failed", next_round, reason="Backend reported a failed round.")
            self.failed = True
            return
        if kind != "round_completed":
            raise EventRejected("Unknown execution event.")
        row, evaluation = evidence["aggregation"], evidence["evaluation"]
        if row["round"] != next_round or evaluation["round"] != next_round:
            raise EventRejected("Duplicate or out-of-order centralized evaluation.")
        roster = set(self.config["expected_roster"])
        if (
            set(row["client_metrics"]) != roster or row["num_clients"] != len(roster)
            or row["total_examples"] != sum(self.config["aggregation_weights"].values())
            or row["use_adaptive_compression"] != (self.config["transport"] == "adaptive_bundle")
            or any((next_round, cid) not in self.steps for cid in roster)
        ):
            raise EventRejected("Round is missing expected clients, weights, transport or completed steps.")
        if self.privacy_session is not None:
            try:
                self.privacy_session.check_round(next_round, self.schema, row)
            except ValueError as error:
                raise EventRejected("Controlled round verification did not match the evidence.") from error
        self._emit("round_completed", next_round, evaluation=evaluation, row=row)
        self.completed.append(next_round)

    def _emit(self, kind, round_num, *, evaluation=None, row=None, reason=None):
        c = self.config
        evaluation = evaluation or {}
        loss = evaluation.get("validation_loss" if c["training_method"] == "sft" else "dpo_loss")
        if kind in ("baseline_evaluation", "round_completed") and _number(loss) is None:
            raise EventRejected("Central evaluation did not report a held-out loss.")
        if self.trusted_no_export:
            return
        completed = kind == "round_completed"
        source = "synthetic" if self.fixture else "live"
        weights = c["aggregation_weights"]
        privacy = self.privacy_session
        masking = privacy is not None and privacy.options.masking
        training_loss = sparsity_pct = original = transmitted = elapsed = None
        if row is not None:
            client_metrics = row["client_metrics"]
            if privacy is None:
                loss_key = "loss" if c["training_method"] == "sft" else "dpo_loss"
                training_loss = _weighted_metric(client_metrics, weights, loss_key)
                sparsity = _weighted_metric(client_metrics, weights, "compression_sparsity")
                sparsity_pct = 100 * sparsity if sparsity is not None else None
            transmitted = row.get("uplink_payload_bytes")
            if not masking and c["transport"] == "fp32":
                original = transmitted
            elif privacy is None:
                sizes = [_optional_count(metrics.get("uncompressed_flower_bytes")) for metrics in client_metrics.values()]
                original = sum(sizes) if all(size is not None for size in sizes) else None
            elapsed = _number(row.get("runtime_sec"))
        processed = {cid: self.steps.get((round_num, cid)) for cid in c["expected_roster"]}
        event = self.telemetry.build_round_event(
            run_id=c["run_id"], round_num=round_num, total_rounds=c["rounds"], clients_expected=c["num_clients"],
            clients_completed=c["num_clients"] if completed else 0,
            clients_failed=0, event_type=kind, status="failed" if reason else "completed",
            data_source=source, model="injected_fixture" if self.fixture else c["model"],
            training_method=c["training_method"], trainable_parameters=self.schema.parameter_count if self.schema else None,
            training_loss=training_loss, validation_loss=loss, preference_accuracy=evaluation.get("preference_accuracy"),
            original_uplink_bytes=original, transmitted_uplink_bytes=transmitted, overall_sparsity_percent=sparsity_pct,
            elapsed_seconds=elapsed, aggregate_error=reason, compression="masked_lossless" if masking else c["transport"],
            dp_enabled=False, masking_enabled=masking,
        )
        event["metrics"].update(_wire_metrics(original, transmitted), elapsed_seconds=elapsed)
        event["extensions"] = {EXTENSION: {
            "origin_kind": "injected_fixture" if self.fixture else "actual_model",
            "held_out": {
                **{key: _number(evaluation.get(key)) for key in
                   ("dpo_loss", "chosen_reward", "rejected_reward", "reward_margin", "preference_accuracy")},
                **{key: _optional_count(evaluation.get(key)) for key in
                   ("tie_count", "evaluated_pairs", "evaluated_examples", "evaluated_tokens")},
            },
            "assigned_examples_by_client": c["assigned_examples"], "aggregation_weights": weights,
            "processed_examples_by_client": processed if round_num else None,
            "recorded_optimizer_steps": len(self.steps),
            "round_optimizer_steps": sum(number == round_num for number, _ in self.steps),
            "aggregation_max_abs_reference_error": _number(row.get("reference_max_abs_error")) if row and privacy is None else None,
            "provenance": {
                "member1_revision": MEMBER1_REVISION,
                "profile_model_revision": c["model_revision"], "dataset_revision": c["dataset_revision"],
                "partition": c["partition"], "initial_adapter": c["initial_adapter"],
                "reference_sha256": c["reference_sha256"], "schema_version": c["schema_version"],
            },
        }}
        extension = event["extensions"][EXTENSION]
        if privacy is None:
            extension["provenance"]["seed"] = c["seed"]
        else:
            from federated.member3_source import REVISION

            extension["controlled_privacy"] = {
                "upstream_revision": REVISION,
                "clipping_noise_exercised": privacy.options.noise_enabled,
                "weighted_lossless_masking": masking,
            }
        validate_experiment_event(self.telemetry, event, source=source, extension=EXTENSION, fixture_masking=masking)
        self.telemetry.write_jsonl_event(self.directory / "events.jsonl", event)
        self.events.append(event)

    @property
    def expected_steps(self):
        return self.config["rounds"] * self.config["num_clients"] * self.config["optimizer_steps_per_client_round"]

    def complete(self, backend_result, failure):
        return (
            not failure and not self.failed and isinstance(backend_result, dict) and backend_result.get("status") == "PASS"
            and self.baseline and self.completed == list(range(1, self.config["rounds"] + 1))
            and len(self.steps) == self.expected_steps
        )

    def finish(self, backend_result, failure):
        complete = self.complete(backend_result, failure)
        status = "completed" if complete else "failed"
        if self.trusted_no_export:
            # Local operator return only. No data-dependent summary, events,
            # adapter, accounting numbers or failure detail is exported.
            return {"status": status, "mode": "trusted_sft_experimental_noise", "privacy_budget": None}
        if not complete and failure is None:
            failure = {
                "code": "round_failed" if self.failed else "incomplete_execution",
                "message": "Required successful rounds or optimizer steps were not verified.",
            }
        if failure and not self.failed:
            pending_round = len(self.completed) + 1
            failure_round = pending_round if self.baseline and pending_round <= self.config["rounds"] else 0
            self._emit("run_failed", failure_round, reason=failure["message"])
        path = self.telemetry.write_run_summary(
            self.directory / "summary.json", run_id=self.config["run_id"], status=status,
            total_rounds=self.config["rounds"], clients_expected=self.config["num_clients"],
            events=self.events, error_message=failure["message"] if failure else None,
        )
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["extensions"] = {EXTENSION: {
            "origin_kind": "injected_fixture" if self.fixture else "actual_model",
            "expected_optimizer_steps": self.expected_steps, "recorded_optimizer_steps": len(self.steps),
            "verified_completed_rounds": self.completed, "baseline_verified": self.baseline,
            "failure": failure,
        }}
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return summary


def run_experiment(config, *, member1_repo=ROOT.parent / "federated-learning-engine",
                   backends=None, schema_loader=None, lock_path=LOCK, fixture_privacy=None, member3_repo=None,
                   experimental_noise=None, cloud_profile_name=None, cloud_diagnostics=None, cloud_control=None):
    member1_config, prepare = load_member1_management(member1_repo)
    config = validate_config(config, member1_config, cloud_profile_name=cloud_profile_name)
    telemetry = load_member1_telemetry(member1_repo)
    fixture = backends is not None
    if cloud_profile_name is not None and (fixture or fixture_privacy is not None or experimental_noise is not None):
        raise ValueError("Colab profiles cannot be combined with fixture or experimental privacy.")
    if (cloud_profile_name is None) != (cloud_diagnostics is None) or (
        cloud_profile_name is None
    ) != (cloud_control is None):
        raise ValueError("Colab execution requires its private diagnostics and attempt directory.")
    if experimental_noise is not None:
        if fixture or fixture_privacy is not None:
            raise ValueError("The experimental SFT option cannot be combined with an injected fixture.")
        from federated.experimental_noise import validate_opt_in

        validate_opt_in(config, experimental_noise)
    if fixture_privacy is not None and not fixture:
        raise ValueError("Controlled privacy requires an injected fixture backend.")
    privacy_session = None
    if fixture_privacy is not None:
        from federated.controlled_privacy import FixturePrivacySession
        from federated.member3_source import DEFAULT_REPO

        privacy_session = FixturePrivacySession(config, fixture_privacy, member3_repo or DEFAULT_REPO)
    if not fixture:
        if Path.cwd().resolve() != ROOT or schema_loader is not None:
            raise ValueError("Actual execution requires member2_llm and the canonical schema loader.")
        if not Path(config["output_dir"]).resolve().is_relative_to(ROOT / "outputs"):
            raise ValueError("Actual run artifacts must stay under member2_llm/outputs.")
        from experiments.m7_backends import execute_dpo, execute_sft

        backends = {"sft": execute_sft, "dpo": execute_dpo}
    backend = backends.get(config["training_method"])
    if not callable(backend):
        raise ValueError("No backend was supplied for the requested method.")
    with exclusive_run(lock_path):
        directory = prepare(config["output_dir"], config["run_id"])
        write_json(directory / "resolved_config.json", config)
        evidence = ExecutionEvidence(
            telemetry, config, directory, fixture=fixture, schema_loader=schema_loader, privacy_session=privacy_session,
            trusted_no_export=experimental_noise is not None,
        )
        result = failure = None
        try:
            if not fixture:
                from experiments.m7_backends import preflight_runtime

                if cloud_profile_name is None and experimental_noise is None:
                    observed = preflight_runtime(config, directory)
                    write_json(directory / "resources.json", observed)
            if cloud_profile_name is not None:
                from cloud.m7_colab_runner import execute_backend, save_approved_result

                write_json(directory / "started.json", {"status": "running", "fixture": False})
                with cloud_diagnostics.phase("backend"):
                    with suppress_experimental_output():
                        result = execute_backend(cloud_profile_name, config, evidence.accept, cloud_control, cloud_diagnostics)
                if evidence.complete(result, None):
                    with cloud_diagnostics.phase("save_approved_result"):
                        save_approved_result(cloud_profile_name, directory, result, evidence.schema)
                else:
                    cloud_diagnostics.capture(EventRejected("Missing completed cloud evidence."), "completion_evidence")
            elif experimental_noise is not None:
                from federated.experimental_noise import EXTRA_RAM_BYTES, GaussianPostDelta
                from federated.member3_source import DEFAULT_REPO, REVISION

                limits = dict(config["resources"])
                limits["min_free_ram_bytes"] += EXTRA_RAM_BYTES
                write_json(directory / "experimental_config.json", {
                    "mechanism": "clipping_and_gaussian_noise", "upstream_revision": REVISION,
                    "privacy_budget": None, "resource_limits": limits, **experimental_noise,
                })
                preflight_runtime({**config, "resources": limits}, directory)
                processor = GaussianPostDelta(config, experimental_noise, member3_repo or DEFAULT_REPO)
                with suppress_experimental_output():
                    result = backend(config, evidence.accept, experimental_noise=processor)
                processor.verify_completed(evidence.schema)
            else:
                write_json(directory / "started.json", {"status": "running", "fixture": fixture})
                result = (
                    backend(config, evidence.accept) if privacy_session is None
                    else backend(config, evidence.accept, privacy_session)
                )
        except EventRejected as error:
            if cloud_diagnostics is not None:
                cloud_diagnostics.capture(error)
            failure = {"code": "invalid_evidence", "message": "The backend emitted incompatible execution evidence."}
        except Exception as error:
            if cloud_diagnostics is not None:
                cloud_diagnostics.capture(error)
            failure = {"code": "execution_failed", "message": "A resource, runtime, or backend check failed."}
        return evidence.finish(result, failure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member1-repo", type=Path, default=ROOT.parent / "federated-learning-engine")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execute-model", action="store_true", help="Opt in to actual execution after preflight.")
    parser.add_argument("--experimental-noise", type=Path, help="Trusted SFT FP32 mechanism options, with no result export.")
    parser.add_argument("--member3-repo", type=Path, help="Checkout or Git object store containing the pinned Member 3 revision.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    experimental = None
    if args.experimental_noise:
        from federated.experimental_noise import validate_opt_in

        experimental = json.loads(args.experimental_noise.read_text(encoding="utf-8"))
        validate_opt_in(config, experimental)
    if not args.execute_model:
        member1_config, _ = load_member1_management(args.member1_repo)
        print(json.dumps(validate_config(config, member1_config), indent=2))
        return
    summary = run_experiment(
        config, member1_repo=args.member1_repo, member3_repo=args.member3_repo, experimental_noise=experimental,
    )
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
