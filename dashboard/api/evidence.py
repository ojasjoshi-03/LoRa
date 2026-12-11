"""Read and validate approved local artifacts without importing the ML stack."""

import json
import math
import re
import struct
from itertools import product
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


Source = Literal["recorded_actual_model", "actual_running_model", "controlled_privacy_fixture",
                 "synthetic_simulation", "mathematical_illustration", "unavailable"]
LEDGER = "m7_execution_v1"
RUNS = "outputs/cloud/m7_integrated"
GENERATED = "outputs/dashboard_execution"
COMPARISON = "outputs/metrics/m7_integrated_backend_comparison.json"
FIXTURE = "results/M7_4B_PRIVACY_READINESS_RESULTS.md"
ARTIFACTS = ("events", "summary", "approved-metrics", "configuration", "adapter-metadata")
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}\Z")


class Contract(BaseModel):
    model_config = ConfigDict(strict=True)


class Metrics(Contract):
    training_loss: FiniteFloat | None = None
    validation_loss: FiniteFloat | None = None
    preference_accuracy: FiniteFloat | None = Field(default=None, ge=0, le=1)
    original_uplink_bytes: int | None = Field(default=None, ge=0)
    transmitted_uplink_bytes: int | None = Field(default=None, ge=0)
    compression_ratio: FiniteFloat | None = None
    reduction_percent: FiniteFloat | None = None
    overall_sparsity_percent: FiniteFloat | None = Field(default=None, ge=0, le=100)
    elapsed_seconds: FiniteFloat | None = Field(default=None, ge=0)


class HeldOut(Contract):
    dpo_loss: FiniteFloat | None = None
    chosen_reward: FiniteFloat | None = None
    rejected_reward: FiniteFloat | None = None
    reward_margin: FiniteFloat | None = None
    preference_accuracy: FiniteFloat | None = Field(default=None, ge=0, le=1)
    tie_count: int | None = Field(default=None, ge=0)
    evaluated_pairs: int | None = Field(default=None, ge=0)
    evaluated_examples: int | None = Field(default=None, ge=0)
    evaluated_tokens: int | None = Field(default=None, ge=0)


class Configuration(Contract):
    run_id: str
    training_method: Literal["sft", "dpo", "simulation"]
    model: str
    model_revision: str
    dataset: str
    dataset_revision: str
    partition: str
    num_clients: int = Field(gt=0)
    rounds: int = Field(gt=0)
    expected_roster: list[str]
    assigned_examples: dict[str, int]
    aggregation_weights: dict[str, int]
    optimizer_steps_per_client_round: int = Field(ge=0)
    examples_per_local_step: int = Field(ge=0)
    learning_rate: FiniteFloat | None
    seed: int
    beta: FiniteFloat | None = None
    max_sequence_length: int | None = Field(gt=0)
    transport: str
    device: str
    dp_enabled: bool
    masking_enabled: bool
    initial_adapter: dict[Literal["kind", "sha256"], str] | None = None
    reference_sha256: str | None = None
    schema_version: Literal[1]


class Event(Contract):
    round: int = Field(ge=0)
    event_type: Literal["baseline_evaluation", "round_completed", "round_failed", "run_failed"]
    status: Literal["completed", "failed"]
    clients_completed: int = Field(ge=0)
    trainable_parameters: int | None = Field(default=None, ge=0)
    metrics: Metrics
    held_out: HeldOut
    processed_examples_by_client: dict[str, int | None] | None = None
    recorded_optimizer_steps: int = Field(ge=0)
    round_optimizer_steps: int | None = Field(default=None, ge=0)
    aggregation_max_abs_reference_error: FiniteFloat | None = Field(default=None, ge=0)


class TensorSpec(Contract):
    name: str
    shape: list[int]
    dtype: Literal["float32"]


class Adapter(Contract):
    schema_version: Literal[1]
    tensors: int = Field(gt=0)
    parameters: int = Field(gt=0)
    dtype: Literal["float32"]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rank: int = Field(gt=0)
    alpha: FiniteFloat
    dropout: FiniteFloat
    targets: list[str]
    tensor_schema: list[TensorSpec] = Field(default_factory=list)


class Approved(Contract):
    profile: str
    status: Literal["PASS"]
    plan: dict[str, str | int]
    environment: dict[str, str | None]
    frozen_base_sha256: str | None = None
    reference_sha256: str | None = None
    initial_adapter_tensor_sha256: str | None = None
    uplink_payload_bytes: int = Field(ge=0)
    fp32_equivalent_payload_bytes: int = Field(ge=0)
    peak_cuda_allocated_bytes: int | None = Field(default=None, ge=0)
    max_abs_aggregation_error: FiniteFloat
    adapter_sha256: str
    compression_ratio: FiniteFloat | None = None
    uplink_reduction_percent: FiniteFloat | None = None
    dp_enabled: bool
    masking_enabled: bool
    base_parameters: int | None = Field(default=None, gt=0)


class Artifact(Contract):
    id: str
    path: str
    bytes: int = Field(ge=0)


class Run(Contract):
    id: str
    source: Source
    status: Literal["completed", "failed"]
    execution_mode: str
    config: Configuration
    rounds_completed: int = Field(ge=0)
    steps: int = Field(ge=0)
    baseline_verified: bool
    events: list[Event]
    approved: Approved | None
    adapter: Adapter | None
    artifacts: list[Artifact]
    failure_code: str | None = None


class Comparison(Contract):
    fp32_run: str
    adaptive_run: str
    fp32_bytes: int = Field(gt=0)
    adaptive_bytes: int = Field(gt=0)
    ratio: FiniteFloat
    reduction: FiniteFloat
    source_paths: list[str]


class Capability(Contract):
    id: str
    label: str
    state: Literal["available", "verified", "deferred", "disabled", "unverified"]
    source: Source
    description: str
    provenance: str | None = None


class FixtureEvidence(Contract):
    source: Source = "controlled_privacy_fixture"
    path: str
    observations: dict[str, str]


class Overview(Contract):
    runs: list[Run]
    completed: int
    steps: int
    comparison: Comparison | None
    issues: list[str]
    capabilities: list[Capability]
    fixture: FixtureEvidence | None


def reject_nonfinite(value):
    raise ValueError(f"Invalid JSON number {value}")


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def decode(text):
    result = json.loads(text, parse_constant=reject_nonfinite, object_pairs_hook=unique_object)
    def check(value):
        if type(value) is float and not math.isfinite(value):
            raise ValueError("Nonfinite measurement")
        if isinstance(value, dict):
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
    check(result)
    return result


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def source_for(event, annotation):
    pair = (event["data_source"], annotation["origin_kind"])
    if pair in {("live", "actual_model"), ("recorded", "actual_model")}:
        return "recorded_actual_model"
    if pair == ("synthetic", "injected_fixture"):
        return "controlled_privacy_fixture" if annotation.get("controlled_privacy") else "synthetic_simulation"
    raise ValueError("Unsupported evidence source")


class EvidenceRepository:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def path(self, relative):
        candidate = self.root / relative
        require(not any(item.is_symlink() for item in (candidate, *candidate.parents) if item != self.root),
                "Evidence paths must use direct files")
        path = candidate.resolve()
        require(path.is_relative_to(self.root), "Path leaves evidence root")
        return path

    def read(self, relative):
        file = self.path(relative)
        require(file.stat().st_size <= 2 * 1024**2, "Evidence document exceeds size limit")
        return file.read_text(encoding="utf-8")

    def json(self, relative):
        return decode(self.read(relative))

    def run(self, directory):
        run_id = directory.name
        require(IDENTIFIER.fullmatch(run_id), "Invalid run identifier")
        rel = directory.relative_to(self.root).as_posix()
        data = f"{rel}/run" if self.path(f"{rel}/run").is_dir() else rel
        paths = {"configuration": f"{data}/resolved_config.json", "summary": f"{data}/summary.json",
                 "events": f"{data}/events.jsonl", "approved-metrics": f"{data}/approved_metrics.json"}
        config = Configuration.model_validate(self.json(paths["configuration"]))
        if config.training_method!="simulation":
            require(config.optimizer_steps_per_client_round > 0 and config.examples_per_local_step > 0
                    and config.max_sequence_length is not None and config.learning_rate is not None
                    and config.initial_adapter is not None, "Actual profile lacks its required training configuration")
        summary = self.json(paths["summary"])
        ledger = summary["extensions"][LEDGER]
        roster = set(config.expected_roster)
        require(config.run_id == summary["run_id"] == run_id and summary["schema_version"] == "1.0",
                "Summary version or run identity mismatch")
        require(len(roster) == config.num_clients == len(config.expected_roster)
                and roster == config.assigned_examples.keys() == config.aggregation_weights.keys()
                and all(v >= 0 for v in config.assigned_examples.values())
                and all(v > 0 for v in config.aggregation_weights.values()), "Invalid client roster or weights")
        require(summary["total_rounds"] == config.rounds and summary["clients_expected"] == config.num_clients,
                "Summary differs from configuration")
        raw_events = [decode(line) for line in self.read(paths["events"]).splitlines() if line.strip()]
        events = []
        sources = set()
        environments = set()
        last_steps = 0
        for raw in raw_events:
            annotation = raw["extensions"][LEDGER]
            require(raw["run_id"] == run_id and raw["schema_version"] == "1.0"
                    and raw["model"] == config.model and raw["training_method"] == config.training_method
                    and raw["total_rounds"] == config.rounds and raw["clients_expected"] == config.num_clients,
                    "Event identity or configuration mismatch")
            source = source_for(raw, annotation)
            sources.add(source)
            environments.add(raw["execution_mode"])
            require(annotation["aggregation_weights"] == config.aggregation_weights
                    and annotation["assigned_examples_by_client"] == config.assigned_examples
                    and all(raw["configuration"][k] is getattr(config, k) for k in ("dp_enabled", "masking_enabled"))
                    and raw["configuration"]["compression"] == config.transport,
                    "Event weights, allocation or privacy flags differ from configuration")
            event = Event.model_validate({**raw, **annotation})
            require(last_steps <= event.recorded_optimizer_steps <= config.rounds * config.num_clients * config.optimizer_steps_per_client_round
                    and event.round <= config.rounds and event.clients_completed <= config.num_clients,
                    "Event round or optimizer ledger is inconsistent")
            counts = event.processed_examples_by_client
            if counts is not None:
                require(counts.keys() == roster and all(v is None or v >= 0 for v in counts.values()),
                        "Invalid processed client counts")
            last_steps = event.recorded_optimizer_steps
            events.append(event)
        completed = [e for e in events if e.event_type == "round_completed"]
        baseline = [e for e in events if e.event_type == "baseline_evaluation"]
        require(len(sources) == len(environments) == 1 and summary["latest_event"] == raw_events[-1]
                and summary["events_recorded"] == len(events) and summary["completed_rounds"] == len(completed)
                and [e.round for e in completed] == list(range(1, len(completed) + 1))
                and ledger["verified_completed_rounds"] == [e.round for e in completed]
                and len(baseline) <= 1 and (not baseline or baseline[0] is events[0] and baseline[0].round == 0)
                and ledger["baseline_verified"] is bool(baseline) and ledger["recorded_optimizer_steps"] == last_steps,
                "Summary and event ledger contradict each other")
        if summary["status"] == "completed":
            protocol_only = (config.training_method == "simulation" and sources == {"synthetic_simulation"}
                             and config.optimizer_steps_per_client_round == config.examples_per_local_step == last_steps == 0
                             and not config.dp_enabled and not config.masking_enabled and not baseline
                             and all(event.metrics.validation_loss is None and event.metrics.training_loss is None for event in events))
            require((bool(baseline) or protocol_only) and len(completed) == config.rounds
                    and all(e.status == "completed" and e.clients_completed == config.num_clients for e in completed)
                    and last_steps == config.rounds * config.num_clients * config.optimizer_steps_per_client_round,
                    "Completed status lacks required rounds or optimizer steps")
        else:
            require(events[-1].status == "failed", "Failed status lacks a failed event")
        approved = None
        adapter = None
        if self.path(paths["approved-metrics"]).is_file():
            raw = self.json(paths["approved-metrics"])
            plan_fields = {"dataset_sha256", "token_plan_sha256", "initial_sft_sha256", "held_out_examples"}
            env_fields = {"torch", "transformers", "peft", "accelerate", "huggingface-hub", "safetensors",
                          "python", "cuda_build", "torchao"}
            weight_bytes = raw.get("preflight_resources",{}).get("fp32_weight_bytes")
            approved = Approved.model_validate({
                **raw, "plan": {k: v for k, v in raw["plan"].items() if k in plan_fields},
                "environment": {k: v for k, v in raw["environment"].items() if k in env_fields},
                "base_parameters": weight_bytes//4 if type(weight_bytes) is int and weight_bytes>0 and weight_bytes%4==0 else None,
            })
            final = completed[-1]
            require(final.metrics.transmitted_uplink_bytes in (None, approved.uplink_payload_bytes)
                    and final.metrics.original_uplink_bytes in (None, approved.fp32_equivalent_payload_bytes)
                    and final.aggregation_max_abs_reference_error in (None, approved.max_abs_aggregation_error)
                    and approved.dp_enabled is config.dp_enabled and approved.masking_enabled is config.masking_enabled,
                    "Approved metrics and round event contradict each other")
            adapter_base = "outputs/adapters/m7_cloud_" + approved.profile.replace("-", "_")
            require(IDENTIFIER.fullmatch(approved.profile), "Invalid adapter profile")
            paths["adapter-metadata"] = f"{adapter_base}/adapter_config.json"
            if self.path(paths["adapter-metadata"]).is_file():
                lora = self.json(paths["adapter-metadata"])
                schema = raw["schema"]
                tensors = schema["tensors"]
                with self.path(f"{adapter_base}/adapter_model.safetensors").open("rb") as stream:
                    size, = struct.unpack("<Q", stream.read(8))
                    require(0 < size <= 1024**2, "Unexpected adapter header size")
                    header = decode(stream.read(size))
                header.pop("__metadata__", None)
                dimensions = {item["name"]: item["shape"] for item in tensors}
                params = sum(math.prod(shape) for shape in dimensions.values())
                require(len(dimensions) == len(tensors) and dimensions == {key: item["shape"] for key,item in header.items()}
                        and all(item["dtype"] == "F32" for item in header.values())
                        and all(item["dtype"] == "float32" for item in tensors)
                        and params == final.trainable_parameters
                        and lora["base_model_name_or_path"] == config.model and lora["revision"] == config.model_revision,
                        "Adapter metadata contradicts schema or run")
                adapter = Adapter(schema_version=schema["version"], tensors=len(tensors), parameters=params,
                                  dtype="float32", sha256=approved.adapter_sha256, rank=lora["r"],
                                  alpha=lora["lora_alpha"], dropout=lora["lora_dropout"], targets=lora["target_modules"],
                                  tensor_schema=[TensorSpec.model_validate(item) for item in tensors])
        artifacts = [Artifact(id=k,path=p,bytes=self.path(p).stat().st_size)
                     for k, p in paths.items() if self.path(p).is_file()]
        failure = ledger.get("failure") or {}
        failure_code = failure.get("code")
        if failure_code not in {"execution_failed","invalid_evidence","incomplete_execution","round_failed"}:
            failure_code = None
        return Run(id=run_id, source=sources.pop(), status=summary["status"], execution_mode=environments.pop(), config=config,
                   rounds_completed=len(completed), steps=last_steps, baseline_verified=bool(baseline),
                   events=events, approved=approved, adapter=adapter, artifacts=artifacts, failure_code=failure_code)

    def overview(self):
        runs = []
        issues = []
        root = self.path(RUNS)
        generated = self.path(f"{GENERATED}/runs")
        history = sorted(root.iterdir()) if root.is_dir() else []
        if generated.is_dir():
            history.extend(directory for directory in sorted(generated.iterdir()) if IDENTIFIER.fullmatch(directory.name)
                           and self.path(f"{GENERATED}/registry/{directory.name}/approved").is_file())
        for directory in history:
            if not directory.is_dir() or not IDENTIFIER.fullmatch(directory.name):
                continue
            try:
                runs.append(self.run(directory))
            except (ValueError, KeyError, IndexError, TypeError, OSError, struct.error):
                issues.append(f"{directory.name}: evidence failed validation. Check its approved files and ledger.")
        comparison = self.compare(runs, issues)
        accepted = [run for run in runs if run.status == "completed" and run.source == "recorded_actual_model"]
        fixture = None
        if self.path(FIXTURE).is_file():
            text = self.read(FIXTURE)
            observations = dict(re.findall(r"^\| (Whole-update clipping|Gaussian noise|Ordinary FP32|Lossless FP64 masked numerators) \| (.+?) \|$", text, re.M))
            if observations:
                fixture = FixtureEvidence(path=FIXTURE, observations=observations)
        return Overview(runs=runs, completed=len(accepted), steps=sum(run.steps for run in accepted),
                        comparison=comparison, issues=issues, fixture=fixture, capabilities=capabilities(fixture))

    def compare(self, runs, issues):
        runs = [r for r in runs if r.source=="recorded_actual_model" and r.status=="completed"
                and r.config.training_method=="dpo" and r.approved is not None
                and not r.config.dp_enabled and not r.config.masking_enabled]
        pairs = []
        for fp32, adaptive in product(runs, repeat=2):
            if fp32.config.transport != "fp32" or adaptive.config.transport != "adaptive_bundle":
                continue
            exclude = {"run_id", "transport"}
            a,b = fp32.approved,adaptive.approved
            identity = ("plan","frozen_base_sha256","reference_sha256","initial_adapter_tensor_sha256")
            if (fp32.config.model_dump(exclude=exclude) != adaptive.config.model_dump(exclude=exclude)
                or not all(getattr(a,key) is not None and getattr(a,key)==getattr(b,key) for key in identity)):
                continue
            left = fp32.events[-1].metrics.transmitted_uplink_bytes
            right = adaptive.events[-1].metrics.transmitted_uplink_bytes
            if not left or not right:
                continue
            pairs.append(Comparison(fp32_run=fp32.id, adaptive_run=adaptive.id, fp32_bytes=left, adaptive_bytes=right,
                                    ratio=left/right, reduction=(1-right/left)*100,
                                    source_paths=[f"{RUNS}/{r.id}/events.jsonl" for r in (fp32,adaptive)]))
        if self.path(COMPARISON).is_file():
            try:
                index = self.json(COMPARISON)
                require(index["schema_version"] == 1, "Unsupported comparison version")
                known = index["profiles"]
                for row in known.values():
                    source = next((r for r in runs if r.id == row["run_id"]), None)
                    if source is None:
                        continue
                    first, last = source.events[0], source.events[-1]
                    require(row["validated_optimizer_steps"] == source.steps and row["completed_rounds"] == source.rounds_completed
                            and all(row[field].get(key) == getattr(event.metrics, key)
                                    for field, event in (("baseline", first), ("final", last))
                                    for key in ("validation_loss", "preference_accuracy", "transmitted_uplink_bytes")),
                            "Comparison profile differs from its event ledger")
                keys = (known["dpo-fp32"]["run_id"], known["dpo-adaptive"]["run_id"])
                pair = next((p for p in pairs if (p.fp32_run,p.adaptive_run)==keys), None)
                if pair is None:
                    return None
                row = index["dpo_comparison"]
                require(row["serialized_uplink_fp32_bytes"] == pair.fp32_bytes
                        and row["serialized_uplink_adaptive_bytes"] == pair.adaptive_bytes
                        and math.isclose(row["compression_ratio"],pair.ratio,rel_tol=1e-10)
                        and math.isclose(row["uplink_reduction_percent"],pair.reduction,abs_tol=1e-9),
                        "Comparison index differs from measured events")
                return pair
            except (ValueError, KeyError, TypeError, OSError):
                issues.append("Consolidated comparison conflicts with source evidence or failed validation.")
                return None
        return pairs[0] if len(pairs)==1 else None


def capabilities(fixture):
    return [
        Capability(id="evidence", label="Recorded evidence", state="available", source="recorded_actual_model",
                   description="Read and compare validated local experiment artifacts.", provenance=RUNS),
        Capability(id="mechanisms", label="Privacy fixture evidence", state="verified" if fixture else "unverified",
                   source="controlled_privacy_fixture" if fixture else "unavailable",
                   description="Controlled clipping, noise and weighted masking evidence.", provenance=fixture.path if fixture else None),
        Capability(id="sandbox", label="Mechanism workbenches", state="available", source="synthetic_simulation",
                   description="Bounded synthetic inputs exercise the existing codec and privacy mechanisms when the local runtimes are available."),
        Capability(id="execution", label="Guarded execution", state="available", source="unavailable",
                   description="Inspect live readiness per profile in Experiment Studio. Actual-model launch requires a passing preflight and confirmation."),
        Capability(id="privacy", label="Formal privacy guarantees", state="unverified", source="unavailable",
                   description="Finite-precision differential privacy and cryptographic secure aggregation remain unverified.",
                   provenance="docs/PRIVACY_RELEASE_CONTRACT.md"),
    ]
