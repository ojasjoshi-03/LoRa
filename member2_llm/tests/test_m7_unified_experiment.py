import __future__
import ast
import json
from dataclasses import dataclass
from math import prod
from types import SimpleNamespace

import pytest

from experiments.m7_config import load_member1_management, profile, validate_config
from experiments.replay_m6c2 import ROOT, load_member1_telemetry, validate_experiment_event
from experiments.run_m7_experiment import EXTENSION, MEMBER1_DEFAULT, run_experiment


def source_definitions(path, names, namespace, *, class_name=None):
    """Exercise real pure boundaries with injected primitives and no ML imports."""
    nodes = ast.parse((ROOT / path).read_text(encoding="utf-8")).body
    if class_name:
        nodes = next(node.body for node in nodes if isinstance(node, ast.ClassDef) and node.name == class_name)
    selected = [node for node in nodes if getattr(node, "name", None) in names]
    assert len(selected) == len(names)
    code = compile(ast.Module(body=selected, type_ignores=[]), path, "exec", flags=__future__.annotations.compiler_flag)
    exec(code, namespace)
    return namespace


@pytest.fixture(scope="module")
def config_type():
    return load_member1_management(MEMBER1_DEFAULT)[0]


@pytest.fixture(scope="module")
def schema_loader():
    schema = source_definitions(
        "federated/adapter_schema.py", ("AdapterTensor", "AdapterSchema"), {"dataclass": dataclass, "prod": prod},
    )
    return schema["AdapterSchema"].from_manifest


def make_config(tmp_path, method="sft", transport="fp32"):
    return profile(method, run_id="m7-fixture", output_dir=tmp_path / "runs", transport=transport)


@pytest.mark.parametrize("method,rounds", [("sft", 1), ("dpo", 2)])
def test_validate_only_profiles(tmp_path, config_type, method, rounds):
    config = validate_config(make_config(tmp_path, method), config_type)
    assert config["rounds"] == rounds and config["optimizer_steps_per_client_round"] == 1
    assert (config["reference_sha256"] is not None) == (method == "dpo")
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("field,value", [
    ("rounds", 3), ("num_clients", 3), ("optimizer_steps_per_client_round", 2),
    ("dp_enabled", True), ("masking_enabled", True), ("model", "arbitrary/model"),
    ("transport", "unversioned"), ("run_id", "../escape"),
])
def test_unsupported_configs_rejected(tmp_path, config_type, field, value):
    config = make_config(tmp_path) | {field: value}
    with pytest.raises(ValueError):
        validate_config(config, config_type)
    assert not (tmp_path / "runs").exists()


def emit_fixture(config, emit, *, complete=True, duplicate=False):
    emit({"event": "prepared", "adapter_schema": {
        "version": 1, "tensors": [{"name": "fixture.lora", "shape": [2], "dtype": "float32"}],
    }})
    loss_key = "validation_loss" if config["training_method"] == "sft" else "dpo_loss"
    emit({"event": "baseline", "evaluation": {"round": 0, loss_key: 2.0}})
    if not complete:
        return {"status": "PASS", "returncode": 0}
    for round_num in range(1, config["rounds"] + 1):
        for cid in config["expected_roster"]:
            emit({"event": "optimizer_step", "round": round_num, "client": cid, "processed_examples": 1})
        loss = "loss" if config["training_method"] == "sft" else "dpo_loss"
        adaptive = config["transport"] == "adaptive_bundle"
        event = {
            "event": "round_completed", "evaluation": {"round": round_num, loss_key: 1.5},
            "aggregation": {
                "round": round_num, "num_clients": 2, "total_examples": sum(config["aggregation_weights"].values()),
                "use_adaptive_compression": adaptive, "uplink_payload_bytes": 20 if adaptive else 40,
                "client_metrics": {
                    cid: {loss: 1.0, "uncompressed_flower_bytes": 20, "raw_prompts": ["fixture sensitive"]}
                    for cid in config["expected_roster"]
                },
            },
        }
        emit(event)
        if duplicate:
            emit(event)
    return {"status": "PASS"}


@pytest.mark.parametrize("method,transport", [("sft", "fp32"), ("dpo", "adaptive_bundle")])
def test_dispatch_and_central_evaluation_telemetry(tmp_path, schema_loader, method, transport):
    config = make_config(tmp_path, method, transport)
    backends = {name: pytest.fail for name in ("sft", "dpo")}
    backends[method] = emit_fixture
    result = run_experiment(config, backends=backends, schema_loader=schema_loader, lock_path=tmp_path / "lock")
    assert result["status"] == "completed"
    assert result["extensions"][EXTENSION]["recorded_optimizer_steps"] == 2 * config["rounds"]
    assert result["completed_rounds"] == config["rounds"]
    raw = (tmp_path / "runs/m7-fixture/events.jsonl").read_text()
    events = list(map(json.loads, raw.splitlines()))
    assert "fixture sensitive" not in raw
    assert all(e["model"] == "injected_fixture" and e["data_source"] == "synthetic" for e in events)
    assert events[0]["event_type"] == "baseline_evaluation" and events[0]["metrics"]["training_loss"] is None
    final = events[-1]
    assert final["metrics"]["validation_loss"] == 1.5 and final["metrics"]["training_loss"] == 1.0
    assert final["metrics"]["elapsed_seconds"] is None
    assert final["metrics"]["compression_ratio"] == (2.0 if transport == "adaptive_bundle" else 1.0)
    assert final["extensions"][EXTENSION]["processed_examples_by_client"] == {"client_0": 1, "client_1": 1}
    dirty = json.loads(json.dumps(final))
    dirty["extensions"][EXTENSION]["noise_seed"] = 42
    with pytest.raises(ValueError, match="Forbidden"):
        validate_experiment_event(load_member1_telemetry(MEMBER1_DEFAULT), dirty, source="synthetic", extension=EXTENSION)


@pytest.mark.parametrize("case", ["zero_exit", "duplicate_round", "failed_round", "empty_evaluation"])
def test_incomplete_or_failed_runs_never_pass(tmp_path, schema_loader, case):
    def backend(config, emit):
        if case == "failed_round":
            emit_fixture(config, emit, complete=False)
            emit({"event": "round_failed", "round": 1})
            return {"status": "PASS", "returncode": 0}
        def deliver(event):
            if case == "empty_evaluation" and event["event"] == "round_completed":
                event["evaluation"].pop("validation_loss")
            emit(event)

        return emit_fixture(config, deliver, complete=case != "zero_exit", duplicate=case == "duplicate_round")

    result = run_experiment(make_config(tmp_path), backends={"sft": backend},
                            schema_loader=schema_loader, lock_path=tmp_path / "lock")
    assert result["status"] == "failed" and result["extensions"][EXTENSION]["failure"]
    assert result["completed_rounds"] == (1 if case == "duplicate_round" else 0)
    assert result["failed_rounds"] == 1


def test_run_collision_and_single_active_lock(tmp_path, schema_loader):
    config = make_config(tmp_path)
    lock = tmp_path / "lock"
    args = {"backends": {"sft": emit_fixture}, "schema_loader": schema_loader, "lock_path": lock}
    lock.touch()
    with pytest.raises(FileExistsError):
        run_experiment(config, **args)
    lock.unlink()
    run_experiment(config, **args)
    with pytest.raises(FileExistsError):
        run_experiment(config, **args)
    assert not lock.exists()


@pytest.mark.parametrize("ids,failures", [
    (["client_0", "client_0"], []), (["client_0", "unknown"], []), (["client_0"], []),
    (["client_0", "client_1"], ["failed"]),
])
def test_real_strategy_roster_boundary_aborts(ids, failures):
    methods = source_definitions("federated/strategy.py", ("_check_roster",), {}, class_name="FedAvgLoRADelta")
    state = SimpleNamespace(expected_client_counts={"client_0": 5, "client_1": 5}, current_global_ndarrays=[[3.0]])
    with pytest.raises(RuntimeError, match="expected roster"):
        methods["_check_roster"](state, [(SimpleNamespace(cid=cid), None) for cid in ids], failures)
    assert state.current_global_ndarrays == [[3.0]]


def test_real_candidate_commit_is_atomic_when_reference_check_fails():
    commit = source_definitions("federated/strategy.py", ("_commit_candidate",),
                                {"ndarrays_to_flower_parameters": lambda arrays: tuple(map(tuple, arrays))},
                                class_name="FedAvgLoRADelta")["_commit_candidate"]
    state = SimpleNamespace(current_global_ndarrays=[[3.0]], latest_aggregated_delta=[[1.0]], round_history=[])

    def reject(*args):
        raise ValueError("fixture comparison failed")

    with pytest.raises(ValueError, match="comparison failed"):
        commit(state, [[4.0]], [[1.0]], {"round": 1}, reject)
    assert state.current_global_ndarrays == [[3.0]] and state.latest_aggregated_delta == [[1.0]]
    assert state.round_history == []
    assert commit(state, [[4.0]], [[1.0]], {"round": 1}, None) == ((4.0,),)
    assert state.current_global_ndarrays == [[4.0]]


@pytest.mark.parametrize("adaptive", [False, True])
def test_real_proxy_forwards_already_subtracted_delta(adaptive):
    scalar = SimpleNamespace(Code=SimpleNamespace(OK=0), Status=lambda *args: args,
                             FitRes=lambda **kwargs: SimpleNamespace(**kwargs))
    boundaries = source_definitions("federated/client.py", ("fit",), {
        "flwr_common": scalar, "flower_parameters_to_ndarrays": lambda arrays: arrays,
        "ndarrays_to_flower_parameters": lambda arrays: ("fp32", arrays),
        "adaptive_bundle_to_flower_parameters": lambda payload: ("adaptive_bundle", payload),
    }, class_name="LocalClientProxy")
    incoming, updated = [[3.0, 5.0]], [[4.0, 7.0]]
    delta = [[local - global_ for local, global_ in zip(updated[0], incoming[0])]]
    client = SimpleNamespace(use_adaptive_compression=adaptive, last_compressed_payload=b"fixture bundle",
                             fit=lambda arrays, cfg: (delta, 5, {}))
    response = boundaries["fit"](SimpleNamespace(client=client), SimpleNamespace(parameters=incoming, config={}), None)
    # The transport packages the delta returned by the core client without subtracting again.
    assert response.parameters == (("adaptive_bundle", b"fixture bundle") if adaptive else ("fp32", [[1.0, 2.0]]))
