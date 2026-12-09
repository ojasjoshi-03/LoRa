"""Offline ZIP, contract and reference checks without the ML stack."""

import ast
import hashlib
import io
import json
import stat
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from cloud.build_m7_package import CAUSAL_LOSS_SHA256, INPUTS, PACKAGE_METADATA, build_package
from cloud import m7_colab_runner
from cloud.m7_archive import MANIFEST, checked_members, extract_package, safe_member
from cloud.m7_colab_runner import EXPORT_FILES, RUNS, approved_export, attempt_name, export_diagnostics
from cloud.m7_diagnostics import Diagnostics
from cloud.m7_profiles import ASSET_HASHES, DISABLED_PROFILE, PROFILES, SOURCES, VRAM, cloud_profile
from experiments.m7_config import load_member1_management, validate_config
from experiments.replay_m6c2 import ROOT, load_member1_telemetry
from experiments.run_m7_experiment import EXTENSION, ExecutionEvidence, EventRejected, run_experiment


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    path = tmp_path_factory.mktemp("m7-package") / "package.zip"
    build_package(path, member1_repo=ROOT.parent/"federated-learning-engine",
                  member3_repo=ROOT.parent/"privacy-preservation-model")
    return path.read_bytes()


def test_exact_package_and_notebook(package, tmp_path):
    payload = checked_members(package)
    assert set(payload) == set(INPUTS) | set(PACKAGE_METADATA) | {MANIFEST, "docs/PRIVACY_RELEASE_CONTRACT.md"}
    manifest = json.loads(payload[MANIFEST])
    assert manifest["upstream_sources"] == SOURCES and manifest["disabled_profiles"] == [DISABLED_PROFILE]
    assert all(not any(token in name.casefold() for token in (".git", "\\", "venv", "cloud_assets")) for name in payload)
    assert all(hashlib.sha256(payload[path.as_posix()]).hexdigest() == value for path, value in ASSET_HASHES.items())
    assert hashlib.sha256(payload["evaluation/causal_lm.py"]).hexdigest() == CAUSAL_LOSS_SHA256
    notebook = json.loads(payload["EDI_M7_Integrated_Backend_v3.ipynb"])
    assert notebook["nbformat"] == 4 and len(notebook["cells"]) == 11
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["execution_count"] is None and not cell["outputs"]
    target = extract_package(package, tmp_path/"isolated")
    assert (target/"cloud/requirements-m7.txt").is_file()
    completed = subprocess.run([sys.executable, "-B", "-m", "cloud.m7_colab_runner", "--help"],
                               cwd=target, capture_output=True, check=True, text=True)
    assert "trusted-sft-noise" in completed.stdout


@pytest.mark.parametrize("name", ["../outside", "C:/outside", "x\\outside", "/outside", "a/../out", "a/CON.txt"])
def test_rejects_unsafe_paths(name):
    assert not safe_member(name)


def test_rejects_zip_symlink_before_creating_destination(tmp_path):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as bundle:
        entry = zipfile.ZipInfo(MANIFEST)
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        bundle.writestr(entry, b"{}")
    destination = tmp_path/"extract"
    with pytest.raises(ValueError, match="Unsafe"):
        extract_package(output.getvalue(), destination)
    assert not destination.exists()


def test_bounded_profiles_and_privacy_flags():
    member1_config, _ = load_member1_management(ROOT.parent/"federated-learning-engine")
    dpos = []
    for name in PROFILES:
        config = cloud_profile(name, run_id=name, output_dir=RUNS)
        assert validate_config(config, member1_config, cloud_profile_name=name) == config
        assert config["device"] == "cuda:0" and config["rounds"] == 1 and config["num_clients"] == 2
        assert VRAM == 7_889_854_464 and config["resources"]["min_free_ram_bytes"] == 9_232_031_744
        for field in ("dp_enabled", "masking_enabled"):
            with pytest.raises(ValueError):
                validate_config(config | {field: True}, member1_config, cloud_profile_name=name)
        if config["training_method"] == "dpo":
            dpos.append({key: value for key, value in config.items() if key not in ("run_id", "transport")})
    assert dpos[0] == dpos[1]
    with pytest.raises(ValueError, match="disabled"):
        cloud_profile(DISABLED_PROFILE, run_id="disabled", output_dir=RUNS)


def test_export_is_public_only_and_allowlisted(tmp_path):
    with pytest.raises(ValueError, match="disabled"):
        approved_export(DISABLED_PROFILE, tmp_path, tmp_path/"blocked.zip")
    output = tmp_path/"result.zip"
    for name in EXPORT_FILES:
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test fixture")
    (tmp_path/"resolved_config.json").write_text(json.dumps(cloud_profile("sft-fp32", run_id="sft-fp32", output_dir=RUNS)))
    (tmp_path/"summary.json").write_text('{"status":"failed"}')
    with pytest.raises(ValueError, match="completed"):
        approved_export("sft-fp32", tmp_path, output)
    (tmp_path/"summary.json").write_text('{"status":"completed"}')
    metrics = {"profile": "sft-fp32", "dp_enabled": False, "masking_enabled": False,
               "adapter_sha256": hashlib.sha256(b"test fixture").hexdigest()}
    (tmp_path/"approved_metrics.json").write_text(json.dumps(metrics))
    (tmp_path/"private_diagnostic.txt").write_text("never export")
    approved_export("sft-fp32", tmp_path, output)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None and set(archive.namelist()) == set(EXPORT_FILES)


def test_independent_fp32_audit_detects_bad_candidate():
    file = ROOT/"federated/strategy.py"
    definition = next(node for node in ast.parse(file.read_text()).body
                      if isinstance(node, ast.FunctionDef) and node.name == "verify_fp32_aggregate")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(file), "exec"), namespace)
    audit = namespace["verify_fp32_aggregate"]
    previous = [np.array([2.], dtype=np.float32)]
    inputs = [([np.array([4.], dtype=np.float32)], 8), ([np.array([-1.], dtype=np.float32)], 12)]
    assert audit(previous, inputs, [np.array([3.])], [np.array([1.])]) == 0.
    with pytest.raises(AssertionError):
        audit(previous, inputs, [np.array([4.])], [np.array([1.])])


@pytest.mark.parametrize("case,counts", [
    ("zero", [(0, 0)]), ("partial", [(0, 0), (1, 1)]), ("success", [(0, 0), (2, 2), (4, 2)]),
])
def test_step_ledger_cumulative_and_per_round(tmp_path, case, counts):
    from types import SimpleNamespace

    from experiments.m7_config import profile

    telemetry = load_member1_telemetry(ROOT.parent/"federated-learning-engine")
    cfg = profile("dpo", run_id="example", output_dir=tmp_path)
    schema = SimpleNamespace(parameter_count=4)
    ledger = ExecutionEvidence(telemetry, cfg, tmp_path, fixture=True, schema_loader=lambda _: schema)
    if case != "zero":
        ledger.accept({"event": "prepared", "adapter_schema": {}})
        ledger.accept({"event": "baseline", "evaluation": {"round": 0, "dpo_loss": 1.0}})
        for number in range(1, 3):
            for cid in cfg["expected_roster"]:
                ledger.accept({"event": "optimizer_step", "round": number, "client": cid, "processed_examples": 1})
                if case == "partial":
                    break
            if case == "partial":
                break
            ledger.accept({
                "event": "round_completed", "evaluation": {"round": number, "dpo_loss": 1.1},
                "aggregation": {"round": number, "num_clients": 2, "total_examples": 20,
                                "use_adaptive_compression": False, "uplink_payload_bytes": 10,
                                "client_metrics": dict.fromkeys(cfg["expected_roster"], {})},
            })
    summary = ledger.finish({"status": "PASS"}, None)
    events = [json.loads(line) for line in (tmp_path/"events.jsonl").read_text().splitlines()]
    extensions = [event["extensions"][EXTENSION] for event in events]
    assert [(e["recorded_optimizer_steps"], e["round_optimizer_steps"]) for e in extensions] == counts
    assert summary["extensions"][EXTENSION]["recorded_optimizer_steps"] == counts[-1][0]
    assert summary["status"] == ("completed" if case == "success" else "failed")


def test_cloud_dpo_accepts_tinyllama_and_rejects_tiny_gpt2_schema(tmp_path):
    from types import SimpleNamespace

    telemetry = load_member1_telemetry(ROOT.parent/"federated-learning-engine")
    config = cloud_profile("dpo-fp32", run_id="dpo-fp32", output_dir=RUNS)
    schemas = [SimpleNamespace(names=range(4), parameter_count=128),
               SimpleNamespace(names=range(88), parameter_count=1_126_400)]
    ledger = ExecutionEvidence(telemetry, config, tmp_path, fixture=False, schema_loader=lambda _: schemas.pop(0))
    with pytest.raises(EventRejected, match="Unexpected adapter"):
        ledger.accept({"event": "prepared", "adapter_schema": {}})
    ledger.accept({"event": "prepared", "adapter_schema": {}})
    assert len(ledger.schema.names) == 88


def test_structural_diagnostics_and_privacy_guard(tmp_path, monkeypatch):
    from experiments.m7_config import profile

    diagnostics = Diagnostics(ROOT, "outside")
    monkeypatch.setenv("TEST_API_KEY", "environment-secret")
    try:
        with diagnostics.phase("model_and_adapter_load"):
            private_record = "private training row"
            raise RuntimeError(f"{private_record} and user=training-token")
    except RuntimeError as error:
        diagnostics.capture(error)
    serialized = json.dumps(diagnostics.report())
    failure, = diagnostics.report()["failures"]
    assert failure["phase"] == "model_and_adapter_load" and failure["exception_type"] == "RuntimeError"
    assert failure["traceback"]
    assert not any(secret in serialized for secret in ("environment-secret", "private training row", "training-token"))
    config = profile("sft", run_id="trusted", output_dir=tmp_path)
    with pytest.raises(ValueError, match="private diagnostics"):
        run_experiment(config, experimental_noise={}, cloud_diagnostics=diagnostics)
    evidence = ExecutionEvidence(None, config, tmp_path, fixture=False, trusted_no_export=True)
    assert evidence.finish(None, None)["privacy_budget"] is None
    assert not list(tmp_path.iterdir())


def test_retry_and_diagnostic_export_are_isolated(tmp_path, monkeypatch):
    import os

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m7_colab_runner, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "platform", "linux")
    selected = "sft-fp32"
    for attempt in ("initial", "retry-2"):
        control = m7_colab_runner.CONTROL / attempt_name(selected, attempt)
        control.mkdir(parents=True)
        (control/"preflight.json").write_text("{}")
    calls = []

    def failed_worker(command, directory, on_failure, **kwargs):
        calls.append((command, directory))
        on_failure({"status": "FAIL", "reason": "Worker exited without measurements."})
        return 1

    monkeypatch.setattr(m7_colab_runner.cloud, "monitor_worker", failed_worker)
    def run(attempt):
        monkeypatch.setattr(sys, "argv", ["m7", "run", "--profile", selected, "--attempt", attempt])
        with pytest.raises(SystemExit) as stopped:
            m7_colab_runner.main()
        return stopped.value.code

    assert run("initial") == 1 and run("initial") == 2 and run("retry-2") == 1
    assert len(calls) == 2 and calls[0][1] != calls[1][1]
    assert calls[1][0][-1] == "retry-2"
    (calls[1][1]/"private.log").write_text(os.environ.get("USERNAME", "private"))
    output = tmp_path/"diagnostic.zip"
    export_diagnostics(selected, calls[1][1], RUNS/"sft-fp32--retry-2", output, attempt="retry-2")
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {"control/preflight.json", "control/worker.json", "control/attempt.started"}
    with pytest.raises(ValueError):
        export_diagnostics(DISABLED_PROFILE, calls[1][1], RUNS/selected, tmp_path/"forbidden.zip")
    with pytest.raises(ValueError):
        attempt_name(selected, "../other")


def test_resource_recheck_rejects_host_or_cuda_shortfall(monkeypatch):
    cfg = cloud_profile("sft-fp32", run_id="gate", output_dir=RUNS)
    monkeypatch.setattr(m7_colab_runner.cloud, "check_optional_torchao", lambda: None)
    monkeypatch.setattr(m7_colab_runner, "version", m7_colab_runner.CLOUD_PINS.__getitem__)
    limits = cfg["resources"]
    host = {"available_ram_bytes": limits["min_free_ram_bytes"], "free_disk_bytes": limits["min_free_disk_bytes"],
            "memory_load_pct": 84}
    blockers = []
    monkeypatch.setattr(m7_colab_runner.cloud, "checked_resources",
                        lambda *args, **kwargs: ({"host": host, "resource_blockers": blockers}, {}))
    assert m7_colab_runner.check_resources(cfg)[0]["host"] is host
    blockers.append("CUDA requirement failed")
    with pytest.raises(RuntimeError, match="CUDA requirement failed"):
        m7_colab_runner.check_resources(cfg)
    blockers.clear()
    host["available_ram_bytes"] -= 1
    with pytest.raises(RuntimeError, match="host limits"):
        m7_colab_runner.check_resources(cfg)
