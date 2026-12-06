import ast
import hashlib
import json
import zipfile

import pytest

from cloud import build_colab_package
from cloud import build_m6c2_package as bundle
from cloud import colab_runner as b4
from cloud import federated_colab_runner as c2


def test_federated_gates_reject_old_budget_and_keep_b4_thresholds():
    host = {
        "total_ram_bytes": 12 * b4.GIB, "available_ram_bytes": 9 * b4.GIB,
        "free_disk_bytes": 10 * b4.GIB, "memory_load_pct": 25,
    }
    gpu = {"free_vram_bytes": 8 * b4.GIB}
    old = b4.resource_decision(host, "cuda:0", gpu)
    new = b4.resource_decision(host, "cuda:0", gpu, extra_host_bytes=c2.EXTRA_HOST_BYTES, extra_vram_bytes=c2.EXTRA_VRAM_BYTES)
    assert not new["resource_blockers"]
    assert new["memory_budget"]["required_available_ram_bytes"] == old["memory_budget"]["required_available_ram_bytes"] + b4.GIB // 2
    assert new["required_free_vram_bytes"] == old["required_free_vram_bytes"] + b4.GIB // 4
    host["available_ram_bytes"] = old["memory_budget"]["required_available_ram_bytes"]
    gpu["free_vram_bytes"] = old["required_free_vram_bytes"]
    assert not b4.resource_decision(host, "cuda:0", gpu)["resource_blockers"]
    assert len(b4.resource_decision(host, "cuda:0", gpu, extra_host_bytes=c2.EXTRA_HOST_BYTES,
                                    extra_vram_bytes=c2.EXTRA_VRAM_BYTES)["resource_blockers"]) == 2


def test_fp32_export_remains_available_after_adaptive_worker_failure(tmp_path):
    (tmp_path / "preflight.json").write_text('{"status":"READY"}')
    fp32 = tmp_path / "fp32"
    adapter = fp32 / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture adapter")
    (fp32 / "measured_metrics.json").write_text('{"status":"PASS"}')
    (fp32 / "experiment_report.md").write_text("fixture result")
    adaptive = tmp_path / "adaptive"
    adaptive.mkdir()
    (adaptive / "progress.jsonl").write_text('{"event":"optimizer_step"}\n{"event":')
    c2.record_interruption(tmp_path, {"status": "PARTIAL", "reason": "Simulated host memory guard."})
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["modes"] == {"fp32": "PASS", "adaptive": "PARTIAL"}
    failed = json.loads((adaptive / "measured_metrics.json").read_text())
    assert failed["recorded_optimizer_steps"] == 1 and failed["step_count_is_lower_bound"]
    for mode in c2.MODES:
        output = tmp_path / f"{mode}.zip"
        c2.export_mode(tmp_path, mode, output)
        with zipfile.ZipFile(output) as archive:
            assert archive.testzip() is None
            assert ("adapter/adapter_model.safetensors" in archive.namelist()) == (mode == "fp32")
            assert all(".." not in name for name in archive.namelist())
            assert (not any(name.startswith("fp32/") for name in archive.namelist()))


def test_m6c2_package_allowlist_bundles_original_inputs_and_no_model_weights(tmp_path):
    output = tmp_path / "package.zip"
    bundle.build_package(output)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(bundle.INPUTS) | set(bundle.ISOLATED_INITS)
        weights = [name for name in archive.namelist() if name.endswith(".safetensors")]
        assert weights == ["outputs/adapters/m2_sft_adapter/adapter_model.safetensors"]
        assert hashlib.sha256(archive.read(weights[0])).hexdigest() == c2.SFT_SHA256
        data = json.loads(archive.read("data/preferences/m6b2_hh_rlhf_subset.json"))
        assert [len(data["splits"][split]["records"]) for split in ("train", "test")] == [20, 5]
        assert archive.read("cloud/requirements-m6c2.txt").decode().splitlines() == [
            "-r requirements-colab.txt", "flwr==1.37.0",
        ]
        notebook = json.loads(archive.read("EDI_TinyLlama_Federated_DPO.ipynb"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                assert cell["outputs"] == [] and cell["execution_count"] is None
                ast.parse("".join(cell["source"]))
        for name in archive.namelist():
            if name.endswith(".py"):
                ast.parse(archive.read(name).decode(), filename=name)
    with pytest.raises(FileExistsError):
        bundle.build_package(output)
