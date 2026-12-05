import ast
import json
import stat
import zipfile
from importlib.metadata import PackageNotFoundError

import pytest

from cloud import build_colab_package as package
from cloud import colab_runner as cloud


def host(available=10, total=12):
    return {
        "total_ram_bytes": total * cloud.GIB, "available_ram_bytes": available * cloud.GIB,
        "memory_load_pct": 100 * (total - available) // total,
        "free_disk_bytes": 20 * cloud.GIB,
    }


def test_cloud_gpu_gate_requires_both_host_ram_and_vram():
    enough = {"free_vram_bytes": 8 * cloud.GIB}
    assert not cloud.resource_decision(host(), "cuda:0", enough)["resource_blockers"]
    assert cloud.resource_decision(host(5), "cuda:0", enough)["resource_blockers"]
    assert cloud.resource_decision(host(), "cuda:0", {"free_vram_bytes": 6 * cloud.GIB})["resource_blockers"]
    assert cloud.resource_decision(host(), "cuda:0")["resource_blockers"]
    assert not cloud.resource_decision(host(), "cpu")["resource_blockers"]
    assert cloud.resource_decision(host(), "cpu")["required_free_vram_bytes"] is None


def test_linux_resource_probe_respects_nested_cgroup(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 16777216 kB\nMemAvailable: 12582912 kB\n")
    membership = tmp_path / "membership"
    membership.write_text("0::/session/worker\n")
    groups = tmp_path / "cgroup"
    (groups / "session/worker").mkdir(parents=True)
    for group, limit, current in (
        (groups, "max", 1),
        (groups / "session", str(10 * cloud.GIB), 3),
        (groups / "session/worker", str(9 * cloud.GIB), 4),
    ):
        (group / "memory.max").write_text(limit)
        (group / "memory.current").write_text(str(current * cloud.GIB))
    result = cloud.linux_resources(tmp_path, meminfo=meminfo, cgroup=groups, membership=membership)
    assert result["total_ram_bytes"] == 9 * cloud.GIB
    assert result["available_ram_bytes"] == 5 * cloud.GIB


def test_attempt_marker_is_exclusive(tmp_path):
    cloud.claim_attempt(tmp_path)
    with pytest.raises(FileExistsError):
        cloud.claim_attempt(tmp_path)


def test_archive_is_allowlisted_and_notebook_code_parses_offline(tmp_path):
    output = tmp_path / "package.zip"
    package.build(output)
    with zipfile.ZipFile(output) as bundle:
        assert bundle.testzip() is None
        assert set(bundle.namelist()) == set(package.INPUTS) | set(package.PACKAGE_INITS)
        for item in bundle.infolist():
            assert stat.S_ISREG(item.external_attr >> 16)
            if item.filename.endswith(".py"):
                ast.parse(bundle.read(item).decode("utf-8"), filename=item.filename)
        for name, stub in package.PACKAGE_INITS.items():
            assert bundle.read(name) == stub
        adapter = "outputs/adapters/m2_sft_adapter/adapter_model.safetensors"
        assert bundle.read(adapter) == (package.ROOT / adapter).read_bytes()
        notebook = json.loads(bundle.read("EDI_TinyLlama_DPO_Training.ipynb"))
        assert notebook["nbformat"] == 4
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None and cell["outputs"] == []
                ast.parse("".join(cell["source"]))
        requirements = bundle.read("cloud/requirements-colab.txt").decode()
        assert not any(line.lower().startswith(("torch", "-e")) for line in requirements.splitlines())
    with pytest.raises(FileExistsError):
        package.build(output)


def test_failed_export_contains_diagnostics_without_adapter(tmp_path):
    cloud.export_outcome(tmp_path, {"status": "PARTIAL", "reason": "Insufficient host memory."})
    result = json.loads((tmp_path / "measured_metrics.json").read_text())
    assert result["status"] == "PARTIAL"
    assert "Insufficient host memory." in (tmp_path / "experiment_report.md").read_text()
    assert not (tmp_path / "adapter").exists()


@pytest.mark.parametrize("installed", ["0.10.0", "0.16.0rc1", "unknown"])
def test_incompatible_torchao_blocks_resource_check_before_model_import(tmp_path, monkeypatch, installed):
    monkeypatch.setattr(cloud, "version", lambda name: installed if name == "torchao" else pytest.fail(name))
    with pytest.raises(RuntimeError, match="pip uninstall -y torchao"):
        cloud.checked_resources(tmp_path, "cuda:0")


def test_torchao_absent_or_at_peft_minimum_passes_metadata_check(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(cloud, "version", missing)
    assert cloud.check_optional_torchao() is None
    monkeypatch.setattr(cloud, "version", lambda name: "0.16.0")
    assert cloud.check_optional_torchao() == "0.16.0"
