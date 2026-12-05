import json
import struct
import sys
from types import SimpleNamespace

import pytest

from experiments import capture_m6b4_metrics as capture


def resources(*, available=9, load=20, disk=20):
    return {
        "available_ram_bytes": int(available * capture.GIB), "total_ram_bytes": 12 * capture.GIB,
        "memory_load_pct": load, "free_disk_bytes": disk * capture.GIB, "logical_cpus": 12,
    }


def test_budget_charges_fp32_residency_workspace_and_system_reserve():
    budget = capture.memory_budget(1_100_048_384, 12 * capture.GIB)
    assert budget["fp32_weight_bytes"] == 4_400_193_536
    assert budget["required_available_ram_bytes"] == budget["fp32_weight_bytes"] + 4 * capture.GIB
    assert capture.resource_blockers(resources(available=3.6, load=68), budget)
    assert not capture.resource_blockers(resources(), budget)


@pytest.mark.parametrize("pressure", [{"load": 85}, {"disk": 0}])
def test_other_preflight_thresholds_block_even_with_enough_ram(pressure):
    assert capture.resource_blockers(resources(**pressure), capture.memory_budget(1, 12 * capture.GIB))


def test_tensor_header_parser_does_not_need_tensor_payload(tmp_path):
    path = tmp_path / "header_only.safetensors"
    entry = {"dtype": "F32", "shape": [256, 8], "data_offsets": [0, 8192]}
    header = json.dumps({"v_proj.lora_B.weight": entry, "__metadata__": {"format": "pt"}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    assert capture.tensor_headers(path) == {"v_proj.lora_B.weight": entry}


def test_worker_with_run_requested_records_partial_without_loading_weights(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        set_num_threads=lambda _: None, set_num_interop_threads=lambda _: None,
    ))
    monkeypatch.setattr(capture, "tokenizer_preflight", lambda: ([], 2, {"base_parameters": 1_100_048_384}))
    monkeypatch.setattr(capture, "system_resources", lambda: resources(available=3.6, load=68))
    monkeypatch.setattr(capture, "peak_process_memory", lambda: 1024)

    def unexpected_training(*args):
        pytest.fail("The worker attempted to load weights after a blocked preflight.")

    monkeypatch.setattr(capture, "run_step", unexpected_training)
    args = SimpleNamespace(run=True, output=tmp_path / "metrics.json", adapter_output=tmp_path / "adapter")
    capture.worker(args)
    result = json.loads(args.output.read_text())
    assert result["status"] == "PARTIAL"
    assert result["model_weights_loaded"] is False
    assert result["completed_optimizer_steps"] == 0
    assert result["peak_process_working_set_bytes"] == 1024
    assert not args.adapter_output.exists()


def test_supervisor_terminates_its_worker_under_memory_pressure(tmp_path, monkeypatch):
    class Worker:
        terminated = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def poll(self):
            return 1 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self):
            assert self.terminated

    process = Worker()
    monkeypatch.setattr(capture.subprocess, "Popen", lambda command: process)
    monkeypatch.setattr(capture, "system_resources", lambda: resources(available=0.75, load=92))
    args = SimpleNamespace(output=tmp_path / "metrics.json", adapter_output=tmp_path / "adapter")
    capture.supervise(args)
    result = json.loads(args.output.read_text())
    assert process.terminated
    assert result["status"] == "PARTIAL"
    assert result["resources_at_abort"]["memory_load_pct"] == 92
    assert not args.adapter_output.exists()
