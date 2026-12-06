"""Full TinyLlama adapter schema with generated deltas, never model execution."""

import logging
import math
import tracemalloc
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from safetensors.numpy import load_file

from experiments import m7_backends, run_m7_experiment
from experiments.m7_config import profile
from experiments.replay_m6c2 import ROOT
from federated.adapter_schema import AdapterSchema
from federated.client import LoRADeltaClient
from federated.controlled_privacy import FixturePrivacy, FixturePrivacySession
from federated.experimental_noise import EXTRA_RAM_BYTES, GaussianPostDelta, validate_opt_in
from federated.gaussian_accounting import ideal_gaussian_bound
from federated.parameter_utils import compute_weighted_delta_average, ndarrays_to_flower_parameters, flower_parameters_to_ndarrays


OPTIONS = {"trusted_no_export": True, "clipping_bound": 1.5, "noise_multiplier": .4}
CLIENTS = ("client_0", "client_1")


def schema_for(arrays):
    return AdapterSchema.from_manifest({"version": 1, "tensors": [
        {"name": name, "shape": list(value.shape), "dtype": "float32"} for name, value in arrays.items()
    ]})


def test_ideal_gaussian_observation_and_composition():
    def accounting(observation, **options):
        return ideal_gaussian_bound(**({
            "clipping_bound": 2., "noise_multiplier": 1., "weights": (8, 12),
            "releases": 2, "delta": 1e-6, "observation": observation,
        } | options))

    aggregate = accounting("trusted_aggregate")
    individual = accounting("individual_noisy_updates")
    assert aggregate.sensitivity == pytest.approx(2.4)
    assert aggregate.standard_deviation == pytest.approx(math.sqrt(4*(64+144)/400))
    assert aggregate.composed_rho == pytest.approx(36/13)
    assert individual.sensitivity == pytest.approx(4)
    assert individual.standard_deviation == pytest.approx(2)
    assert individual.composed_rho == pytest.approx(4)
    expected = 36/13 + math.sqrt((144/13) * math.log(1e6))
    assert aggregate.conditional_epsilon == pytest.approx(expected)
    assert accounting("trusted_aggregate", releases=1).composed_rho == pytest.approx(18/13)
    assert accounting("trusted_aggregate", noise_multiplier=2).composed_rho == pytest.approx(9/13)
    with pytest.raises(ValueError, match="No bound"):
        accounting("raw_individual_updates")
    for invalid in ({"delta": 1}, {"weights": [8, 0]}, {"releases": True}, {"noise_multiplier": 0}):
        with pytest.raises(ValueError):
            accounting("trusted_aggregate", **invalid)


@pytest.mark.parametrize("method,transport", [("sft", "adaptive_bundle"), ("dpo", "fp32")])
def test_experimental_gates(tmp_path, method, transport):
    config = profile(method, run_id="blocked", output_dir=tmp_path, transport=transport)
    with pytest.raises(ValueError, match="SFT FP32"):
        validate_opt_in(config, OPTIONS)
    config = profile("sft", run_id="blocked", output_dir=tmp_path)
    for invalid in ({"trusted_no_export": False}, {"noise_multiplier": 0}, {"noise_multiplier": 1e100},
                    {"clipping_bound": float("nan")}, {"seed": 42}, {"masking": True}):
        with pytest.raises(ValueError):
            validate_opt_in(config, OPTIONS | invalid)


def test_experimental_client_applies_noise_boundary_and_keeps_default_exact(monkeypatch):
    arrays = [np.array([-0., 1., 2.], dtype=np.float32)]
    schema = schema_for({"w": arrays[0]})
    def local(*args):
        return [arrays[0].copy()], 5, {"loss": .123}
    client = LoRADeltaClient(cid="client_0", num_examples=5, adapter_schema=schema)
    monkeypatch.setattr(client, "_fit_local", local)
    ordinary, _, ordinary_metrics = client.fit(arrays, {"server_round": 1})
    assert ordinary[0].tobytes() == arrays[0].tobytes() and ordinary_metrics["loss"] == .123
    config = profile("sft", run_id="synthetic-hook", output_dir="outputs")
    client.experimental_noise = GaussianPostDelta(config, OPTIONS)
    noisy, weight, private_metrics = client.fit(arrays, {"server_round": 1})
    assert weight == 5 and private_metrics == {}
    assert not np.shares_memory(noisy[0], arrays[0]) and not np.array_equal(noisy[0], arrays[0])
    with pytest.raises(ValueError, match="repeated"):
        client.fit(arrays, {"server_round": 1})
    with pytest.raises(ValueError, match="adaptive"):
        client.fit(arrays, {"use_adaptive_compression": True})


def test_trusted_execution_gates_resource_and_writes_no_metrics(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_m7_experiment, "ROOT", tmp_path)
    cfg = profile("sft", run_id="internal-test", output_dir="outputs")
    observed = {}

    def preflight(config, directory):
        observed["min_free_ram_bytes"] = config["resources"]["min_free_ram_bytes"]

    def backend(config, emit, *, experimental_noise):
        schema = AdapterSchema.from_manifest({
            "version": 1, "tensors": [{"name": f"w{i:02d}", "shape": [12800], "dtype": "float32"} for i in range(88)],
        })
        emit({"event": "prepared", "adapter_schema": schema.to_manifest()})
        emit({"event": "baseline", "evaluation": {"round": 0, "validation_loss": 12345.}})
        print("private diagnostics")
        logging.warning("private log diagnostics")
        for client in CLIENTS:
            experimental_noise(schema, [np.ones(t.shape, dtype=np.float32) for t in schema.tensors], client, 1)
            emit({"event": "optimizer_step", "round": 1, "client": client, "processed_examples": 1})
        emit({"event": "round_completed", "evaluation": {"round": 1, "validation_loss": 23456.},
              "aggregation": {"round": 1, "num_clients": 2, "total_examples": 10,
                              "use_adaptive_compression": False, "uplink_payload_bytes": 99123,
                              "client_metrics": dict.fromkeys(CLIENTS, {"loss": 34567.})}})
        return {"status": "PASS", "final_lora_dict": {"w": "private adapter"}}

    monkeypatch.setattr(m7_backends, "execute_sft", backend)
    monkeypatch.setattr(m7_backends, "preflight_runtime", preflight)
    result = run_m7_experiment.run_experiment(cfg, experimental_noise=OPTIONS, lock_path=tmp_path/"lock")
    assert result == {"status": "completed", "mode": "trusted_sft_experimental_noise", "privacy_budget": None}
    assert observed["min_free_ram_bytes"] == cfg["resources"]["min_free_ram_bytes"] + EXTRA_RAM_BYTES
    assert "private" not in capsys.readouterr().out
    directory = Path("outputs/internal-test")
    assert {p.name for p in directory.iterdir()} == {"resolved_config.json", "experimental_config.json"}
    assert all("12345" not in p.read_text() and "23456" not in p.read_text() and "99123" not in p.read_text()
               for p in directory.iterdir())


def test_full_schema_processing_and_transport(tmp_path, monkeypatch):
    # The fixed entropy here is injected only for reproducible generated fixtures.
    monkeypatch.setattr("federated.experimental_noise.secrets.randbits", lambda bits: 20261207)
    tracemalloc.start()
    start = perf_counter()
    try:
        path = ROOT / "outputs/adapters/m2_sft_adapter/adapter_model.safetensors"
        adapter = dict(sorted(load_file(path).items()))
        schema = schema_for(adapter)
        assert (len(schema.names), schema.parameter_count) == (88, 1_126_400)
        assert [entry.shape for entry in schema.tensors if entry.name.endswith("v_proj.lora_B.weight")] == [(256, 8)] * 22
        config = profile("sft", run_id="full-schema-synthetic", output_dir=tmp_path)
        config["aggregation_weights"] = dict(zip(CLIENTS, (8, 12)))
        processor = GaussianPostDelta(config, OPTIONS)
        unmasked = FixturePrivacySession(config, FixturePrivacy())
        plain = unmasked.begin_round(schema, 1, adapter)
        masked = FixturePrivacySession(config, FixturePrivacy(masking=True, fixture_seed=42))
        protected = masked.begin_round(schema, 1, adapter)

        rng = np.random.default_rng(417)
        ordinary_submissions = []
        masked_submissions = []
        processed_clients = []
        plain_bytes = 0
        norms = []
        observed_sigmas = []
        for cid, weight in zip(CLIENTS, (8, 12)):
            generated = [rng.normal(.001, .003, value.shape).astype(np.float32) for value in adapter.values()]
            norm = math.sqrt(math.fsum(float(np.sum(x*x, dtype=np.float64)) for x in generated))
            clipped_scale = OPTIONS["clipping_bound"] / norm
            assert clipped_scale < 1
            clipped = processor._dp.clip_update(
                {name: x.astype(np.float64) for name, x in zip(schema.names, generated)}, OPTIONS["clipping_bound"],
            )
            observed = math.sqrt(math.fsum(float(np.vdot(x, x)) for x in clipped.values()))
            assert observed == pytest.approx(1.5, rel=2e-13)
            norms.append((norm, observed))
            noisy = processor(schema, generated, cid, 1)
            residual = [x.astype(np.float64) - clipped[name] for name, x in zip(schema.names, noisy)]
            sigma = math.sqrt(math.fsum(float(np.vdot(x, x)) for x in residual)/schema.parameter_count)
            assert sigma == pytest.approx(.6, abs=.003)
            observed_sigmas.append(sigma)
            del generated, clipped, residual
            post = dict(zip(schema.names, noisy))
            transmitted = ndarrays_to_flower_parameters(list(plain.process_delta(cid, post).values()))
            plain_bytes += sum(map(len, transmitted.tensors))
            ordinary_submissions.append((flower_parameters_to_ndarrays(transmitted), weight))
            del transmitted
            masked_submissions.append((cid, protected.encode_masked(cid, post)))
            processed_clients.append(noisy)
        ordinary = plain.complete_unmasked(dict(zip(schema.names, compute_weighted_delta_average(ordinary_submissions))))
        del ordinary_submissions
        result, masked_bytes = protected.complete_masked(masked_submissions)
        schema.validate_arrays(list(result.values()))
        plain_error = masked_error = 0.
        for i, name in enumerate(schema.names):
            target = adapter[name].astype(np.float64) + (
                8*processed_clients[0][i].astype(np.float64) + 12*processed_clients[1][i].astype(np.float64)
            ) / 20.
            plain_error = max(plain_error, float(np.max(np.abs(ordinary[name] - target))))
            masked_error = max(masked_error, float(np.max(np.abs(result[name] - target))))
        assert plain_error < 3e-7 and masked_error < 2e-7
        _, peak = tracemalloc.get_traced_memory()
        print(f"Full schema synthetic: norms {norms}; noise RMS {observed_sigmas}; "
              f"FP32 bytes {plain_bytes}, masked bytes {masked_bytes}; "
              f"max global errors {plain_error:.12g}, {masked_error:.12g}; "
              f"elapsed {perf_counter()-start:.3f}s; peak traced memory {peak} bytes.")
    finally:
        tracemalloc.stop()
