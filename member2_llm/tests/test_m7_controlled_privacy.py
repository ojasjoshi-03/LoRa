"""Numerical fixtures for the pinned privacy bridge. No model loading."""

import json
import math
import struct
import sys

import numpy as np
import pytest
from flwr.common import Parameters
from flwr.common.serde import parameters_from_proto, parameters_to_proto

from experiments.m7_config import profile
from experiments.replay_m6c2 import ROOT
from experiments.run_m7_experiment import EXTENSION, run_experiment
from federated.adapter_schema import AdapterSchema
from federated.controlled_privacy import MASKED_TENSOR_TYPE, FixturePrivacy, FixturePrivacySession
from federated.member3_source import REVISION, load_member3_source
from federated.parameter_utils import (
    compute_weighted_delta_average,
    flower_parameters_to_ndarrays,
    ndarrays_to_flower_parameters,
)


CLIENTS = ("client_0", "client_1")
WEIGHTS = (8, 12)


def bundle(a, z):
    return {"a": np.array(a, dtype=np.float32), "z": np.array(z, dtype=np.float32)}


DELTAS = (bundle([3, 4], [[12]]), bundle([-5, 6], [[-2]]))
ZERO = bundle([0, 0], [[0]])


def schema_for(arrays):
    return AdapterSchema.from_manifest({
        "version": 1,
        "tensors": [{"name": name, "shape": list(value.shape), "dtype": "float32"} for name, value in arrays.items()],
    })


SCHEMA = schema_for(ZERO)


def config(tmp_path, transport="fp32"):
    return profile("dpo", run_id="m74a-fixture", output_dir=tmp_path/"runs", transport=transport)


def unmasked_reduce(updates):
    submitted = [ndarrays_to_flower_parameters(list(update.values())) for update in updates]
    mean = compute_weighted_delta_average(
        [(flower_parameters_to_ndarrays(payload), weight) for payload, weight in zip(submitted, WEIGHTS)]
    )
    return dict(zip(updates[0], mean)), sum(len(tensor) for payload in submitted for tensor in payload.tensors)


def precision_reference(updates):
    left, right = updates
    return {name: (8 * left[name].astype(np.float64) + 12 * right[name].astype(np.float64)) / 20 for name in left}


@pytest.fixture
def masked_round(tmp_path):
    session = FixturePrivacySession(config(tmp_path), FixturePrivacy(masking=True, fixture_seed=41))
    round_ = session.begin_round(SCHEMA, 1, ZERO)
    return session, round_, [(cid, round_.encode_masked(cid, delta)) for cid, delta in zip(CLIENTS, DELTAS)]


def test_pinned_source_and_namespace(tmp_path):
    before = sys.modules.get("privacy")
    upstream = load_member3_source()
    assert sys.modules.get("privacy") is before
    assert REVISION in upstream.dp.__name__
    with pytest.raises(ValueError, match=REVISION):
        load_member3_source(tmp_path)
    clipped = upstream.dp.clip_update(DELTAS[0], 6.5)
    assert math.sqrt(sum(float(np.sum(v.astype(np.float64)**2)) for v in clipped.values())) == 6.5
    for key in clipped:
        np.testing.assert_array_equal(clipped[key], DELTAS[0][key] * 0.5)
    for inputs in (ZERO, clipped):
        untouched = upstream.dp.clip_update(inputs, 6.5)
        for name in inputs:
            assert untouched[name].tobytes() == inputs[name].tobytes()
            assert not np.shares_memory(untouched[name], inputs[name])


def test_bit_exact_disabled_and_existing_unmasked_flower_reducer(tmp_path):
    session = FixturePrivacySession(config(tmp_path), FixturePrivacy())
    round_ = session.begin_round(SCHEMA, 1, ZERO)
    first = bundle([-0., 4], [[12]])
    inputs = first, DELTAS[1]
    clean = [round_.process_delta(client, delta) for client, delta in zip(CLIENTS, inputs)]
    for delta, result in zip(inputs, clean):
        for name in delta:
            assert result[name].tobytes() == delta[name].tobytes()
            assert not np.shares_memory(delta[name], result[name])
    aggregate, wire_bytes = unmasked_reduce(clean)
    output = round_.complete_unmasked(aggregate)
    expected = precision_reference(inputs)
    error = max(np.max(np.abs(output[k] - expected[k])) for k in output)
    assert error < 5e-7
    print(f"Original FP32 Flower: {wire_bytes} bytes, max reference error {error:.12g}")


def test_noise_scale_and_distinct_client_and_round_streams(tmp_path):
    session = FixturePrivacySession(config(tmp_path), FixturePrivacy(2., .25, fixture_seed=104))
    zeros = {"w": np.zeros(50000, dtype=np.float32)}
    schema = schema_for(zeros)
    round1 = session.begin_round(schema, 1, zeros)
    first = [round1.process_delta(cid, zeros) for cid in CLIENTS]
    mean, _ = unmasked_reduce(first)
    round2 = session.begin_round(schema, 2, round1.complete_unmasked(mean))
    second = [round2.process_delta(cid, zeros) for cid in CLIENTS]
    values = np.array([record["w"] for record in first + second])
    std = values.std(axis=1, ddof=1)
    correlation = np.max(np.abs(np.corrcoef(values) - np.eye(4)))
    assert np.max(np.abs(std - .5)) < .01
    assert correlation < .02
    assert all(not np.array_equal(values[i], values[j]) for i in range(4) for j in range(i))
    print(f"Independent fixture sigma .5: sample std {std}, max abs correlation {correlation:.12g}")


def test_masked_lossless_flower_payload_and_exactly_one_weight(masked_round):
    session, round_, submissions = masked_round
    assert all(p.tensor_type == MASKED_TENSOR_TYPE for _, p in submissions)
    with pytest.raises(ValueError, match="ordinary"):
        flower_parameters_to_ndarrays(submissions[0][1])
    for cid, parameters in submissions:
        binding, body = parameters.tensors
        assert json.loads(binding)["weight"] == session.weights[cid]
        assert body.startswith(b"\x1f\x8b")
        decoded = session.upstream.communication.decode_payload(body)
        assert all(value.dtype == np.float64 for value in decoded.values())
    transported = []
    proto_sizes = []
    for cid, parameters in submissions:
        message = parameters_to_proto(parameters)
        serialized = message.SerializeToString()
        proto_sizes.append(len(serialized))
        transported.append((cid, parameters_from_proto(type(message).FromString(serialized))))
    result, wire_bytes = round_.complete_masked(reversed(transported))
    expected = precision_reference(DELTAS)
    error = max(np.max(np.abs(result[k] - expected[k])) for k in result)
    assert error < 2e-7
    assert not np.allclose(result["a"], (8**2 * DELTAS[0]["a"] + 12**2 * DELTAS[1]["a"]) / 20)
    assert sum(len(tensor) for _, blob in submissions for tensor in blob.tensors) == wire_bytes
    sizes = [[len(tensor) for tensor in blob.tensors] for _, blob in submissions]
    print(f"Masked lossless Flower: binding/body bytes {sizes}, total {wire_bytes}, "
          f"protobuf sizes {proto_sizes}, max error {error:.12g}")


def test_clipping_noise_and_masking_use_processed_unweighted_deltas(tmp_path):
    entropy = 181
    session = FixturePrivacySession(config(tmp_path), FixturePrivacy(6.5, .125, True, entropy))
    round_ = session.begin_round(SCHEMA, 1, ZERO)
    submitted = [(cid, round_.encode_masked(cid, delta)) for cid, delta in zip(CLIENTS, DELTAS)]
    expected_updates = []
    for index, delta in enumerate(DELTAS):
        scale = min(1., 6.5 / math.sqrt(sum(float((v.astype(np.float64)**2).sum()) for v in delta.values())))
        rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(1, 0, index)))
        expected_updates.append({
            name: (value * scale).astype(np.float32) + rng.normal(0, 6.5*.125, value.shape).astype(np.float32)
            for name, value in delta.items()
        })
    result, _ = round_.complete_masked(submitted)
    expected = precision_reference(expected_updates)
    error = max(np.max(np.abs(result[k] - expected[k])) for k in result)
    assert error < 5e-7
    print(f"Clipping/noise then lossless masking: max independent aggregate error {error:.12g}")


@pytest.mark.parametrize("edit", ["client", "round", "run", "schema_sha256", "weight", "transport", "truncated"])
def test_payload_binding_and_malformed_rejection(masked_round, edit):
    session, round_, submissions = masked_round
    client, payload = submissions[0]
    header, body = payload.tensors
    if edit not in ("transport", "truncated"):
        value = json.loads(header)
        value[edit] = "invalid"
        header = json.dumps(value).encode()
    if edit == "truncated":
        body = body[:12]
    forged = Parameters([header, body], "adaptive_bundle" if edit == "transport" else payload.tensor_type)
    with pytest.raises((ValueError, EOFError)):
        round_.complete_masked([(client, forged), submissions[1]])
    assert session._last_global is None


@pytest.mark.parametrize("roster", ["missing", "duplicate", "unexpected"])
def test_roster_abort_preserves_last_accepted_adapter(masked_round, roster):
    session, first, submissions = masked_round
    accepted, _ = first.complete_masked(submissions)
    second = session.begin_round(SCHEMA, 2, accepted)
    evidence = [(cid, second.encode_masked(cid, delta)) for cid, delta in zip(CLIENTS, DELTAS)]
    failure = {
        "missing": evidence[:1],
        "duplicate": [evidence[0], evidence[0]],
        "unexpected": [evidence[0], ("not_in_roster", evidence[1][1])],
    }[roster]
    with pytest.raises(ValueError, match="every client exactly once"):
        second.complete_masked(failure)
    with pytest.raises(ValueError, match="no longer active"):
        second.complete_masked(evidence)
    for name in accepted:
        assert session._last_global[name].tobytes() == accepted[name].tobytes()
        assert not np.shares_memory(session._last_global[name], accepted[name])


@pytest.mark.parametrize("edit", ["order", "name", "shape", "dtype", "nonfinite", "overflow"])
def test_rejects_invalid_decoded_arrays(masked_round, edit):
    session, round_, submissions = masked_round
    cid, payload = submissions[0]
    header, body = payload.tensors
    data = session.upstream.communication.decode_payload(body)
    altered = {
        "order": dict(reversed(list(data.items()))),
        "name": {"bad": data["a"], "z": data["z"]},
        "shape": {**data, "a": np.zeros(3)},
        "dtype": {**data, "a": data["a"].astype(np.float32)},
        "nonfinite": {**data, "a": np.array([np.nan, np.inf])},
        "overflow": {**data, "a": np.full(2, np.finfo(np.float64).max)},
    }[edit]
    altered_body = session.upstream.communication.prepare_payload(altered)
    with pytest.raises(ValueError):
        round_.complete_masked([(cid, Parameters([header, altered_body], payload.tensor_type)), submissions[1]])
    assert session._last_global is None


def test_invalid_input_rejected_before_noise_or_cast(tmp_path):
    session = FixturePrivacySession(config(tmp_path), FixturePrivacy(2., .25))
    round_ = session.begin_round(SCHEMA, 1, ZERO)
    for invalid in (
        dict(reversed(list(ZERO.items()))),
        {"a": ZERO["a"].astype(np.float64), "z": ZERO["z"]},
        {"a": np.array([1, np.inf], dtype=np.float32), "z": ZERO["z"]},
    ):
        with pytest.raises(ValueError):
            round_.process_delta(CLIENTS[0], invalid)


def test_finite_fp32_candidate_overflow_aborts(tmp_path):
    session = FixturePrivacySession(config(tmp_path), FixturePrivacy())
    global_adapter = bundle([3e38, 3e38], [[3e38]])
    round_ = session.begin_round(SCHEMA, 1, global_adapter)
    outputs = [round_.process_delta(cid, global_adapter) for cid in CLIENTS]
    mean, _ = unmasked_reduce(outputs)
    assert all(np.isfinite(v).all() for v in mean.values())
    with pytest.raises(ValueError, match="candidate cannot be represented"):
        round_.complete_unmasked(mean)
    assert session._last_global is None


def test_small_update_preserved_or_rejected_explicitly(tmp_path):
    session = FixturePrivacySession(config(tmp_path), FixturePrivacy(masking=True, fixture_seed=41))
    initial = {"w": np.zeros(1, dtype=np.float32)}
    schema = schema_for(initial)
    round_ = session.begin_round(schema, 1, initial)
    update = {"w": np.full(1, 1e-9, dtype=np.float32)}
    submissions = [(cid, round_.encode_masked(cid, update)) for cid in CLIENTS]
    candidate, _ = round_.complete_masked(submissions)
    assert candidate["w"][0] != 0
    np.testing.assert_allclose(candidate["w"], update["w"], rtol=2e-7, atol=0)
    second = session.begin_round(schema, 2, candidate)
    with pytest.raises(ValueError, match="precision envelope"):
        second.encode_masked(CLIENTS[0], {"w": np.full(1, 1e-30, dtype=np.float32)})
    print(f"Masking preserved 1e-9 as {candidate['w'][0]:.12g}; rejected 1e-30.")


def test_saved_tinyllama_header_only():
    path = ROOT / "outputs/adapters/m2_sft_adapter/adapter_model.safetensors"
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        assert 0 < length < 2**20
        header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    schema = AdapterSchema.from_manifest({
        "version": 1, "tensors": [
            {"name": name, "shape": entry["shape"], "dtype": {"F32": "float32"}[entry["dtype"]]}
            for name, entry in sorted(header.items())
        ],
    })
    assert (len(schema.names), schema.parameter_count) == (88, 1_126_400)
    assert [tensor.shape for tensor in schema.tensors if tensor.name.endswith("v_proj.lora_B.weight")] == [(256, 8)] * 22


@pytest.mark.parametrize("privacy", [FixturePrivacy(1., .25), FixturePrivacy(masking=True), FixturePrivacy(1., .25, True)])
def test_active_adaptive_incompatible_and_live_rejected(tmp_path, privacy):
    with pytest.raises(ValueError, match="lossless"):
        run_experiment(config(tmp_path, "adaptive_bundle"), fixture_privacy=privacy, backends={"dpo": pytest.fail})
    with pytest.raises(ValueError, match="injected fixture"):
        run_experiment(config(tmp_path), fixture_privacy=privacy)
    assert not (tmp_path/"runs").exists()


@pytest.mark.parametrize("bound,multiplier", [(0., .25), (1., 0.), (1., None), (None, .25), (math.inf, .25)])
def test_explicit_positive_noise_config(bound, multiplier):
    with pytest.raises(ValueError, match="positive"):
        FixturePrivacy(bound, multiplier)


def test_integrated_controlled_rounds_and_telemetry(tmp_path):
    def backend(resolved, emit, session):
        emit({"event": "prepared", "adapter_schema": SCHEMA.to_manifest()})
        emit({"event": "baseline", "evaluation": {"round": 0, "dpo_loss": 2.}})
        current = ZERO
        for number in (1, 2):
            round_ = session.begin_round(SCHEMA, number, current)
            submissions = []
            for cid, delta in zip(CLIENTS, DELTAS):
                emit({"event": "optimizer_step", "round": number, "client": cid, "processed_examples": 1})
                submissions.append((cid, round_.encode_masked(cid, delta)))
            current, wire_bytes = round_.complete_masked(submissions)
            emit({"event": "round_completed", "evaluation": {"round": number, "dpo_loss": 1.5},
                  "aggregation": {
                      "round": number, "num_clients": 2, "total_examples": 20,
                      "use_adaptive_compression": False, "uplink_payload_bytes": wire_bytes,
                      "client_metrics": {cid: {"dpo_loss": .01, "fixture_seed": 9321, "mask": "secret"} for cid in CLIENTS},
                  }})
        return {"status": "PASS"}
    result = run_experiment(config(tmp_path), backends={"dpo": backend}, lock_path=tmp_path/"lock",
                            fixture_privacy=FixturePrivacy(masking=True, fixture_seed=9321))
    assert result["status"] == "completed"
    events = (tmp_path/"runs"/"m74a-fixture"/"events.jsonl").read_text()
    assert all(key not in events for key in ("seed", "9321", "secret", "rng_state"))
    for event in map(json.loads, events.splitlines()):
        assert event["configuration"]["masking_enabled"] is True
        assert event["configuration"]["compression"] == "masked_lossless"
        assert event["configuration"]["dp_enabled"] is False
        assert event["data_source"] == "synthetic"
        assert event["metrics"]["training_loss"] is None
        assert event["metrics"]["compression_ratio"] is None
        assert event["extensions"][EXTENSION]["controlled_privacy"]["upstream_revision"] == REVISION
