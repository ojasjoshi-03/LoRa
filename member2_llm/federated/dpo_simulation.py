"""Batch-one federated DPO using the existing Flower LoRA delta transport."""

import hashlib
import json
import math
import time

import numpy as np
import torch
from flwr.common import Code
from flwr.server import Server, SimpleClientManager
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from compression.serializer import deserialize_adaptive_bundle
from federated.adapter_schema import AdapterSchema
from federated.client import MODEL_LOCK, LocalClientProxy, LoRADeltaClient
from federated.parameter_utils import (
    ADAPTIVE_BUNDLE_TENSOR_TYPE,
    compute_lora_delta,
    flower_parameters_to_adaptive_bundle,
    flower_parameters_to_ndarrays,
    lora_dict_to_ndarrays,
    ndarrays_to_lora_dict,
)
from federated.strategy import FedAvgLoRADelta


def _array_digest(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(array.tobytes())
    return digest.hexdigest()


def _reference_digest(cache):
    records = [(pair.prompt, pair.chosen, pair.rejected, scores) for pair, scores in cache.items()]
    return hashlib.sha256(json.dumps(sorted(records), allow_nan=False).encode()).hexdigest()


class DPOLoRADeltaClient(LoRADeltaClient):
    def __init__(self, cid, trainer, pairs, *, adapter_schema, use_adaptive_compression, on_event=None):
        super().__init__(
            cid=cid, num_examples=len(pairs), adapter_schema=adapter_schema,
            use_adaptive_compression=use_adaptive_compression,
        )
        self.trainer = trainer
        self.pairs = tuple(pairs)
        self.on_event = on_event

    def _fit_local(self, parameters, current_round):
        pair_index = (current_round - 1) % len(self.pairs)
        with MODEL_LOCK:
            global_adapter = ndarrays_to_lora_dict(parameters, self.parameter_keys)
            set_peft_model_state_dict(self.trainer.model, global_adapter)
            # Each update starts a fresh local AdamW step. Neither client inherits momentum.
            self.trainer.optimizer.state.clear()
            metrics = self.trainer.step(self.pairs[pair_index])
            if self.on_event is not None:
                self.on_event({
                    "event": "optimizer_step", "round": current_round, "client": self.cid,
                    "local_pair_index": pair_index, **metrics,
                })
            local_adapter = get_peft_model_state_dict(self.trainer.model)
            self.adapter_schema.validate_tensors(local_adapter)
            delta = compute_lora_delta(local_adapter, global_adapter)
            arrays, _ = lora_dict_to_ndarrays(delta)
        delta_norm = math.sqrt(sum(float(np.square(array, dtype=np.float64).sum()) for array in arrays))
        if not math.isfinite(delta_norm) or delta_norm <= 0:
            raise ValueError(f"{self.cid} produced an invalid DPO delta.")
        return arrays, self.num_examples, {
            **metrics, "optimizer_steps": 1, "local_pair_index": pair_index, "delta_norm": delta_norm,
            "received_adapter_sha256": _array_digest(parameters),
            "reference_sha256": _reference_digest(self.trainer.reference_scores),
        }


class _AuditedDPOFedAvg(FedAvgLoRADelta):
    def __init__(self, *, client_counts, reference_sha256, **kwargs):
        super().__init__(**kwargs)
        self.client_counts = client_counts
        self.reference_sha256 = reference_sha256
        self.round_started = {}

    def configure_fit(self, server_round, parameters, client_manager):
        self.round_started[server_round] = time.perf_counter()
        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(self, server_round, results, failures):
        if failures or len(results) != len(self.client_counts):
            raise RuntimeError(f"DPO round {server_round} requires every client to finish successfully.")
        start = self.current_global_ndarrays
        incoming_digest = _array_digest(start)
        updates, counts, payload_sizes = [], [], {}
        for proxy, fit in results:
            if (
                fit.status.code != Code.OK or fit.num_examples != self.client_counts[proxy.cid]
                or proxy.cid in payload_sizes
                or fit.metrics.get("optimizer_steps") != 1
                or fit.metrics.get("received_adapter_sha256") != incoming_digest
                or fit.metrics.get("reference_sha256") != self.reference_sha256
            ):
                raise RuntimeError(f"DPO round {server_round} received inconsistent data from {proxy.cid}.")
            wire = fit.parameters
            payload_sizes[proxy.cid] = sum(map(len, wire.tensors))
            if self.use_adaptive_compression:
                bundle = deserialize_adaptive_bundle(flower_parameters_to_adaptive_bundle(wire))
                decoded = self.adaptive_policy.decompress(bundle)
                self.adapter_schema.validate_tensors(decoded)
                arrays, _ = lora_dict_to_ndarrays(decoded)
            else:
                if wire.tensor_type == ADAPTIVE_BUNDLE_TENSOR_TYPE:
                    raise ValueError("Uncompressed DPO received a compressed update.")
                arrays = flower_parameters_to_ndarrays(wire)
                self.adapter_schema.validate_arrays(arrays)
            updates.append(arrays)
            counts.append(fit.num_examples)

        expected_delta = [
            np.average(np.stack(tensors).astype(np.float64), axis=0, weights=counts)
            for tensors in zip(*updates)
        ]
        expected_global = [array.astype(np.float64) + delta for array, delta in zip(start, expected_delta)]
        aggregate, metrics = super().aggregate_fit(server_round, results, failures)
        observed_global = flower_parameters_to_ndarrays(aggregate)
        for actual, expected in zip(observed_global, expected_global):
            np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
        for actual, expected in zip(self.latest_aggregated_delta, expected_delta):
            np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
        wire_bytes = sum(payload_sizes.values())
        fp32_bytes = sum(
            fit.metrics["uncompressed_flower_bytes"] if self.use_adaptive_compression else payload_sizes[proxy.cid]
            for proxy, fit in results
        )
        self.round_history[-1].update(
            uplink_payload_bytes=wire_bytes, client_payload_bytes=payload_sizes,
            fp32_equivalent_payload_bytes=fp32_bytes, compression_ratio=fp32_bytes / wire_bytes,
            compression_reduction_pct=100 * (1 - wire_bytes / fp32_bytes),
            global_before_sha256=incoming_digest, global_after_sha256=_array_digest(observed_global),
            reference_max_abs_error=max(
                float(np.max(np.abs(actual - expected)))
                for actual, expected in zip(observed_global, expected_global)
            ),
            delta_reference_max_abs_error=max(
                float(np.max(np.abs(actual - expected)))
                for actual, expected in zip(self.latest_aggregated_delta, expected_delta)
            ),
        )
        return aggregate, metrics


def run_federated_dpo(
    trainer, initial_adapter, partitions, held_out, *, use_adaptive_compression, num_rounds=2, on_event=None,
):
    """Run independent local DPO steps and evaluate global LoRA against one frozen reference."""
    if len(partitions) != 2 or any(not shard for shard in partitions) or not held_out or num_rounds < 1:
        raise ValueError("DPO simulation needs two nonempty clients, held-out data, and at least one round.")
    active_pairs = [shard[i % len(shard)] for shard in partitions for i in range(num_rounds)] + list(held_out)
    all_pairs = [pair for shard in partitions for pair in shard] + list(held_out)
    if len(set(all_pairs)) != len(all_pairs):
        raise ValueError("DPO client partitions and held-out tokenized pairs must be disjoint.")
    if any(pair not in trainer.reference_scores for pair in active_pairs):
        raise ValueError("Every scheduled training and evaluation pair needs frozen reference scores.")
    start = time.perf_counter()
    schema = AdapterSchema.from_state_dict(initial_adapter)
    initial, _ = lora_dict_to_ndarrays(initial_adapter)
    reference = dict(trainer.reference_scores)
    reference_sha256 = _reference_digest(reference)
    evaluation = []

    def evaluate_global(server_round, parameters, _config):
        schema.validate_arrays(parameters)
        with MODEL_LOCK:
            set_peft_model_state_dict(trainer.model, ndarrays_to_lora_dict(parameters, schema.names))
            metrics = trainer.evaluate(held_out, include_ties=True)
        evaluation.append({"round": server_round, "evaluated_pairs": len(held_out), **metrics})
        if server_round:
            row = strategy.round_history[-1]
            row["runtime_sec"] = time.perf_counter() - strategy.round_started[server_round]
            if on_event is not None:
                on_event({"event": "round_completed", "aggregation": row, "evaluation": evaluation[-1]})
        elif on_event is not None:
            on_event({"event": "baseline", "evaluation": evaluation[-1]})
        return metrics["dpo_loss"], metrics

    with MODEL_LOCK, torch.no_grad():
        set_peft_model_state_dict(trainer.model, initial_adapter)
        if any(tuple(trainer.score(pair).tolist()) != reference[pair] for pair in dict.fromkeys(active_pairs)):
            raise ValueError("Frozen reference scores do not match the initial adapter.")
    counts = {f"client_{i}": len(shard) for i, shard in enumerate(partitions)}
    strategy = _AuditedDPOFedAvg(
        initial_ndarrays=initial, adapter_schema=schema,
        client_counts=counts, reference_sha256=reference_sha256,
        use_adaptive_compression=use_adaptive_compression, evaluate_fn=evaluate_global,
    )
    manager = SimpleClientManager()
    for cid, shard in zip(counts, partitions):
        client = DPOLoRADeltaClient(
            cid, trainer, shard, adapter_schema=schema, use_adaptive_compression=use_adaptive_compression,
            on_event=on_event,
        )
        manager.register(LocalClientProxy(cid=cid, client=client))
    server = Server(client_manager=manager, strategy=strategy)
    server.set_max_workers(1)
    server.fit(num_rounds=num_rounds, timeout=None)
    if [row["round"] for row in strategy.round_history] != list(range(1, num_rounds + 1)):
        raise RuntimeError("The DPO simulation did not complete all rounds.")
    if [row["round"] for row in evaluation] != list(range(num_rounds + 1)):
        raise RuntimeError("The global held-out evaluation did not cover every round.")
    final = strategy.current_global_ndarrays
    with MODEL_LOCK, torch.no_grad():
        try:
            set_peft_model_state_dict(trainer.model, initial_adapter)
            if reference != trainer.reference_scores or any(
                tuple(trainer.score(pair).tolist()) != reference[pair] for pair in dict.fromkeys(active_pairs)
            ):
                raise RuntimeError("The frozen DPO reference audit failed.")
        finally:
            set_peft_model_state_dict(trainer.model, ndarrays_to_lora_dict(final, schema.names))
    norm = math.sqrt(sum(float(np.square(a.astype(np.float64) - b).sum()) for a, b in zip(final, initial)))
    if not math.isfinite(norm) or norm <= 0:
        raise RuntimeError("Federated DPO did not produce a finite, nonzero global LoRA update.")
    return {
        "mode": "adaptive" if use_adaptive_compression else "fp32", "rounds": strategy.round_history,
        "evaluation": evaluation, "client_sample_counts": counts, "adapter_schema": schema.to_manifest(),
        "reference_sha256": reference_sha256, "reference_pairs": len(reference),
        "reference_scores_unchanged": True, "initial_adapter_sha256": _array_digest(initial),
        "final_adapter_sha256": _array_digest(final), "global_update_l2_norm": norm,
        "total_uplink_payload_bytes": sum(row["uplink_payload_bytes"] for row in strategy.round_history),
        "runtime_sec": time.perf_counter() - start,
    }
