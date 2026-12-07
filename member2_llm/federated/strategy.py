from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import flwr.common as flwr_common
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from federated.adapter_schema import AdapterSchema
from federated.parameter_utils import (
    compute_weighted_delta_average,
    ndarrays_to_flower_parameters,
    flower_parameters_to_ndarrays,
    ADAPTIVE_BUNDLE_TENSOR_TYPE,
    flower_parameters_to_adaptive_bundle,
    lora_dict_to_ndarrays,
)
from compression.adaptive_policy import AdaptiveCompressionPolicy
from compression.serializer import deserialize_adaptive_bundle


class FedAvgLoRADelta(FedAvg):
    """
    Flower FedAvg strategy customized for federated LoRA delta updates.

    Architectural Formula:
        global_lora[p] = global_lora[p] + sum( (n_i / N_total) * delta_i[p] for client i )

    Clients send their local delta updates (delta = local_lora - global_lora).
    The server weights each client's delta by its sample count n_i and accumulates
    the resulting weighted average directly into the server's global LoRA weights.

    Supports optional, disabled-by-default adaptive compression (use_adaptive_compression=True):
    Deserializes adaptive bundles, reconstructs floating-point tensors, verifies keys and shapes,
    and then executes the weighted FedAvg formula.
    """

    def __init__(
        self,
        *,
        initial_parameters: Optional[flwr_common.Parameters] = None,
        initial_ndarrays: Optional[List[np.ndarray]] = None,
        parameter_keys: Optional[List[str]] = None,
        min_fit_clients: int = 2,
        min_available_clients: int = 2,
        min_evaluate_clients: int = 0,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 0.0,
        use_adaptive_compression: bool = False,
        adaptive_pruning_sparsity: float = 0.50,
        adaptive_policy: Optional[AdaptiveCompressionPolicy] = None,
        adapter_schema: Optional[AdapterSchema] = None,
        expected_client_counts: Optional[Dict[str, int]] = None,
        audit_fp32: bool = False,
        **kwargs,
    ):
        if initial_parameters is not None:
            init_params = initial_parameters
            self.current_global_ndarrays: List[np.ndarray] = [
                arr.copy() for arr in flower_parameters_to_ndarrays(initial_parameters)
            ]
        elif initial_ndarrays is not None:
            self.current_global_ndarrays = [arr.copy() for arr in initial_ndarrays]
            init_params = ndarrays_to_flower_parameters(self.current_global_ndarrays)
        else:
            raise ValueError("Either initial_parameters or initial_ndarrays must be provided.")

        if adapter_schema is not None:
            if parameter_keys is not None and tuple(parameter_keys) != adapter_schema.names:
                raise ValueError("Server parameter_keys must match the adapter schema order.")
            adapter_schema.validate_arrays(self.current_global_ndarrays)
            parameter_keys = list(adapter_schema.names)
        self.adapter_schema = adapter_schema
        if expected_client_counts is not None and (
            adapter_schema is None or not expected_client_counts
            or any(type(n) is not int or n <= 0 for n in expected_client_counts.values())
        ):
            raise ValueError("Strict rounds require a schema and positive integer roster weights.")
        self.expected_client_counts = dict(expected_client_counts) if expected_client_counts is not None else None
        if audit_fp32 and (use_adaptive_compression or expected_client_counts is None):
            raise ValueError("The FP32 reference audit requires the strict uncompressed strategy.")
        self.audit_fp32 = audit_fp32

        super().__init__(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            initial_parameters=init_params,
            **kwargs,
        )

        self.parameter_keys = parameter_keys
        self.use_adaptive_compression = use_adaptive_compression
        self.adaptive_pruning_sparsity = adaptive_pruning_sparsity
        if adaptive_policy is not None:
            self.adaptive_policy = adaptive_policy
        elif use_adaptive_compression:
            self.adaptive_policy = AdaptiveCompressionPolicy(pruning_sparsity=adaptive_pruning_sparsity)
        else:
            self.adaptive_policy = None
        self.round_history: List[Dict[str, Any]] = []
        self.latest_aggregated_delta: Optional[List[np.ndarray]] = None

    def initialize_parameters(
        self, client_manager: Any
    ) -> Optional[flwr_common.Parameters]:
        """
        Returns the initial global LoRA parameters to the server orchestrator.
        """
        return ndarrays_to_flower_parameters(self.current_global_ndarrays)

    def configure_fit(
        self, server_round: int, parameters: flwr_common.Parameters, client_manager: Any
    ) -> List[Tuple[ClientProxy, flwr_common.FitIns]]:
        """
        Configures the next round of training, injecting server round and compression
        settings into each client's FitIns configuration.
        """
        client_instructions = super().configure_fit(server_round, parameters, client_manager)
        configured_instructions: List[Tuple[ClientProxy, flwr_common.FitIns]] = []
        for client_proxy, fit_ins in client_instructions:
            config = dict(fit_ins.config)
            config["server_round"] = server_round
            config["use_adaptive_compression"] = self.use_adaptive_compression
            configured_instructions.append(
                (client_proxy, flwr_common.FitIns(fit_ins.parameters, config))
            )
        return configured_instructions

    def _check_roster(self, results, failures):
        if self.expected_client_counts is None:
            return
        ids = [proxy.cid for proxy, _ in results]
        if failures or len(ids) != len(set(ids)) or set(ids) != set(self.expected_client_counts):
            raise RuntimeError("Round requires every client in the expected roster exactly once.")
        if any(
            fit.status.code != flwr_common.Code.OK or type(fit.num_examples) is not int
            or fit.num_examples != self.expected_client_counts[proxy.cid]
            for proxy, fit in results
        ):
            raise RuntimeError("Rejected non-OK client result or unexpected aggregation weight.")

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, flwr_common.FitRes]],
        failures: List[Union[Tuple[ClientProxy, flwr_common.FitRes], BaseException]],
        *,
        candidate_check=None,
    ) -> Tuple[Optional[flwr_common.Parameters], Dict[str, flwr_common.Scalar]]:
        """
        Aggregates client delta updates using sample-weighted FedAvg and updates
        the global LoRA weights according to the contract formula.
        """
        self._check_roster(results, failures)
        if not results:
            return None, {}

        # Extract client delta updates and sample counts
        client_deltas: List[Tuple[List[np.ndarray], int]] = []
        client_info: List[Dict[str, Any]] = []

        for client_proxy, fit_res in results:
            if fit_res.status.code != flwr_common.Code.OK:
                continue

            if self.use_adaptive_compression:
                if self.adaptive_policy is None:
                    self.adaptive_policy = AdaptiveCompressionPolicy(
                        pruning_sparsity=self.adaptive_pruning_sparsity
                    )
                # 1. Unpack & validate compressed Flower parameter representation
                compressed_bytes = flower_parameters_to_adaptive_bundle(fit_res.parameters)

                # 2. Deserialize adaptive bundle
                try:
                    compressed_bundle = deserialize_adaptive_bundle(compressed_bytes)
                except Exception as e:
                    raise ValueError(
                        f"Malformed adaptive bundle deserialization from {client_proxy.cid}: {e}"
                    )

                # 3. Reconstruct full floating-point tensor dictionary via policy
                reconstructed_dict = self.adaptive_policy.decompress(compressed_bundle)

                if self.adapter_schema is not None:
                    self.adapter_schema.validate_tensors(reconstructed_dict)
                    delta_ndarrays, _ = lora_dict_to_ndarrays(reconstructed_dict)
                else:
                    if not self.parameter_keys:
                        raise ValueError(
                            "Server strategy requires parameter_keys to restore tensor ordering and shapes."
                        )
                    delta_ndarrays = []
                    for idx, k in enumerate(self.parameter_keys):
                        if k not in reconstructed_dict:
                            raise ValueError(
                                f"Decompressed bundle from {client_proxy.cid} missing tensor key '{k}'."
                            )
                        arr = reconstructed_dict[k].detach().cpu().to(torch.float32).numpy()
                        expected_shape = self.current_global_ndarrays[idx].shape
                        if arr.shape != expected_shape:
                            raise ValueError(
                                f"Shape mismatch for tensor '{k}' from {client_proxy.cid}: "
                                f"expected {expected_shape}, got {arr.shape}."
                            )
                        delta_ndarrays.append(arr)
            else:
                # Compression disabled by configuration: verify client did not send compressed bundle
                if fit_res.parameters.tensor_type == ADAPTIVE_BUNDLE_TENSOR_TYPE:
                    raise ValueError(
                        f"Received '{ADAPTIVE_BUNDLE_TENSOR_TYPE}' from {client_proxy.cid}, "
                        f"but strategy use_adaptive_compression is False. "
                        f"Compression must be explicitly enabled by configuration."
                    )
                delta_ndarrays = flower_parameters_to_ndarrays(fit_res.parameters)
                if self.adapter_schema is not None:
                    self.adapter_schema.validate_arrays(delta_ndarrays)

            num_examples = fit_res.num_examples
            if self.expected_client_counts is not None and not all(np.isfinite(a).all() for a in delta_ndarrays):
                raise ValueError("Non-finite client delta.")
            client_deltas.append((delta_ndarrays, num_examples))
            client_info.append({
                "cid": client_proxy.cid,
                "num_examples": num_examples,
                "metrics": dict(fit_res.metrics),
                "payload_bytes": sum(map(len, fit_res.parameters.tensors)),
            })

        if not client_deltas:
            return None, {}

        # 1. Compute sample-weighted average of delta updates
        aggregated_delta = compute_weighted_delta_average(client_deltas)
        # Verify and serialize the candidate before replacing any accepted state.
        candidate = [(current + delta).astype(np.float32)
                     for current, delta in zip(self.current_global_ndarrays, aggregated_delta)]
        if self.expected_client_counts is not None:
            self.adapter_schema.validate_arrays(candidate)
            if not all(np.isfinite(a).all() for a in candidate):
                raise ValueError("Non-finite global adapter candidate.")

        # 3. Track metrics for auditing and test verification
        total_examples = sum(info["num_examples"] for info in client_info)
        delta_norm = float(np.sqrt(sum(np.sum(d ** 2) for d in aggregated_delta)))
        if self.expected_client_counts is not None and not np.isfinite(delta_norm):
            raise ValueError("Non-finite aggregate norm.")

        round_metric: Dict[str, Any] = {
            "round": server_round,
            "num_clients": len(client_deltas),
            "total_examples": total_examples,
            "delta_l2_norm": delta_norm,
            "use_adaptive_compression": self.use_adaptive_compression,
            "client_metrics": {info["cid"]: info["metrics"] for info in client_info},
            "uplink_payload_bytes": sum(info["payload_bytes"] for info in client_info),
        }

        if self.use_adaptive_compression:
            orig_bytes_list = [
                info["metrics"]["original_payload_bytes"]
                for info in client_info
                if "original_payload_bytes" in info["metrics"]
            ]
            comp_bytes_list = [
                info["metrics"]["compressed_payload_bytes"]
                for info in client_info
                if "compressed_payload_bytes" in info["metrics"]
            ]
            if orig_bytes_list and comp_bytes_list:
                tot_orig = sum(orig_bytes_list)
                tot_comp = sum(comp_bytes_list)
                round_metric["total_original_bytes"] = tot_orig
                round_metric["total_compressed_bytes"] = tot_comp
                round_metric["compression_ratio"] = tot_orig / tot_comp if tot_comp > 0 else 1.0

        if self.audit_fp32:
            round_metric["reference_max_abs_error"] = verify_fp32_aggregate(
                self.current_global_ndarrays, client_deltas, candidate, aggregated_delta,
            )
        updated_parameters = self._commit_candidate(candidate, aggregated_delta, round_metric, candidate_check)
        return updated_parameters, {"delta_l2_norm": delta_norm, "total_examples": total_examples}

    def _commit_candidate(self, candidate, aggregated_delta, round_metric, candidate_check):
        updated_parameters = ndarrays_to_flower_parameters(candidate)
        if candidate_check is not None:
            candidate_check(candidate, aggregated_delta, round_metric)
        self.current_global_ndarrays = candidate
        self.latest_aggregated_delta = [delta.copy() for delta in aggregated_delta]
        self.round_history.append(round_metric)
        return updated_parameters


def verify_fp32_aggregate(previous, client_deltas, candidate, aggregated):
    weights = [weight for _, weight in client_deltas]
    max_error = 0.0
    for index, (start, global_value, delta) in enumerate(zip(previous, candidate, aggregated, strict=True)):
        stack = np.stack([arrays[index].astype(np.float64) for arrays, _ in client_deltas])
        reference_delta = np.average(stack, weights=weights, axis=0)
        reference_global = start.astype(np.float64) + reference_delta
        np.testing.assert_allclose(delta, reference_delta, atol=1e-7, rtol=0)
        np.testing.assert_allclose(global_value, reference_global, atol=1e-7, rtol=0)
        max_error = max(max_error, float(np.max(np.abs(global_value - reference_global))))
    return max_error
