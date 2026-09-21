from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import flwr.common as flwr_common
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from federated.parameter_utils import (
    compute_weighted_delta_average,
    ndarrays_to_flower_parameters,
    flower_parameters_to_ndarrays,
)


class FedAvgLoRADelta(FedAvg):
    """
    Flower FedAvg strategy customized for federated LoRA delta updates.

    Architectural Formula:
        global_lora[p] = global_lora[p] + sum( (n_i / N_total) * delta_i[p] for client i )

    Clients send their local delta updates (delta = local_lora - global_lora).
    The server weights each client's delta by its sample count n_i and accumulates
    the resulting weighted average directly into the server's global LoRA weights.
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
        self.round_history: List[Dict[str, Any]] = []
        self.latest_aggregated_delta: Optional[List[np.ndarray]] = None

    def initialize_parameters(
        self, client_manager: Any
    ) -> Optional[flwr_common.Parameters]:
        """
        Returns the initial global LoRA parameters to the server orchestrator.
        """
        return ndarrays_to_flower_parameters(self.current_global_ndarrays)

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, flwr_common.FitRes]],
        failures: List[Union[Tuple[ClientProxy, flwr_common.FitRes], BaseException]],
    ) -> Tuple[Optional[flwr_common.Parameters], Dict[str, flwr_common.Scalar]]:
        """
        Aggregates client delta updates using sample-weighted FedAvg and updates
        the global LoRA weights according to the contract formula.
        """
        if not results:
            return None, {}

        # Extract client delta updates and sample counts
        client_deltas: List[Tuple[List[np.ndarray], int]] = []
        client_info: List[Dict[str, Any]] = []

        for client_proxy, fit_res in results:
            if fit_res.status.code != flwr_common.Code.OK:
                continue
            delta_ndarrays = flower_parameters_to_ndarrays(fit_res.parameters)
            num_examples = fit_res.num_examples
            client_deltas.append((delta_ndarrays, num_examples))
            client_info.append({
                "cid": client_proxy.cid,
                "num_examples": num_examples,
                "metrics": fit_res.metrics,
            })

        if not client_deltas:
            return None, {}

        # 1. Compute sample-weighted average of delta updates
        aggregated_delta = compute_weighted_delta_average(client_deltas)
        self.latest_aggregated_delta = [d.copy() for d in aggregated_delta]

        # 2. Accumulate delta into global parameters: global[p] = global[p] + agg_delta[p]
        for i in range(len(self.current_global_ndarrays)):
            self.current_global_ndarrays[i] = (
                self.current_global_ndarrays[i] + aggregated_delta[i]
            ).astype(np.float32)

        # 3. Track metrics for auditing and test verification
        total_examples = sum(info["num_examples"] for info in client_info)
        delta_norm = float(np.sqrt(sum(np.sum(d ** 2) for d in aggregated_delta)))

        round_metric = {
            "round": server_round,
            "num_clients": len(client_deltas),
            "total_examples": total_examples,
            "delta_l2_norm": delta_norm,
        }
        self.round_history.append(round_metric)

        # 4. Return new global parameters
        updated_parameters = ndarrays_to_flower_parameters(self.current_global_ndarrays)
        return updated_parameters, {"delta_l2_norm": delta_norm, "total_examples": total_examples}
