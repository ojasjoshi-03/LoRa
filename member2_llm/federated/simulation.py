import os
import time
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import uuid4
import numpy as np
import torch
from flwr.server import Server, SimpleClientManager

from compression.extractor import extract_lora_parameters, get_lora_statistics
from federated.adapter_schema import AdapterSchema
from federated.parameter_utils import (
    lora_dict_to_ndarrays,
    ndarrays_to_lora_dict,
    ndarrays_to_flower_parameters,
    flower_parameters_to_ndarrays,
)
from federated.strategy import FedAvgLoRADelta
from federated.client import LoRADeltaClient, LocalClientProxy
from federated.privacy_processing import PrivacyProcessor


def run_federated_simulation(
    adapter_path: Optional[str] = "outputs/adapters/m2_sft_adapter",
    num_clients: int = 2,
    num_rounds: int = 2,
    client_sample_counts: Optional[List[int]] = None,
    seed: int = 42,
    synthetic_step_scale: float = 0.01,
    use_real_sft: bool = False,
    local_datasets: Optional[List[List[str]]] = None,
    peft_model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    use_adaptive_compression: bool = False,
    enable_adaptive_compression: Optional[bool] = None,
    adaptive_pruning_sparsity: float = 0.50,
    privacy_processor_factory: Optional[Callable[[], PrivacyProcessor]] = None,
    validation_examples: int = 0,
    evaluation_batch_size: int = 2,
    evaluation_prompts: Tuple[str, ...] = (),
    run_id: Optional[str] = None,
    model_revision: Optional[str] = None,
    dataset_revision: Optional[str] = None,
    learning_rate: float = 2e-4,
    on_event: Optional[Callable] = None,
    require_full_participation: bool = False,
    experimental_noise=None,
    device: str = "cpu",
    alpaca_parquet=None,
    audit_fp32: bool = False,
    diagnostic_phase=nullcontext,
    on_fit_error=None,
    on_simulation_round=None,
) -> Dict[str, Any]:
    """
    Executes a Flower simulation demonstrating federated LoRA delta aggregation with weighted FedAvg.

    Supports both:
    - Real local SFT step on TinyLlama + LoRA on CPU (use_real_sft=True)
    - Fast deterministic synthetic simulation for protocol verification (use_real_sft=False)
    - Optional, disabled-by-default adaptive compression (use_adaptive_compression=True)

    Architecture:
      Client 0: local delta Δ_0 (weight n_0) [optional compression] ──┐
                                                                       ├──► Flower Server ──► weighted FedAvg ──► Updated global LoRA
      Client 1: local delta Δ_1 (weight n_1) [optional compression] ──┘

    Args:
        adapter_path: Path to the verified M2-C adapter to load baseline weights and shapes.
        num_clients: Number of simulated clients (default 2).
        num_rounds: Number of federated training rounds (default 2 for synthetic, 1 for real).
        client_sample_counts: List of example counts per client.
        seed: Random seed for deterministic reproducibility.
        synthetic_step_scale: Scale factor for synthetic gradient updates.
        use_real_sft: Whether to execute real TinyLlama local SFT steps.
        local_datasets: Optional pre-loaded text datasets per client.
        peft_model: Optional pre-loaded PEFT TinyLlama model.
        tokenizer: Optional pre-loaded tokenizer.
        use_adaptive_compression: Optional flag enabling adaptive compression in Flower pipeline.
        enable_adaptive_compression: Alias for use_adaptive_compression.
        adaptive_pruning_sparsity: Sparsity target for low-impact tier in adaptive policy (default 0.50).
        privacy_processor_factory: Optional factory for a per-client pass-through processor.
        validation_examples: Number of held-out Alpaca rows to score centrally. Zero disables evaluation.
        evaluation_batch_size: Held-out inference batch size.
        evaluation_prompts: Optional prompts for greedy generation before and after training.
        run_id: Identifier attached to each evaluation row. Defaults to a UUID when evaluation is enabled.

    Returns:
        Dict[str, Any]: Execution metrics, parameter shapes, round details, and validation data.
    """
    if enable_adaptive_compression is not None:
        use_adaptive_compression = enable_adaptive_compression
    if validation_examples < 0 or (validation_examples and not use_real_sft):
        raise ValueError("Held-out evaluation requires real SFT and a positive validation example count.")
    if evaluation_prompts and not validation_examples:
        raise ValueError("Evaluation prompts require held-out evaluation.")
    if on_event is not None and not validation_examples:
        raise ValueError("Execution telemetry requires centralized SFT evaluation.")
    if on_simulation_round is not None and use_real_sft:
        raise ValueError("The simulation callback is only available without local model training.")
    start_time = time.time()
    evaluation_history = []
    response_history = []
    evaluate_global = None

    # 1. Model and Dataset Setup for Real SFT mode
    if use_real_sft:
        if peft_model is None or tokenizer is None:
            import yaml
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from peft import get_peft_model
            from model.lora_config import create_lora_config

            with open("configs/tinyllama.yaml", "r") as f:
                config = yaml.safe_load(f)
            model_name = config["model"]["name_or_path"]
            lora_params = config["lora"]

            if tokenizer is None:
                revision_options = {"revision": model_revision} if model_revision else {}
                tokenizer = AutoTokenizer.from_pretrained(
                    model_name, local_files_only=bool(validation_examples), **revision_options,
                )
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

            if peft_model is None:
                revision_options = {"revision": model_revision} if model_revision else {}
                base_model = AutoModelForCausalLM.from_pretrained(
                    model_name, torch_dtype=torch.float32, local_files_only=bool(validation_examples),
                    **revision_options,
                )
                l_cfg = create_lora_config(
                    r=lora_params["r"],
                    alpha=lora_params["alpha"],
                    dropout=lora_params["dropout"],
                    target_modules=lora_params["target_modules"],
                )
                peft_model = get_peft_model(base_model, l_cfg)

        if validation_examples:
            from data.dataset_manager import load_alpaca_holdout
            from evaluation.causal_lm import CausalLMEvaluator

            revision_options = {"revision": dataset_revision} if dataset_revision else {}
            if alpaca_parquet is not None:
                revision_options["parquet_path"] = alpaca_parquet
            with diagnostic_phase("sft_dataset_initialization"):
                local_datasets, validation_texts, validation_indices = load_alpaca_holdout(
                    num_clients, validation_examples, local_datasets, **revision_options,
                )
            evaluator = CausalLMEvaluator(peft_model, tokenizer, batch_size=evaluation_batch_size)
            evaluation_run_id = run_id or uuid4().hex

            def evaluate_global(server_round, parameters, _config):
                # Flower also calls centralized evaluation after rounds without an aggregate.
                if server_round and (
                    not strategy.round_history or strategy.round_history[-1]["round"] != server_round
                ):
                    return None
                with diagnostic_phase("baseline_evaluation" if server_round == 0 else "round_evaluation"):
                    adapter_schema.validate_arrays(parameters)
                    adapter = ndarrays_to_lora_dict(parameters, adapter_schema.names)
                    metrics = evaluator.evaluate(adapter, validation_texts)
                evaluation_history.append({"run_id": evaluation_run_id, "round": server_round, **metrics})
                if on_event is not None:
                    evaluation = evaluation_history[-1]
                    if server_round:
                        on_event({"event": "round_completed", "aggregation": strategy.round_history[-1],
                                  "evaluation": evaluation})
                    else:
                        on_event({"event": "baseline", "evaluation": evaluation})
                if server_round == 0 and evaluation_prompts:
                    response_history.append({"round": 0, "responses": evaluator.generate(adapter, evaluation_prompts)})
                return metrics["validation_loss"], metrics
        elif local_datasets is None:
            from data.dataset_manager import DatasetManager
            from data.formatters import alpaca_formatter
            total_examples = num_clients * 5
            dm = DatasetManager("tatsu-lab/alpaca", split=f"train[:{total_examples}]")
            formatted_ds = dm.format_dataset(alpaca_formatter)
            local_datasets = [
                [formatted_ds[c * 5 + j]["text"] for j in range(5)]
                for c in range(num_clients)
            ]

        if client_sample_counts is None:
            client_sample_counts = [len(d) for d in local_datasets]

    # 2. Load initial LoRA parameters
    if adapter_path and os.path.exists(adapter_path):
        lora_dict = extract_lora_parameters(adapter_path)
    elif peft_model is not None:
        from peft import get_peft_model_state_dict
        lora_dict = get_peft_model_state_dict(peft_model)
        lora_dict = {k: v.detach().cpu().to(torch.float32) for k, v in lora_dict.items()}
    else:
        lora_dict = {
            f"layer_{i}.lora_{ab}.weight": torch.zeros((8, 2048) if ab == "A" else (2048, 8), dtype=torch.float32)
            for i in range(22)
            for ab in ["A", "B"]
        }

    adapter_schema = AdapterSchema.from_state_dict(lora_dict)
    initial_ndarrays, sorted_keys = lora_dict_to_ndarrays(lora_dict)
    num_tensors = len(adapter_schema.tensors)
    total_params = adapter_schema.parameter_count
    if on_event is not None:
        on_event({"event": "prepared", "adapter_schema": adapter_schema.to_manifest()})

    if client_sample_counts is None:
        client_sample_counts = [60, 40] if num_clients == 2 else [100 // num_clients] * num_clients
    if require_full_participation and len(client_sample_counts) != num_clients:
        raise ValueError("Strict SFT requires one aggregation weight per roster member.")

    if on_simulation_round is not None:
        def evaluate_global(server_round, _parameters, _config):
            if server_round and strategy.round_history and strategy.round_history[-1]["round"] == server_round:
                on_simulation_round(strategy.round_history[-1], total_params)
            return None

    # 3. Setup Flower Server and Strategy
    strategy = FedAvgLoRADelta(
        initial_ndarrays=initial_ndarrays,
        adapter_schema=adapter_schema,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        min_evaluate_clients=0,
        use_adaptive_compression=use_adaptive_compression,
        adaptive_pruning_sparsity=adaptive_pruning_sparsity,
        evaluate_fn=evaluate_global,
        audit_fp32=audit_fp32,
        expected_client_counts=(
            {f"client_{i}": count for i, count in enumerate(client_sample_counts)}
            if require_full_participation else None
        ),
    )

    client_manager = SimpleClientManager()

    # 4. Instantiate and register clients
    clients: List[LoRADeltaClient] = []
    for i in range(num_clients):
        cid = f"client_{i}"
        n_examples = client_sample_counts[i % len(client_sample_counts)]
        c_dataset = local_datasets[i % len(local_datasets)] if local_datasets else None
        client = LoRADeltaClient(
            cid=cid,
            num_examples=n_examples,
            adapter_schema=adapter_schema,
            privacy_processor=privacy_processor_factory() if privacy_processor_factory is not None else None,
            synthetic_step_scale=synthetic_step_scale,
            seed=seed,
            use_real_sft=use_real_sft,
            local_dataset=c_dataset,
            peft_model=peft_model,
            tokenizer=tokenizer,
            learning_rate=learning_rate,
            on_optimizer_step=on_event,
            experimental_noise=experimental_noise,
            device=device,
            use_adaptive_compression=use_adaptive_compression,
            adaptive_pruning_sparsity=adaptive_pruning_sparsity,
        )
        clients.append(client)
        proxy = LocalClientProxy(cid=cid, client=client, on_fit_error=on_fit_error)
        client_manager.register(proxy)

    server = Server(client_manager=client_manager, strategy=strategy)
    if require_full_participation:
        server.set_max_workers(1)

    # 5. Run simulation rounds
    history, elapsed = server.fit(num_rounds=num_rounds, timeout=None)
    total_elapsed = time.time() - start_time

    # 6. Extract final global LoRA parameters
    final_global_ndarrays = strategy.current_global_ndarrays
    final_lora_dict = ndarrays_to_lora_dict(final_global_ndarrays, sorted_keys)
    if validation_examples and evaluation_prompts and strategy.round_history:
        response_history.append({
            "round": strategy.round_history[-1]["round"],
            "responses": evaluator.generate(final_lora_dict, evaluation_prompts),
        })

    # Compute global parameter change (L2 norm)
    initial_norm = float(np.sqrt(sum(np.sum(arr ** 2) for arr in initial_ndarrays)))
    final_norm = float(np.sqrt(sum(np.sum(arr ** 2) for arr in final_global_ndarrays)))
    diff_norm = float(np.sqrt(sum(
        np.sum((final_global_ndarrays[i] - initial_ndarrays[i]) ** 2)
        for i in range(num_tensors)
    )))

    client_losses = {c.cid: c.last_loss for c in clients if c.last_loss is not None}
    client_delta_norms = {c.cid: c.last_delta_norm for c in clients if c.last_delta_norm is not None}

    results: Dict[str, Any] = {
        "status": "PASS",
        "num_clients": num_clients,
        "num_rounds": num_rounds,
        "client_sample_counts": client_sample_counts,
        "num_tensors": num_tensors,
        "total_parameters": total_params,
        "initial_norm": initial_norm,
        "final_norm": final_norm,
        "diff_norm": diff_norm,
        "round_history": strategy.round_history,
        "server_elapsed_sec": elapsed,
        "total_elapsed_sec": total_elapsed,
        "final_lora_dict": final_lora_dict,
        "sorted_keys": sorted_keys,
        "adapter_schema": adapter_schema.to_manifest(),
        "client_losses": client_losses,
        "client_delta_norms": client_delta_norms,
        "use_real_sft": use_real_sft,
        "use_adaptive_compression": use_adaptive_compression,
    }

    if use_adaptive_compression:
        client_compression = {
            c.cid: c.last_compression_metrics
            for c in clients
            if c.last_compression_metrics is not None
        }
        results["client_compression_metrics"] = client_compression
        total_orig = sum(m.get("original_payload_bytes", 0) for m in client_compression.values())
        total_comp = sum(m.get("compressed_payload_bytes", 0) for m in client_compression.values())
        results["compression_summary"] = {
            "total_original_bytes": total_orig,
            "total_compressed_bytes": total_comp,
            "overall_compression_ratio": float(total_orig / total_comp) if total_comp > 0 else 1.0,
            "per_client": client_compression,
        }

    if validation_examples:
        results["evaluation_history"] = evaluation_history
        results["validation_alpaca_indices"] = validation_indices
        results["evaluation_responses"] = response_history

    return results


if __name__ == "__main__":
    import os
    print("Running minimal Flower + LoRA simulation...")
    results = run_federated_simulation()
    print(f"Simulation Status: {results['status']}")
    print(f"Clients: {results['num_clients']}, Rounds: {results['num_rounds']}")
    print(f"Tensors: {results['num_tensors']}, Parameters: {results['total_parameters']:,}")
    print(f"Global L2 Delta Norm after {results['num_rounds']} rounds: {results['diff_norm']:.6f}")
    print(f"Elapsed: {results['total_elapsed_sec']:.3f}s")

