# Walkthrough: M4-B — Real Local SFT Inside Flower

Milestone M4-B is complete and verified. The synthetic client update in Flower has been replaced with a real local Supervised Fine-Tuning (SFT) step using `TinyLlama/TinyLlama-1.1B-Chat-v1.0` + LoRA on CPU, with real forward, backward, and AdamW optimizer parameter updates.

## Architecture and Client Lifecycle Verified

The client executes the full target lifecycle:

```
Global LoRA parameters (from Flower Server)
                 │
                 ▼
       Reconstruct PyTorch Dict (88 tensors)
                 │
                 ▼
   set_peft_model_state_dict (into PEFT TinyLlama)
                 │
                 ▼
     Load private local Alpaca slice (5 examples)
                 │
                 ▼
  Run exactly ONE controlled SFT step (AdamW, lr=2e-4)
  Forward Pass ──► Loss Computation ──► Backward ──► Optimizer Step
                 │
                 ▼
   Extract updated LoRA weights (get_peft_model_state_dict)
                 │
                 ▼
     Compute ΔLoRA = local_LoRA - global_LoRA (88 tensors)
                 │
                 ▼
 Return ΔLoRA (88 ndarrays) + num_examples to Flower Server
                 │
                 ▼
Flower Server FedAvgLoRADelta Weighted Delta Accumulation:
global[p] = global[p] + Σ((n_i / N_total) * delta_i[p])
```

## Quantitative Results (Real Measured Values)

| Dimension | Measured Value |
| :--- | :--- |
| **Model** | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (1.1B base parameters) |
| **LoRA Config** | $r=8$, $\alpha=16$, dropout=$0.05$, modules: `["q_proj", "v_proj"]` |
| **LoRA Tensors Transmitted** | `88` (strictly matching M3 shapes and parameter ordering) |
| **LoRA Trainable Parameters** | `1,126,400` |
| **Clients** | `2` (`client_0`, `client_1`) |
| **Federated Rounds** | `1` |
| **Local Optimizer Steps** | `1` step per client |
| **Dataset Slice per Client** | `5` formatted Alpaca examples each (total $N = 10$) |
| **Client 0 Training Loss** | `1.6313` |
| **Client 1 Training Loss** | `2.8637` |
| **Client 0 Local $\Delta\text{LoRA}$ L2 Norm** | `0.211369` (strictly non-zero) |
| **Client 1 Local $\Delta\text{LoRA}$ L2 Norm** | `0.211629` (strictly non-zero) |
| **Aggregated $\Delta\text{LoRA}$ L2 Norm** | `0.168512` |
| **Initial Global LoRA Norm** | `10.834304` |
| **Final Global LoRA Norm** | `10.837770` |
| **Net Global Parameter Shift** | `0.168512` |
| **Server Round Runtime** | `9.43s` |
| **Total Simulation Runtime** | `21.76s` |

## Test Suite Status

All 13 tests passed:
- `tests/test_compression.py`: 5 passed (M3 INT8 quantization, 50% pruning, adaptive policy, serialization)
- `tests/test_federated_integration.py`: 5 passed (M4 parameter round-trip, weighted FedAvg, shape compatibility, fast simulation)
- `tests/test_real_local_sft.py`: 3 passed (M4-B real TinyLlama LoRA construction, single SFT step, 2-client 1-round simulation)

```
============================= 13 passed in 52.34s =============================
```

## Documentation & Records Created
- [results/M4B_REAL_LOCAL_SFT_RESULTS.md](file:///c:/Users/joshi/Desktop/EDI/member2_llm/results/M4B_REAL_LOCAL_SFT_RESULTS.md)
- [docs/BUILD_STATUS.md](file:///c:/Users/joshi/Desktop/EDI/member2_llm/docs/BUILD_STATUS.md)
