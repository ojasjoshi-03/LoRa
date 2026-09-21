# M4-B Results: Real Local SFT Inside Flower Integration

## Overview
This milestone establishes the execution of real local Supervised Fine-Tuning (SFT) within Flower's client lifecycle (`LoRADeltaClient`), replacing synthetic gradient approximations with actual TinyLlama forward passes, loss computation, PyTorch backpropagation, and AdamW optimizer parameter updates on CPU.

## System Configuration
- **Model**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (1.1B base parameters)
- **Framework**: PyTorch + Hugging Face PEFT + Flower 1.37.0
- **Device**: CPU
- **Precision**: `torch.float32`
- **LoRA Configuration**:
  - Rank ($r$): `8`
  - Alpha ($\alpha$): `16`
  - Dropout: `0.05`
  - Target Modules: `["q_proj", "v_proj"]`
  - Bias: `none`
  - Task Type: `CAUSAL_LM`
- **LoRA Tensors**: `88` (matching M3 structural contract exactly)
- **Trainable LoRA Parameters**: `1,126,400`
- **Dataset**: `tatsu-lab/alpaca` (deterministic split formatted with standard Alpaca prompt)
- **Dataset Size per Client**: `5` examples (`client_0`: 5 examples, `client_1`: 5 examples, total: 10 examples)
- **Local Steps per Client**: `1` controlled training step
- **Optimizer**: `torch.optim.AdamW` (learning rate: $2\times 10^{-4}$)
- **Batch Size per Client**: `1` (sequence length: 128)

## Federated Simulation Execution

### Configuration
- **Number of Clients**: `2` (`client_0`, `client_1`)
- **Federated Rounds**: `1`
- **Server Aggregation Strategy**: `FedAvgLoRADelta` (weighted sample accumulation: $\text{global}[p] = \text{global}[p] + \sum \frac{n_i}{N_{\text{total}}} \Delta_i[p]$)

### Quantitative Results (Real Measured Values)
| Metric | Client 0 | Client 1 | Aggregated / Server |
| :--- | :--- | :--- | :--- |
| **Local Examples ($n_i$)** | 5 | 5 | Total $N = 10$ |
| **Local Steps Executed** | 1 | 1 | - |
| **Training Loss** | `1.6313` | `2.8637` | Mean: `2.2475` |
| **Local $\Delta\text{LoRA}$ L2 Norm** | `0.211369` | `0.211629` | - |
| **LoRA Tensors Transmitted** | 88 | 88 | 88 |
| **LoRA Parameters Transmitted** | 1,126,400 | 1,126,400 | 1,126,400 |
| **Aggregated $\Delta\text{LoRA}$ L2 Norm** | - | - | `0.168512` |
| **Initial Global LoRA L2 Norm** | - | - | `10.834304` |
| **Final Global LoRA L2 Norm** | - | - | `10.837770` |
| **Net Global Shift ($\|\text{global}_{\text{new}} - \text{global}_{\text{old}}\|_2$)** | - | - | `0.168512` |
| **Server Round Elapsed** | - | - | `9.43s` |
| **Total Simulation Runtime** | - | - | `21.76s` |

## Test Suite Results
All 13 tests across M3, M4, and M4-B executed and passed with zero regressions:

```
tests/test_compression.py::test_extraction_from_real_adapter PASSED      [  7%]
tests/test_compression.py::test_baseline_serialization_exact_roundtrip PASSED [ 15%]
tests/test_compression.py::test_int8_quantization_and_dequantization PASSED [ 23%]
tests/test_compression.py::test_magnitude_pruning_50_percent PASSED      [ 30%]
tests/test_compression.py::test_adaptive_compression_policy PASSED       [ 38%]
tests/test_federated_integration.py::test_tensor_numpy_roundtrip PASSED  [ 46%]
tests/test_federated_integration.py::test_flower_parameters_serde_roundtrip PASSED [ 53%]
tests/test_federated_integration.py::test_known_weighted_fedavg PASSED   [ 61%]
tests/test_federated_integration.py::test_real_m3_shape_compatibility PASSED [ 69%]
tests/test_federated_integration.py::test_deterministic_simulation_execution PASSED [ 76%]
tests/test_real_local_sft.py::test_real_tinyllama_lora_construction PASSED [ 84%]
tests/test_real_local_sft.py::test_client_receives_global_and_executes_single_sft_step PASSED [ 92%]
tests/test_real_local_sft.py::test_two_client_one_round_real_federated_simulation PASSED [100%]

============================= 13 passed in 52.34s =============================
```

## Contract Verification Summary
1. **Global LoRA Reception**: Verified. Client correctly receives global parameters via Flower `fit(parameters, config)` and applies them to the local model via `set_peft_model_state_dict`.
2. **Model Construction**: Verified. Real TinyLlama base model (1.1B) with PEFT LoRA wraps cleanly on CPU with base weights frozen and only 88 LoRA tensors trainable.
3. **Local SFT Step**: Verified. Client executes exactly 1 real forward/backward pass with AdamW optimizer, recording real training losses (`client_0`: 1.6313, `client_1`: 2.8637).
4. **88-Tensor Delta Contract**: Verified. Client extracts only LoRA parameters via `get_peft_model_state_dict`, computes $\Delta\text{LoRA} = \text{local} - \text{global}$, and packages exactly 88 float32 NumPy arrays in deterministic sorted order.
5. **Non-zero Update**: Verified. Client updates are strictly non-zero ($\|\Delta\text{LoRA}_0\|_2 = 0.211369$, $\|\Delta\text{LoRA}_1\|_2 = 0.211629$).
6. **Server Weighted Aggregation**: Verified. Server strategy accumulates client deltas weighted by sample count ($5/10$ each), producing an aggregated update norm of `0.168512` and updating global weights accordingly.
7. **Zero Regression**: Verified. All 5 M3 compression tests and all 5 M4 synthetic tests continue to pass cleanly.
