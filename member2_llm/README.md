# Federated LoRA — Privacy-Preserving LLM Alignment via Federated Learning

A modular framework for **privacy-preserving federated fine-tuning of Large Language Models** using LoRA (Low-Rank Adaptation). Raw client data never leaves the client — only compressed LoRA delta parameters are transmitted to the server for aggregation.

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                   Flower Server                     │
│          FedAvgLoRADelta Aggregation                │
│   global[p] += Σ (nᵢ / N_total) · Δᵢ[p]           │
└────────────┬──────────────────┬─────────────────────┘
             │  LoRA Deltas     │  LoRA Deltas
     ┌───────▼───────┐  ┌──────▼────────┐
     │   Client 0    │  │   Client 1    │
     │ TinyLlama+LoRA│  │ TinyLlama+LoRA│
     │ Local SFT     │  │ Local SFT     │
     │ Private Data  │  │ Private Data  │
     └───────────────┘  └───────────────┘
```

## Key Features

- **Federated Learning** with [Flower](https://flower.dev/) — clients train locally, only LoRA deltas are shared
- **Parameter-Efficient Fine-Tuning** via LoRA/PEFT — 88 tensors, 1.1M trainable parameters (out of 1.1B total)
- **Adaptive Compression Pipeline** — INT8 quantization (3.87× compression) + magnitude pruning (1.88×) + adaptive policy (4.53×)
- **Deterministic Serialization** — bit-for-bit lossless parameter round-trips
- **CPU-compatible** — runs on CPU for development and testing

## Project Structure

```
member2_llm/
├── compression/         # M3: LoRA delta compression pipeline
│   ├── adaptive_policy.py   # Frobenius-norm adaptive compression
│   ├── extractor.py         # LoRA parameter extraction
│   ├── pruning.py           # Magnitude pruning with bitmask packing
│   ├── quantization.py      # Symmetric INT8 quantization
│   └── serializer.py        # Deterministic serialization
├── configs/             # Model and training configuration
│   ├── model.yaml
│   └── tinyllama.yaml
├── data/                # Dataset loading and formatting
│   ├── dataset_manager.py   # Alpaca dataset loading
│   └── formatters.py        # Prompt formatting (Alpaca template)
├── docs/                # Technical documentation
├── experiments/         # Standalone experiment scripts
├── federated/           # M4: Flower federated learning integration
│   ├── client.py            # LoRADeltaClient (real SFT + synthetic modes)
│   ├── parameter_utils.py   # Tensor ↔ NumPy ↔ Flower Parameters conversion
│   ├── simulation.py        # Flower simulation orchestration
│   └── strategy.py          # FedAvgLoRADelta weighted aggregation
├── model/               # Model and LoRA configuration
│   ├── lora_config.py       # LoRA hyperparameters (r=8, α=16)
│   ├── model_manager.py     # HuggingFace model/tokenizer loading
│   └── parameter_utils.py   # Model parameter utilities
├── outputs/             # Generated model artifacts
│   └── adapters/            # Saved LoRA adapters
├── results/             # Milestone verification results
├── tests/               # Test suite (13 tests, 100% pass rate)
├── training/            # Training scripts
│   └── m2_sft_train.py      # Local SFT training with TRL
├── requirements.txt     # Pinned dependencies
└── setup.py             # Package installation
```

## Verified Milestones

| Milestone | Description | Status |
|-----------|-------------|--------|
| **M1** | LLM + LoRA Foundation (model loading, tokenization, inference) | ✅ PASS |
| **M2** | Local SFT Training (TRL SFTTrainer, adapter save/reload) | ✅ PASS |
| **M3** | Compression Pipeline (INT8 quant, pruning, adaptive policy) | ✅ PASS |
| **M4** | Federated Integration (Flower simulation, FedAvg aggregation) | ✅ PASS |
| **M4-B** | Real Local SFT inside Flower (TinyLlama forward/backward/optimizer) | ✅ PASS |

## Quantitative Results (M4-B)

| Metric | Client 0 | Client 1 | Server |
|--------|----------|----------|--------|
| Training Loss | 1.6313 | 2.8637 | Mean: 2.2475 |
| ΔLoRA L2 Norm | 0.211369 | 0.211629 | Aggregated: 0.168512 |
| LoRA Tensors | 88 | 88 | 88 |
| Trainable Parameters | 1,126,400 | 1,126,400 | 1,126,400 |

## Tech Stack

| Technology | Version | Purpose |
|------------|---------|---------|
| Python | 3.11.9 | Core language |
| PyTorch | 2.13.0 | Deep learning backend |
| Transformers | 5.15.0 | Model/tokenizer loading |
| PEFT | 0.20.0 | LoRA adapter management |
| Flower | 1.37.0 | Federated learning framework |
| TRL | 1.10.0 | SFT alignment training |
| Datasets | 5.0.1 | Data loading pipelines |
| Pytest | 9.1.1 | Testing framework |

## Quick Start

### 1. Setup Environment

```bash
cd member2_llm
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Run Test Suite

```bash
python -m pytest tests/ -v
```

### 3. Run Federated Simulation (Synthetic Mode)

```python
from federated.simulation import run_flower_simulation

results = run_flower_simulation(
    num_clients=2,
    num_rounds=2,
    use_real_sft=False  # Fast synthetic mode
)
```

### 4. Run Real Local SFT Simulation

```python
from federated.simulation import run_flower_simulation

results = run_flower_simulation(
    num_clients=2,
    num_rounds=1,
    use_real_sft=True,       # Real TinyLlama SFT
    examples_per_client=5,
    local_steps=1
)
```

## License

This project is developed as part of an academic Engineering Design Innovation (EDI) course.
