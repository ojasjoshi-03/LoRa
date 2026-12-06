# M6-C2 TinyLlama Federated DPO Preparation

**Preparation — ready for Colab verification. Actual TinyLlama federated execution — not run.** This package produces no measured optimizer results or final adapters until the guarded cloud run executes.

## Experiment contract

- Pinned public TinyLlama 1.1B Chat revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6` and the original M2 SFT adapter whose SHA-256 begins `ba77b41e`. The loader verifies the complete SFT digest and validates the 88 FP32 tensors and 1,126,400 parameters against schema v1.
- The M6-C1 simulator runs two clients, two rounds, and one optimizer step per client per round. Batch size is one preference pair, each branch is capped at 128 tokens, the seed is 42, beta is 0.1, and the model stays FP32. DP and masking are disabled.
- The original M6-C1 seed-based 40/60 partitioning is shared between runners. The preflight records each client's assigned row IDs, planned processed rows, tokenized plan digest, and shard-size FedAvg weights. A client processes one selected pair per round. The retained shard size defines its aggregation weight. The five official test pairs stay separate and are evaluated before training and after each round.
- One physical base and adapter model is loaded in one supervised worker. Flower uses one worker thread for client calls. The client restores the incoming global LoRA and clears optimizer state before each step. After the FP32 mode, the adaptive mode starts from the same initial SFT tensors with independent round state.
- The local DPO trainer computes one detached reference cache from the original SFT policy. The existing simulator verifies the reference and incoming-adapter hashes per round and checks reference re-scores at the beginning and end of each mode. The cloud runner independently verifies frozen-base digests and final exported adapter headers for both modes.

## Colab resources

Use a private Linux Colab runtime. CUDA defaults to `cuda:0`, with explicit `cpu` support if its resource gate passes. The dependency cell preserves the runtime's PyTorch and CUDA build and adds pinned Flower 1.37.0 to the existing M6-B4 manifest. The compatibility check for optional TorchAO runs before model preparation. For a blocked preflight caused by TorchAO 0.10.0, remove TorchAO in Colab only and rerun preflight. Python 3.11+ is required by the pinned Flower release. [Flower package metadata](https://pypi.org/project/flwr/1.37.0/)

| Resource | Gate | Planning basis |
| --- | ---: | --- |
| Free host RAM | At least **8.60 GiB** | 4.10 GiB FP32 base, 2 GiB M6-B4 workspace, at least 2 GiB system reserve, plus 0.50 GiB for Flower messages, decoded and float64 aggregation buffers, adapter snapshots and held-out evaluation |
| Free CUDA VRAM | **7.35 GiB** | 4.10 GiB base, 2 GiB workspace, 1 GiB device reserve, plus 0.25 GiB for sequential adapter/optimizer and allocator overhead |
| Free disk | **5 GiB** | Pinned checkpoint download and run artifacts |

The host reserve rises to 15% of effective RAM if higher. The preflight respects detected Linux cgroup limits. The estimates assume one model and serial local steps, so four steps per mode increase runtime without multiplying FP32 model residency. Peak consumption will be measured in Colab. Host RSS peaks are cumulative within the one process. CUDA peaks reset between modes after returning unused cached blocks. The reused watchdog stops its worker at 90% host memory load or under 1 GiB available.

## Run and export

1. Open `EDI_TinyLlama_Federated_DPO.ipynb` privately, select a GPU runtime, and upload `M6C2_TinyLlama_Federated_DPO_Colab.zip`. The input archive contains an explicit source, data, config, and small-adapter allowlist. No repository checkout, Drive mount, or token is required.
2. Run the hardware and dependency cells. They preserve the runtime Torch build and check TorchAO. Run the separate preflight cell and require **READY** before training.
3. Run the training cell once. An exclusive attempt marker prevents a duplicate optimizer attempt in the run directory. The FP32 outcome is written before adaptive begins. Each mode has its own optimizer/round journal, measured metrics, report, and final adapter on PASS.
4. Run the export cell with `fp32`, then with `adaptive`. FP32 is independently exportable after an adaptive failure while the Colab runtime files remain available. An interrupted mode's journal counts fully recorded steps as a lower bound. Preserve the separate result ZIPs and the preflight file for local review.

Equivalent runner commands from the extracted project root, after the dependency cell:

```bash
python -B -m cloud.federated_colab_runner prepare --device cuda:0 --model-dir /content/c2_model --run-dir /content/c2_run
python -B -m cloud.federated_colab_runner train --device cuda:0 --model-dir /content/c2_model --run-dir /content/c2_run
python -B -m cloud.federated_colab_runner export --run-dir /content/c2_run --mode fp32 --output /content/EDI_M6C2_fp32_Results.zip
python -B -m cloud.federated_colab_runner export --run-dir /content/c2_run --mode adaptive --output /content/EDI_M6C2_adaptive_Results.zip
```

The evidence captures local DPO metrics, global held-out metrics and ties, assigned and processed counts, actual and FP32-equivalent serialized uplink sizes, compression ratio/reduction, independent float64 aggregation errors, timing, memory and integrity measurements. Functional PASS requires four verified optimizer steps per mode, consistent reference and base integrity, and the expected adapter schema. Compression and held-out outcomes are descriptive.

## Local verification

The focused packaging and resource suites reported **18 passed in 2.85 s**. They check the stronger C2 memory gates, the exact archive allowlist and original adapter digest, notebook syntax, and independent FP32 export after a simulated adaptive interruption. The additional cached tokenizer probe stopped at the laptop's pre-import memory gate. The actual C2 tokenizer plan is checked during Colab preflight. No local model weights were loaded, and no training ran.

The cloud path still needs execution on the assigned Colab GPU. Dependency resolution, GPU availability, deterministic CUDA kernels, available memory, and runtime eviction remain compatibility risks. No full base weights are included in the package.
