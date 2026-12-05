# M6-B4 TinyLlama DPO Results

**PASS — one FP32 TinyLlama LoRA DPO optimizer step verified from the imported Colab artifacts.** The Windows laptop stopped at its RAM gate before model loading.

## Colab checkpoint

The successful [runtime preflight](../outputs/cloud/m6b4_cloud_success/preflight.json) recorded READY. The [measured JSON](../outputs/cloud/m6b4_cloud_success/measured_metrics.json) recorded PASS and exactly one completed FP32 optimizer step on an NVIDIA Tesla T4 (`cuda:0`), with one training pair and one held-out pair. The [original cloud report](../outputs/cloud/m6b4_cloud_success/experiment_report.md) is preserved byte for byte.

| Split | DPO loss before | DPO loss after | Reward margin after |
| --- | ---: | ---: | ---: |
| Train, one pair | 0.69314718056 | 0.08620872462 | 2.40756988525 |
| Held out, one pair | 0.69314718056 | 0.73767316226 | −0.08715362549 |

**Held-out loss increased.** The training loss drop verifies optimization on the selected preference pair. This experiment does not establish a generalization improvement.

- **LoRA update** — gradient L2 norm **11.8901823879** and update L2 norm **1.0594077588**. All 88 LoRA tensors had nonzero gradients and changed. Local comparison of the two small adapter payloads independently reproduced **88 changed tensors** and the recorded update norm.
- **Schema and frozen state** — the imported adapter matches version 1 by name, lexical order, shape, and FP32 dtype, with **88 tensors and 1,126,400 trainable parameters**. The cloud record reports identical frozen-base SHA-256 digests and unchanged frozen reference scores for both audited pairs. Import verification loaded no base weights.
- **Timing and memory** — optimizer step **0.384112485 s**, total runtime **52.351038548 s**. Peak CUDA allocated **4,778,498,048 bytes**, peak CUDA reserved **4,857,004,032 bytes**, and peak host process working set **3,342,491,648 bytes**.
- **Runtime versions** — Python `3.13.16`, PyTorch `2.14.1+cu130` with CUDA build `13.0`, Transformers `5.15.0`, PEFT `0.20.0`, Accelerate `1.14.0`, Hugging Face Hub `1.27.0`, Safetensors `0.8.0`.

Both source ZIPs passed CRC checks and were extracted using exact member allowlists. The [imported DPO adapter](../outputs/adapters/m6b4_cloud_dpo/adapter_config.json) is separate from the unchanged M2 SFT adapter. Their weights SHA-256 digests are `7d68f72eb6306979542538e72331ba7e3eb2ae640ad7e6bf63278faa4fe93848` and `ba77b41e54efa962878d61c17bf0a50cad5ae4ec3b94f895b567d3d1bf05eb6d`, respectively.

The [first attempt](../outputs/cloud/m6b4_cloud_failed_torchao/measured_metrics.json) failed on optional TorchAO 0.10.0. Removing it in Colab resolved the failure. The updated workflow checks optional TorchAO against PEFT's version floor before preparing the model. The failed diagnostics and both source archives remain separate from the successful adapter.

**Checkpoint validation** — 15 focused tests passed in 0.96 s. No local model weights were loaded and no training ran during import.

## Checkpoint artifact policy

The checkpoint retains the notebook, runner, dependency manifest, ZIP builder, focused tests, and documentation. Evidence includes the local RAM-gate JSON, both Colab preflights, measured JSON files and reports, and the imported adapter config and weights. The existing Git policy permits small LoRA `.safetensors` files under `outputs/adapters/`. The 4,517,152-byte DPO adapter is stored in the same format and size class as the tracked M2 SFT adapter.

The four ZIPs remain local under `outputs/cloud/`: `EDI_M6B4_Cloud_Failed_Attempt.zip`, `EDI_M6B4_Colab_Results.zip`, `M6B4_TinyLlama_DPO_Colab.zip`, and `M6B4_TinyLlama_DPO_Colab_v2.zip`. Both extracted `attempt.started` markers and the generated `outputs/adapters/m6b4_cloud_dpo/README.md` also remain local. The checked-in builder regenerates the cloud package; the committed evidence records the two outcomes independently of the archives.

## Local tokenizer and adapter preflight

The preflight used the cached TinyLlama 1.1B Chat tokenizer and its actual chat template at revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6`. It inspected safetensors headers without loading the base weights. The existing M2 SFT adapter matches the verified schema of **88 FP32 LoRA tensors and 1,126,400 parameters**, including 22 `v_proj.lora_B` tensors of shape `(256, 8)`.

At the 128-token cap, joint tokenization preserved an identical prompt-token prefix for the chosen and rejected branches. Prompt and padding labels were ignored. Both branches of both genuine HH-RLHF pairs contain response content followed by one supervised EOS.

| Official split | Source row | Prompt tokens | Chosen targets | Rejected targets |
| --- | ---: | ---: | ---: | ---: |
| Train | 58 | 24 | 29 | 23 |
| Held out | 41 | 22 | 20 | 30 |

The selected prompts are disjoint. A separate 12-token truncation check retained distinct response content in both branches without inserting an early EOS.

## Resource decision

No other Python process was reported before preflight. The laptop reported 12 logical CPUs, 11.71 GiB installed RAM, 3.11 GiB available RAM, 73% memory load, and 50.71 GiB free disk. Preflight used one PyTorch worker thread and took **24.178 s**, with a **398.82 MiB** peak process working set.

| FP32 memory check | GiB |
| --- | ---: |
| Available RAM at the load gate | 3.11 |
| Base weights alone, from 1,100,048,384 parameters | 4.10 |
| Extra workspace for loading, forward/backward, and allocator headroom | 2.00 |
| Reserved for the rest of the system | 2.00 |
| Conservative free-RAM requirement | **8.10** |

The weight estimate comes from cached tensor shapes. The workspace and system reserve are safety allowances. No training peak was measured. Available RAM was below even the base-weight requirement, so the preflight ended with **zero optimizer steps**. DPO loss, rewards, gradient and update norms, and runtime frozen-base and reference integrity remain unmeasured. No DPO adapter was produced. [Measured preflight JSON](../outputs/metrics/m6b4_tinyllama_dpo.json)

## Resource recheck after closing applications

Available physical RAM rose to **5.09 GiB** (5,469,380,608 bytes) out of **11.71 GiB**, at **56%** memory load. The unchanged gate requires **8.10 GiB** (8,695,160,832 bytes), leaving a **3.00 GiB** shortfall. This recheck stopped before launching the guarded runner. No weights were loaded and no optimizer step ran.

One-second samples showed **8.01% CPU utilization** across 12 logical CPUs and **0.35% disk activity** on the C: volume, with zero queue depth at the end of the disk sample. C: had **50.71 GiB** free (**89.32%** of its capacity used). Windows reported **11.25 GiB** of commit headroom and no other Python processes were detected. Commit headroom is separate from available physical RAM. The disk and CPU samples were taken separately. The recheck captures host resource usage only because no training process started. [Resource recheck JSON](../outputs/metrics/m6b4_tinyllama_dpo.json)

## Guarded experiment and verification

With an explicit `--run` and enough headroom, the experiment reuses the local DPO trainer and objective, loads one cached FP32 CPU model, and attaches the existing SFT adapter as trainable LoRA. It checks that the loaded adapter matches the saved SFT tensors before caching initial-policy scores under no-grad. The planned run uses seed 42, beta 0.1, a 128-token cap, one preference pair per batch, exactly one AdamW step, and one held-out pair. The separate adapter destination is created only after checking the LoRA update, frozen base digest, and reference rescore. The supervisor stops its worker if system memory reaches 90% load or falls below 1 GiB available.

Local focused tests covered memory calculation, guard thresholds, header-only inspection, blocking before model load, and simulated worker termination. The Windows training path remains memory-gated. The Colab checkpoint is ready for downstream adapter integration. Federated DPO remains separate.
