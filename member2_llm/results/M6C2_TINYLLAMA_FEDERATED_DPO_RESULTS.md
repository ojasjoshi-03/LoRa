# M6-C2 TinyLlama Federated DPO Results

**PASS — both Colab modes passed artifact verification.** One FP32 TinyLlama model on a Tesla T4 ran the two in-process Flower simulations sequentially. Each mode completed two rounds with two clients and one optimizer step per client per round, for eight steps overall. Active differential privacy and masking were disabled.

## Measured comparison

| Measure | FP32 uplink | Adaptive uplink |
| --- | ---: | ---: |
| Completed local optimizer steps | 4 | 4 |
| Serialized uplink payload | 18,067,456 bytes | 3,987,604 bytes |
| Held-out DPO loss, round 0 → 1 → 2 | 0.69314718056 → 0.69855423757 → **0.71282732222** | 0.69314718056 → 0.70066955017 → **0.71718553021** |
| Final preference accuracy | 1/5 | 2/5 |
| Independently recomputed global LoRA update L2 norm | 1.0707286531741549 | 0.9703577041205339 |
| Maximum recorded error against independent float64 FedAvg | 9.313225746e-10 | 1.047737896e-09 |
| Measured mode runtime | 35.521709190 s | 35.887552248 s |
| Peak CUDA allocated | 5,367,180,800 bytes | 5,367,180,800 bytes |
| Peak CUDA reserved | 5,412,749,312 bytes | 5,416,943,616 bytes |
| Peak host working set, process to date | 3,385,004,032 bytes | 3,385,004,032 bytes |

The independently calculated FP32-to-adaptive payload ratio is **4.53090527545×**, a **77.9293554112%** reduction. These measurements count serialized uplink payload bytes in the in-process simulation. Physical network throughput was outside the experiment.

**Held-out DPO loss increased in both modes.** Initial preference accuracy of zero represents five ties, because the initial policy and frozen reference were identical and accuracy counts strictly positive reward margins. The experiment establishes functional operation on the selected preference pairs. It provides no evidence of generalization improvement.

The two archived mode totals sum to **71.409261438 s**. The separately downloaded [original Colab run summary](../outputs/cloud/m6c2_cloud_run/run_summary.json) records **126.423041344 s** for the combined run, **PASS** for both modes, and **eight** completed optimizer steps. The preserved copy matches the downloaded file byte for byte. The comparison JSON records its path and SHA-256.

## Independent import verification

- Both original archives passed CRC and exact-member allowlist checks. All extracted evidence and adapter members match their archive bytes, and both source archives remain local.
- Both final adapters match the original M2 SFT version 1 schema by name, lexical order, shape, and FP32 dtype. Each contains **88 tensors and 1,126,400 parameters**. Both saved-file hashes match the cloud measurements. The original M2 SFT and M6-B4 DPO adapters remained byte-for-byte unchanged.
- Float64 sums of squared differences across the saved LoRA payloads reproduced both global update norms and found **88 changed tensors per mode**. The raw client deltas were outside the result archives, so aggregation errors are the cloud runner's recorded independent-reference checks.
- The same preflight and tokenization plan were present in both archives. The initial adapter tensor digest independently matched the original SFT payload, and both modes recorded the same frozen reference digest. The frozen base SHA-256 matched before and after both modes and matched the M6-B4 record.
- Both progress logs agree with their round metrics. They record eight completed optimizer steps with finite positive gradient and local update norms. Each round's global input and output digests form a continuous chain through the saved adapter. The corresponding client deltas used the same reference digest.
- The pinned HH-RLHF source distinguishes `helpful-base/train.jsonl.gz` from `helpful-base/test.jsonl.gz`. Train assignments and held-out rows were resolved within those splits, then their normalized prompt identities were compared and found disjoint. The **8 and 12** FedAvg weights are assigned training shard sizes. Each client actually processed **two pairs per mode**, one per round.

The measured runtime used Python 3.13.16, Torch 2.14.1+cu130, CUDA build 13.0, Transformers 5.15.0, PEFT 0.20.0, Accelerate 1.14.0, Hugging Face Hub 1.27.0, Safetensors 0.8.0, and Flower 1.37.0. TorchAO was absent.

## Imported evidence

- **FP32:** [adapter config](../outputs/adapters/m6c2_cloud_fp32_dpo/adapter_config.json), [adapter weights](../outputs/adapters/m6c2_cloud_fp32_dpo/adapter_model.safetensors), [preflight](../outputs/cloud/m6c2_cloud_fp32/preflight.json), [measured JSON](../outputs/cloud/m6c2_cloud_fp32/measured_metrics.json), [progress](../outputs/cloud/m6c2_cloud_fp32/progress.jsonl), [cloud report](../outputs/cloud/m6c2_cloud_fp32/experiment_report.md).
- **Adaptive:** [adapter config](../outputs/adapters/m6c2_cloud_adaptive_dpo/adapter_config.json), [adapter weights](../outputs/adapters/m6c2_cloud_adaptive_dpo/adapter_model.safetensors), [preflight](../outputs/cloud/m6c2_cloud_adaptive/preflight.json), [measured JSON](../outputs/cloud/m6c2_cloud_adaptive/measured_metrics.json), [progress](../outputs/cloud/m6c2_cloud_adaptive/progress.jsonl), [cloud report](../outputs/cloud/m6c2_cloud_adaptive/experiment_report.md).
- [Consolidated comparison](../outputs/metrics/m6c2_tinyllama_federated_dpo_comparison.json) includes archive and adapter hashes, independently recomputed norms, and runtime provenance. The [original preparation report](M6C2_TINYLLAMA_FEDERATED_DPO_PREPARATION.md) remains intact.

The seven source and generated ZIPs under `outputs/cloud/` remain local. The separately downloaded root copy of `run_summary.json` also remains local. The checkpoint includes the identical copy in `m6c2_cloud_run/` with the extracted mode evidence. The verified small LoRA weights are included under the repository's existing adapter-file policy.

**Checkpoint validation:** 18 focused packaging and preflight tests passed in 1.76 s. Verification used archive metadata and LoRA payloads on CPU without loading base-model weights or running training. The artifacts are ready for checkpoint review.
